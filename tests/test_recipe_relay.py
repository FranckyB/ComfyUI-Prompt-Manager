import importlib
from pathlib import Path
import sys
import types
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "_recipe_relay_tests"


class RecipeRelayComboTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.modules_patch = mock.patch.dict(sys.modules)
        cls.modules_patch.start()
        for name, path in ((PACKAGE, ROOT), (f"{PACKAGE}.nodes", ROOT / "nodes"),
                           (f"{PACKAGE}.py", ROOT / "py")):
            module = types.ModuleType(name)
            module.__path__ = [str(path)]
            sys.modules[name] = module

        cls.folder_paths = types.ModuleType("folder_paths")
        cls.folder_paths.filename_list_cache = {}
        cls.folder_paths.get_filename_list = lambda key: []
        sys.modules["folder_paths"] = cls.folder_paths
        nodes = types.ModuleType("nodes")
        nodes.NODE_CLASS_MAPPINGS = {}
        cls.nodes = nodes
        sys.modules["nodes"] = nodes
        comfy = types.ModuleType("comfy")
        comfy.__path__ = []
        comfy.samplers = types.ModuleType("comfy.samplers")
        comfy.samplers.KSampler = types.SimpleNamespace(SAMPLERS=["euler"], SCHEDULERS=["simple"])
        sys.modules["comfy"] = comfy
        sys.modules["comfy.samplers"] = comfy.samplers
        for name, symbols in {
            "lora_utils": ("resolve_lora_path", "get_lora_relative_path", "strip_lora_extension"),
            "workflow_extraction_utils": ("resolve_model_name",),
            "workflow_families": ("get_model_family", "MODEL_FAMILIES"),
        }.items():
            module = types.ModuleType(f"{PACKAGE}.py.{name}")
            for symbol in symbols:
                setattr(module, symbol, {} if symbol == "MODEL_FAMILIES" else lambda *args: None)
            sys.modules[module.__name__] = module
        cls.relay = importlib.import_module(f"{PACKAGE}.nodes.recipe_relay")

    @classmethod
    def tearDownClass(cls):
        cls.modules_patch.stop()

    def tearDown(self):
        self.folder_paths.filename_list_cache.clear()
        self.nodes.NODE_CLASS_MAPPINGS.clear()

    def test_removed_cached_directory_is_rescanned_for_relay_validation(self):
        missing = "/missing/output/diffusion_models"
        self.folder_paths.filename_list_cache["diffusion_models"] = (
            ["stale.safetensors"], {missing: 1}, 0
        )
        calls = []

        def filenames(key):
            calls.append(key)
            if key == "diffusion_models" and key in self.folder_paths.filename_list_cache:
                raise FileNotFoundError(2, "No such file or directory", missing)
            return ["available.safetensors"] if key == "diffusion_models" else []

        with mock.patch.object(self.folder_paths, "get_filename_list", side_effect=filenames):
            with self.assertLogs(level="WARNING"):
                self.relay.WorkflowRelay.INPUT_TYPES()
        self.assertEqual(self.relay.WorkflowRelay._UNET_ENUM, ["available.safetensors"])
        self.assertEqual(calls.count("diffusion_models"), 2)

    def test_unrelated_missing_file_error_is_not_suppressed(self):
        missing = "/missing/unrelated"
        self.folder_paths.filename_list_cache["diffusion_models"] = ([], {"/other/path": 1}, 0)

        def filenames(key):
            if key == "diffusion_models":
                raise FileNotFoundError(2, "No such file or directory", missing)
            return []

        with mock.patch.object(self.folder_paths, "get_filename_list", side_effect=filenames):
            with self.assertRaises(FileNotFoundError):
                self.relay.WorkflowRelay.INPUT_TYPES()

    def test_active_loader_combo_is_preserved(self):
        class UNETLoader:
            @classmethod
            def INPUT_TYPES(cls):
                return {"required": {"unet_name": (["live.safetensors"],)}}

        self.nodes.NODE_CLASS_MAPPINGS["UNETLoader"] = UNETLoader
        self.relay.WorkflowRelay.INPUT_TYPES()
        self.assertEqual(self.relay.WorkflowRelay._UNET_ENUM, ["live.safetensors"])


if __name__ == "__main__":
    unittest.main()
