"""Exercise source resolution and real metadata extraction."""

import importlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import torch
from PIL import Image, PngImagePlugin


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "_simple_extractor_tests"


class SimpleExtractorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.path = Path(cls.temp.name)
        cls.patch = mock.patch.dict(sys.modules)
        cls.patch.start()
        package = types.ModuleType(PACKAGE)
        package.__path__ = [str(ROOT)]
        sys.modules[PACKAGE] = package
        for name in ("py", "nodes"):
            child = types.ModuleType(f"{PACKAGE}.{name}")
            child.__path__ = [str(ROOT / name)]
            sys.modules[child.__name__] = child
        folder_paths = types.ModuleType("folder_paths")
        for name in ("input", "output", "temp"):
            setattr(folder_paths, f"get_{name}_directory", lambda: str(cls.path))
        folder_paths.get_filename_list = lambda name: []
        folder_paths.get_full_path = lambda *args: None
        folder_paths.get_folder_paths = lambda *args: []
        sys.modules["folder_paths"] = folder_paths
        server = types.ModuleType("server")
        routes = types.SimpleNamespace(get=lambda path: lambda fn: fn, post=lambda path: lambda fn: fn)
        server.PromptServer = types.SimpleNamespace(instance=types.SimpleNamespace(routes=routes))
        sys.modules["server"] = server
        comfy = types.ModuleType("comfy")
        comfy.__path__ = []
        comfy.samplers = types.ModuleType("comfy.samplers")
        comfy.samplers.KSampler = types.SimpleNamespace(SAMPLERS=["euler"], SCHEDULERS=["simple"])
        sys.modules["comfy"] = comfy
        sys.modules["comfy.samplers"] = comfy.samplers
        cls.module = importlib.import_module(f"{PACKAGE}.nodes.simple_prompt_extractor")

    @classmethod
    def tearDownClass(cls):
        cls.patch.stop()
        cls.temp.cleanup()

    def image_file(self, metadata):
        path = self.path / "source.png"
        pnginfo = PngImagePlugin.PngInfo()
        for key, value in metadata.items():
            pnginfo.add_text(key, value if isinstance(value, str) else json.dumps(value))
        Image.new("RGB", (4, 3), "red").save(path, pnginfo=pnginfo)
        return path

    def prompt(self, name="source.png", loader="LoadImagePlus", output=0):
        return {"1": {"class_type": loader, "inputs": {"image": name, "source_folder": "input"}},
                "2": {"class_type": "SimplePromptExtractor", "inputs": {"source": ["1", output]}}}

    def test_extracts_a1111_image_metadata_without_preview(self):
        self.image_file({"parameters": "a red flower <lora:flower:0.7>\nNegative prompt: blur\nSteps: 20, Sampler: Euler, CFG scale: 7"})
        tensor = torch.ones((2, 3, 4, 3))
        metadata_module = importlib.import_module(f"{PACKAGE}.nodes.prompt_extractor")
        with mock.patch.object(metadata_module, "load_image_as_tensor", side_effect=AssertionError("unexpected image decode")):
            result = self.module.SimplePromptExtractor().extract(tensor, unique_id="2", prompt=self.prompt())
        positive, negative, stacks = result
        self.assertIn("red flower", positive)
        self.assertEqual(negative, "blur")
        self.assertEqual(stacks["a"][0][1:], (0.7, 0.7))
        self.assertEqual(stacks["b"], [])
        self.assertEqual(stacks["c"], [])
        self.assertEqual(stacks["d"], [])

    def test_reads_current_file_instead_of_stale_browser_cache(self):
        self.image_file({"parameters": "fresh\nNegative prompt: blur\nSteps: 20"})
        metadata_module = importlib.import_module(f"{PACKAGE}.nodes.prompt_extractor")
        metadata_module._file_metadata_cache["source.png"] = {"prompt": {"positive": "stale"}}
        try:
            result = self.module.SimplePromptExtractor().extract(torch.ones((1, 3, 4, 3)), unique_id="2", prompt=self.prompt())
            self.assertEqual(result[0], "fresh")
        finally:
            metadata_module._file_metadata_cache.pop("source.png", None)

    def test_authoritative_recipe_preserves_all_four_slots_and_strengths(self):
        models = {
            f"model_{slot}": {
                "positive_prompt": "good" if slot == "a" else "",
                "negative_prompt": "bad" if slot == "a" else "",
                "loras": [{"name": f"{slot}.safetensors", "strength": 0.5, "clip_strength": 0.25, "active": True},
                          {"name": "disabled", "strength": 1, "active": False}],
            }
            for slot in "abcd"
        }
        workflow = {"nodes": [{"type": "RecipeBuilder", "id": 5, "extracted_data": {"version": 2, "models": models}}], "links": []}
        self.image_file({"workflow": workflow})
        result = self.module.SimplePromptExtractor().extract(torch.ones((1, 3, 4, 3)), unique_id="2", prompt=self.prompt())
        self.assertEqual(result[:2], ("good", "bad"))
        for slot in "abcd":
            self.assertEqual(result[2][slot], [(f"{slot}.safetensors", 0.5, 0.25)])

    def test_rejects_non_loader_missing_and_unbacked_sources(self):
        node = self.module.SimplePromptExtractor()
        image = torch.ones((1, 3, 4, 3))
        with self.assertRaisesRegex(ValueError, "connected directly"):
            node.extract(image, unique_id="2", prompt=self.prompt(loader="ImageScale"))
        with self.assertRaises(FileNotFoundError):
            node.extract(image, unique_id="2", prompt=self.prompt(name="missing.png"))
        with self.assertRaisesRegex(ValueError, "file-backed"):
            node.extract(types.SimpleNamespace(get_stream_source=lambda: None))

    def test_video_extracts_metadata_without_decoding_a_preview(self):
        path = self.path / "source.mkv"
        path.touch()
        video = types.SimpleNamespace(get_stream_source=lambda: str(path))
        extractor = self.module.SimplePromptExtractor()
        with mock.patch.object(self.module.PromptExtractor, "extract", return_value={"result": ("positive", "negative", [("a", 1, 1)], [], None)}):
            result = extractor.extract(video)
        self.assertEqual(result[:2], ("positive", "negative"))

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg is required")
    def test_extracts_mkv_metadata_without_browser_cache(self):
        path = self.path / "metadata.mkv"
        workflow = {"nodes": [{"type": "RecipeBuilder", "id": 5, "extracted_data": {
            "version": 2, "models": {"model_a": {"positive_prompt": "video prompt", "negative_prompt": "video negative", "loras": []}},
        }}], "links": []}
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=red:s=16x16:d=0.1",
                        "-c:v", "ffv1", "-metadata", f"workflow={json.dumps(workflow)}", str(path)],
                       check=True, capture_output=True)
        metadata_module = importlib.import_module(f"{PACKAGE}.nodes.prompt_extractor")
        metadata_module._file_metadata_cache[path.name] = {"workflow": {"nodes": []}}
        video = types.SimpleNamespace(get_stream_source=lambda: str(path))
        try:
            with mock.patch.object(metadata_module, "extract_video_frame_av_to_tensor", side_effect=AssertionError("unexpected video decode")), \
                 mock.patch.object(metadata_module, "get_cached_video_frame", side_effect=AssertionError("unexpected cached frame")), \
                 mock.patch.object(metadata_module, "get_placeholder_image_tensor", side_effect=AssertionError("unexpected placeholder")):
                result = self.module.SimplePromptExtractor().extract(video)
            self.assertEqual(result[:2], ("video prompt", "video negative"))
        finally:
            metadata_module._file_metadata_cache.pop(path.name, None)


if __name__ == "__main__":
    unittest.main()
