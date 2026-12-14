"""Exercise integrated generator inputs without loading a model or starting a server."""

import importlib
from pathlib import Path
import sys
import types
import unittest
from unittest import mock

import torch


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "_generator_options_tests"

class DeprecatedOptionsNoticeTests(unittest.TestCase):
    def test_notice_has_no_sockets(self):
        from importlib.util import module_from_spec, spec_from_file_location
        spec = spec_from_file_location("options_notice", ROOT / "nodes" / "prompt_generator_options.py")
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        node = module.PromptGenOptions
        self.assertTrue(node.DEPRECATED)
        self.assertEqual(node.INPUT_TYPES(), {"required": {}})
        self.assertEqual(node.RETURN_TYPES, ())
        self.assertEqual(node().notice(), ())


class GeneratorOptionsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.modules_patch = mock.patch.dict(sys.modules)
        cls.modules_patch.start()
        for name, path in ((PACKAGE, ROOT), (f"{PACKAGE}.nodes", ROOT / "nodes"), (f"{PACKAGE}.py", ROOT / "py")):
            module = types.ModuleType(name)
            module.__path__ = [str(path)]
            sys.modules[name] = module
        server = types.ModuleType("server")
        routes = types.SimpleNamespace(get=lambda path: lambda fn: fn, post=lambda path: lambda fn: fn)
        server.PromptServer = types.SimpleNamespace(instance=types.SimpleNamespace(routes=routes))
        sys.modules["server"] = server
        sys.modules["folder_paths"] = types.ModuleType("folder_paths")
        comfy = types.ModuleType("comfy")
        comfy.__path__ = []
        for name in ("model_management", "sd", "utils"):
            child = types.ModuleType(f"comfy.{name}")
            setattr(comfy, name, child)
            sys.modules[child.__name__] = child
        comfy.model_management.InterruptProcessingException = type("InterruptProcessingException", (Exception,), {})
        comfy.model_management.throw_exception_if_processing_interrupted = lambda: None
        sys.modules["comfy"] = comfy
        manager = types.ModuleType(f"{PACKAGE}.py.model_manager")
        for name in ("get_local_models", "get_model_path", "is_model_local", "download_model", "get_mmproj_path",
                     "get_mmproj_for_model", "get_huggingface_models", "has_vision_support", "get_native_models",
                     "preferred_native_model", "resolve_native_model"):
            setattr(manager, name, mock.Mock())
        manager._preferences_cache = {}
        sys.modules[manager.__name__] = manager
        cls.module = importlib.import_module(f"{PACKAGE}.nodes.prompt_generator")

    @classmethod
    def tearDownClass(cls):
        cls.modules_patch.stop()

    def setUp(self):
        self.node = self.module.PromptGenerator()
        self.node.get_system_prompt_entry = mock.Mock(return_value={"category": "Image", "name": "Test", "prompt": "system"})
        self.node._load_text_encoder = mock.Mock(return_value="clip")
        self.node._generate_via_clip = mock.Mock(return_value=("result", ""))
        self.fit = mock.patch.object(self.module, "_fit_picture", side_effect=lambda image: image)
        self.fit.start()
        self.addCleanup(self.fit.stop)

    def test_input_schema_exposes_settings_and_numbered_images(self):
        module = self.module
        with mock.patch.object(module, "_system_prompt_choices", return_value=["Image / Test"]), \
             mock.patch.object(module, "_default_system_prompt", return_value="Image / Test"), \
             mock.patch.object(module.PromptGenerator, "_native_encoder_choices", return_value=(["encoder"], "encoder")), \
             mock.patch.object(module.PromptGenerator, "_available_models", return_value=["(use default)"]):
            optional = self.node.INPUT_TYPES()["optional"]
        self.assertNotIn("options", optional)
        self.assertEqual([name for name in optional if name.startswith("image_")],
                         [f"image_{i}" for i in range(1, 11)])
        self.assertTrue({"context_size", "max_length", "gpu_device", "temperature"} <= optional.keys())
        self.assertEqual(optional["max_length"][1]["default"], 4096)
        self.assertEqual(optional["max_length"][1]["min"], 1)

    def test_rejects_image_input_above_limit(self):
        with self.assertRaisesRegex(ValueError, "at most 10 image inputs"):
            self.node.convert_prompt(1, engine="native", image_11=torch.ones(1, 1, 1, 1))

    def test_native_receives_numbered_batches_in_order(self):
        batch = torch.tensor([1, 2]).reshape(2, 1, 1, 1)
        third = torch.tensor([3]).reshape(1, 1, 1, 1)
        self.node.convert_prompt(1, engine="native", image_1=batch, image_3=third,
                                 use_model_default_sampling=False,
                                 temperature=0.3, max_length=2048, clear_vram_on_run=False)
        call = self.node._generate_via_clip.call_args.kwargs
        self.assertEqual([int(image.item()) for image in call["images"]], [1, 2, 3])
        self.assertEqual(call["options"]["temperature"], 0.3)
        self.assertEqual(call["options"]["max_length"], 2048)
        self.assertFalse(call["options"]["use_model_default_sampling"])

    def test_image_only_uses_selected_system_prompt(self):
        self.node.convert_prompt(1, engine="native", image_2=torch.ones(1, 1, 1, 1),
                                 temperature=0.7, clear_vram_on_run=False)
        call = self.node._generate_via_clip.call_args.kwargs
        self.assertEqual(len(call["images"]), 1)
        self.assertEqual(call["system_prompt"], "system")
        self.assertEqual(call["options"]["temperature"], 0.7)

    def test_llama_receives_sampling_context_and_gpu(self):
        module = self.module
        response = mock.Mock(status_code=200)
        response.iter_lines.return_value = [b'data: {"choices":[{"delta":{"content":"ok"}}]}']
        self.node.resolve_preferred_model = mock.Mock(return_value=None)
        self.node.find_text_model = mock.Mock(return_value="local.gguf")
        self.node.get_model_defaults = mock.Mock(return_value={})
        self.node.start_server = mock.Mock(return_value=(True, None))
        self.node.stop_server = mock.Mock()
        self.node.is_server_alive = mock.Mock(return_value=False)
        with mock.patch.object(module, "get_local_models", return_value=["local.gguf"]), \
             mock.patch.object(module, "get_huggingface_models", return_value=[]), \
             mock.patch.object(module.requests, "post", return_value=response) as post:
            result = self.node.convert_prompt(1, prompt="hello", engine="llama", clear_vram_on_run=False,
                                              use_model_default_sampling=False, temperature=0.25,
                                              context_size=8192, gpu_device="1")
        self.assertEqual(result, ("ok", ""))
        self.assertEqual(post.call_args.kwargs["json"]["temperature"], 0.25)
        self.assertEqual(self.node.start_server.call_args.args[1:4], (8192, False, "1"))

    def test_native_default_and_explicit_max_length(self):
        clip = mock.Mock()
        clip.decode.return_value = "answer"
        generate = self.module.PromptGenerator._generate_via_clip
        for value, expected in ((4096, 4096), (2048, 2048)):
            generate(self.node, clip, "system", "prompt", [], 1, False,
                     {"max_length": value, "use_model_default_sampling": False, "temperature": 0.25},
                     False, False, "prompt")
            self.assertEqual(clip.generate.call_args.kwargs["max_length"], expected)
            self.assertEqual(clip.generate.call_args.kwargs["temperature"], 0.25)

    def test_thinking_respects_max_length_when_cut_off(self):
        clip = mock.Mock()
        clip.decode.side_effect = ["<think>unfinished", "<think>reason</think>answer"]
        generate = self.module.PromptGenerator._generate_via_clip
        with self.assertRaisesRegex(RuntimeError, "Increase Max length above 4096"):
            generate(self.node, clip, "system", "prompt", [], 1, True,
                     {"max_length": 4096}, False, False, "prompt")
        self.assertEqual(clip.generate.call_count, 1)
        result = generate(self.node, clip, "system", "prompt", [], 1, True,
                          {"max_length": 4096}, False, False, "prompt")
        self.assertEqual(result, ("answer", "reason"))
        self.assertEqual([call.kwargs["max_length"] for call in clip.generate.call_args_list], [4096, 4096])

    def test_thinking_does_not_retry_context_errors(self):
        clip = mock.Mock()
        clip.generate.side_effect = ValueError("maximum sequence exceeded")
        generate = self.module.PromptGenerator._generate_via_clip
        with self.assertRaisesRegex(RuntimeError, "maximum sequence exceeded"):
            generate(self.node, clip, "system", "prompt", [], 1, True,
                     {"max_length": 4096}, False, False, "prompt")
        self.assertEqual(clip.generate.call_count, 1)

    def test_explicit_downloadable_llama_model_is_downloaded(self):
        module = self.module
        self.node.resolve_preferred_model = mock.Mock(return_value=None)
        self.node.start_server = mock.Mock(return_value=(True, None))
        self.node.stop_server = mock.Mock()
        self.node.is_server_alive = mock.Mock(return_value=False)
        self.node.get_model_defaults = mock.Mock(return_value={})
        response = mock.Mock(status_code=200)
        response.iter_lines.return_value = [b'data: {"choices":[{"delta":{"content":"ok"}}]}']
        with mock.patch.object(module, "get_huggingface_models", return_value=["model.gguf"]), \
             mock.patch.object(module, "is_model_local", side_effect=[False, True, True]), \
             mock.patch.object(module, "download_model", return_value="/models/model.gguf") as download, \
             mock.patch.object(module, "get_local_models", return_value=["model.gguf"]), \
             mock.patch.object(module.requests, "post", return_value=response):
            self.node.convert_prompt(1, prompt="hello", engine="llama", model="model.gguf", clear_vram_on_run=False)
        download.assert_called_once_with("model.gguf")
        self.assertEqual(self.node.start_server.call_args.args[0], "model.gguf")


if __name__ == "__main__":
    unittest.main()
