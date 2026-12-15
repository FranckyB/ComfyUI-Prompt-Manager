"""Prompt Generator V2 schema and input pipeline, run against ComfyUI's own V3 io code."""

import importlib.util
from pathlib import Path
import sys
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
COMFY_ROOT = ROOT.parents[1]
PACKAGE = "_prompt_generator_v2_tests"

try:
    sys.path.insert(0, str(COMFY_ROOT))
    from comfy_api.latest import _io
    import server
except Exception:  # Outside a ComfyUI install
    _io = None
finally:
    sys.path.remove(str(COMFY_ROOT))


@unittest.skipIf(_io is None, "requires ComfyUI's comfy_api")
class PromptGeneratorV2NodeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.modules_patch = mock.patch.dict(sys.modules)
        cls.modules_patch.start()
        routes = types.SimpleNamespace(**{verb: (lambda *a, **k: (lambda fn: fn)) for verb in ("get", "post", "put", "delete")})
        cls.server_patch = mock.patch.object(server.PromptServer, "instance", types.SimpleNamespace(routes=routes), create=True)
        cls.server_patch.start()
        for name, path in ((PACKAGE, ROOT), (f"{PACKAGE}.nodes", ROOT / "nodes"), (f"{PACKAGE}.py", ROOT / "py")):
            module = types.ModuleType(name)
            module.__path__ = [str(path)]
            sys.modules[name] = module
        cls.impl = importlib.import_module(f"{PACKAGE}.nodes.prompt_generator")
        cls.node = importlib.import_module(f"{PACKAGE}.nodes.prompt_generator_v2").PromptGeneratorV2

    @classmethod
    def tearDownClass(cls):
        cls.server_patch.stop()
        cls.modules_patch.stop()

    def schema_inputs(self):
        with mock.patch.object(self.impl, "_system_prompt_choices", return_value=["Image / Test"]), \
             mock.patch.object(self.impl, "_default_system_prompt", return_value="Image / Test"), \
             mock.patch.object(self.impl.PromptGenerator, "_native_encoder_choices", return_value=(["encoder"], "encoder")), \
             mock.patch.object(self.impl.PromptGenerator, "_available_models", return_value=["(use default)"]):
            return self.node.GET_NODE_INFO_V1(), self.node.INPUT_TYPES()

    def test_growing_images_come_before_string_sockets(self):
        info, _ = self.schema_inputs()
        self.assertEqual(info["input_order"]["optional"][:3], ["images", "input_system", "input_user"])
        images = info["input"]["optional"]["images"]
        self.assertEqual(images[0], "COMFY_AUTOGROW_V3")
        self.assertEqual(images[1]["template"]["names"], [f"image_{i}" for i in range(1, 11)])
        for name in ("input_system", "input_user"):
            self.assertTrue(info["input"]["optional"][name][1]["forceInput"])

    def test_connected_inputs_reach_the_generator_by_name(self):
        _, input_types = self.schema_inputs()
        live = {"seed": 1, "images.image_1": "first", "images.image_3": "third",
                "input_system": "system text", "input_user": "user text", "use_system_input": True}
        _, _, v3_data = _io.get_finalized_class_inputs(input_types, live)
        kwargs = _io.build_nested_inputs(dict(live), v3_data)
        with mock.patch.object(self.impl.PromptGenerator, "convert_prompt", return_value=("answer", "thoughts")) as convert:
            result = self.node.execute(**kwargs)
        call = convert.call_args.kwargs
        self.assertEqual((call["image_1"], call["image_3"]), ("first", "third"))
        self.assertNotIn("images", call)
        self.assertEqual((call["input_system"], call["input_user"]), ("system text", "user text"))
        self.assertEqual(result.result, ("answer", "thoughts"))


if __name__ == "__main__":
    unittest.main()
