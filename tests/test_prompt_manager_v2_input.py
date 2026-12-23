"""A Prompt input toggle left on after the link is removed must not fail the run."""

import importlib
from pathlib import Path
import sys
import types
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "_prompt_manager_v2_input_tests"


class PromptInputToggleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.modules_patch = mock.patch.dict(sys.modules)
        cls.modules_patch.start()
        package = types.ModuleType(PACKAGE)
        package.__path__ = [str(ROOT)]
        sys.modules[PACKAGE] = package
        for name in ("py", "nodes"):
            child = types.ModuleType(f"{PACKAGE}.{name}")
            child.__path__ = [str(ROOT / name)]
            sys.modules[child.__name__] = child
        sys.modules["folder_paths"] = types.ModuleType("folder_paths")
        cls.module = importlib.import_module(f"{PACKAGE}.nodes.prompt_manager_v2")

    @classmethod
    def tearDownClass(cls):
        cls.modules_patch.stop()

    def node(self):
        return self.module.PromptManagerV2()

    def test_unlinked_prompt_is_not_requested(self):
        api = {"9": {"class_type": "PromptManagerV2", "inputs": {"use_prompt_input": True, "text": "on the node"}}}
        self.assertEqual(self.node().check_lazy_status(True, unique_id="9", api_prompt=api), [])

    def test_linked_prompt_is_requested(self):
        api = {"9": {"inputs": {"use_prompt_input": True, "prompt": ["3", 0]}}}
        self.assertEqual(self.node().check_lazy_status(True, unique_id="9", api_prompt=api), ["prompt"])

    def test_toggle_off_does_not_request_a_linked_prompt(self):
        api = {"9": {"inputs": {"use_prompt_input": False, "prompt": ["3", 0]}}}
        self.assertEqual(self.node().check_lazy_status(False, unique_id="9", api_prompt=api), [])

    def test_missing_graph_still_requests_the_prompt(self):
        self.assertEqual(self.node().check_lazy_status(True, unique_id="9", api_prompt={}), ["prompt"])
        self.assertEqual(self.node().check_lazy_status(True), ["prompt"])

    def test_disconnected_toggle_uses_the_prompt_on_the_node(self):
        with mock.patch.object(self.module, "load_prompts", return_value={}), \
             mock.patch.object(self.module, "get_available_loras", return_value={}):
            result = self.node().get_prompt("", "", True, "Combine LoRAs", "the prompt on the node", prompt=None)
        self.assertEqual(result["result"][0], "the prompt on the node")
        panels = result["ui"]["prompt_manager"][0]
        self.assertTrue(panels["release_prompt_input"])
        self.assertIsNone(panels["prompt_input"])

    def test_connected_prompt_stays_on(self):
        with mock.patch.object(self.module, "load_prompts", return_value={}), \
             mock.patch.object(self.module, "get_available_loras", return_value={}):
            result = self.node().get_prompt("", "", True, "Combine LoRAs", "the prompt on the node", prompt="from the wire")
        self.assertEqual(result["result"][0], "from the wire")
        panels = result["ui"]["prompt_manager"][0]
        self.assertFalse(panels["release_prompt_input"])
        self.assertEqual(panels["prompt_input"], "from the wire")


if __name__ == "__main__":
    unittest.main()
