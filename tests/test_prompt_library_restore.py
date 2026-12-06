"""Test restoring built-in prompt entries without touching a real library."""

import importlib
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "_prompt_library_restore_tests"


class RestorePromptTests(unittest.IsolatedAsyncioTestCase):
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
        server = types.ModuleType("server")
        routes = types.SimpleNamespace(
            post=lambda _path: lambda handler: handler,
            get=lambda _path: lambda handler: handler,
        )
        server.PromptServer = types.SimpleNamespace(instance=types.SimpleNamespace(routes=routes))
        server.web = types.SimpleNamespace(json_response=lambda data, **_kwargs: data)
        sys.modules["server"] = server
        cls.module = importlib.import_module(f"{PACKAGE}.nodes.prompt_library_routes")

    @classmethod
    def tearDownClass(cls):
        cls.modules_patch.stop()

    async def test_restore_adds_missing_without_overwriting_existing_entries_or_metadata(self):
        defaults = {"A": {"One": {"prompt": "default"}, "Two": {"prompt": "new"}, "__meta__": {"nsfw": True}},
                    "B": {"Three": {"prompt": "new category"}}}
        library = {"a": {"one": {"prompt": "custom"}, "__meta__": {"nsfw": False}}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "defaults.json"
            path.write_text(json.dumps(defaults), encoding="utf-8")
            with mock.patch.object(self.module, "DEFAULT_PROMPTS_PATH", str(path)), \
                 mock.patch.object(self.module, "load_prompts", return_value=library), \
                 mock.patch.object(self.module, "save_prompts", return_value=True) as save:
                result = await self.module.reimport_default_prompts(None)
        self.assertTrue(result["success"])
        self.assertEqual(result["added"], 2)
        self.assertEqual(library["a"]["one"]["prompt"], "custom")
        self.assertFalse(library["a"]["__meta__"]["nsfw"])
        self.assertEqual(library["a"]["Two"]["prompt"], "new")
        self.assertEqual(library["B"]["Three"]["prompt"], "new category")
        save.assert_called_once_with(library)

    async def test_restore_reports_failed_save(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "defaults.json"
            path.write_text('{"A":{"One":{"prompt":"new"}}}', encoding="utf-8")
            with mock.patch.object(self.module, "DEFAULT_PROMPTS_PATH", str(path)), \
                 mock.patch.object(self.module, "load_prompts", return_value={}), \
                 mock.patch.object(self.module, "save_prompts", return_value=False):
                result = await self.module.reimport_default_prompts(None)
        self.assertFalse(result["success"])
        self.assertIn("Failed to save", result["error"])


if __name__ == "__main__":
    unittest.main()
