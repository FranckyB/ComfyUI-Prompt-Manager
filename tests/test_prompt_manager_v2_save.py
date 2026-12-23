"""Exercise the shared save route without a running ComfyUI server."""

import importlib
from pathlib import Path
import sys
import types
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "_prompt_manager_save_tests"


class SavePromptTests(unittest.IsolatedAsyncioTestCase):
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
        cls.module = importlib.import_module(f"{PACKAGE}.nodes.prompt_manager_adv")

    @classmethod
    def tearDownClass(cls):
        cls.modules_patch.stop()

    async def save(self, data, library):
        request = types.SimpleNamespace(json=mock.AsyncMock(return_value=data))
        with mock.patch.object(self.module, "load_prompts", return_value=library), \
             mock.patch.object(self.module, "save_prompts") as save:
            response = await self.module.save_prompt_advanced(request)
        self.assertTrue(response["success"], response)
        save.assert_called_once()
        return response["prompts"]

    async def test_v2_copy_preserves_recipe_and_uses_edited_text_and_loras(self):
        recipe = {
            "version": 2,
            "_source": "RecipeBuilder",
            "models": {
                "model_a": {"model": "checkpoint", "positive_prompt": "old", "negative_prompt": "bad",
                            "loras": [{"name": "old", "strength": 1}]},
                "model_b": {"model": "other", "positive_prompt": "other prompt",
                            "loras": [{"name": "removed", "strength": 1}]},
            },
        }
        source = {"prompt": "old", "workflow_data": recipe, "nsfw": True}
        library = {"A": {"Original": source}}
        data = {
            "category": "A", "name": "Original copy", "text": "edited", "prompt_manager_v2": True,
            "workflow_data": recipe, "negative_prompt": "bad", "nsfw": True,
            "loras_a": [{"name": "new", "strength": 0.5, "clip_strength": 0.25, "active": False}],
            "loras_b": [], "loras_c": [], "loras_d": [],
            "trigger_words": [{"text": "word", "active": False}],
        }
        result = await self.save(data, library)
        self.assertIs(result["A"]["Original"], source)
        saved = result["A"]["Original copy"]
        self.assertEqual(saved["prompt"], "edited")
        self.assertEqual(saved["negative_prompt"], "bad")
        self.assertTrue(saved["nsfw"])
        self.assertEqual(saved["loras_a"][0]["strength"], 0.5)
        self.assertEqual(saved["loras_a"][0]["clip_strength"], 0.25)
        self.assertFalse(saved["loras_a"][0]["active"])
        self.assertEqual(saved["loras_b"], [])
        self.assertFalse(saved["trigger_words"][0]["active"])
        models = saved["workflow_data"]["models"]
        self.assertEqual(models["model_a"]["positive_prompt"], "edited")
        self.assertEqual(models["model_a"]["model"], "checkpoint")
        self.assertEqual(models["model_a"]["loras"][0]["strength"], 0.5)
        self.assertEqual(models["model_b"]["loras"], [])
        self.assertEqual(models["model_b"]["positive_prompt"], "other prompt")

    async def test_v2_update_can_remove_all_loras_and_preserve_negative_prompt(self):
        library = {"A": {"Original": {"prompt": "old", "loras_a": [{"name": "old"}]}}}
        data = {"category": "A", "name": "Original", "text": "edited",
                "prompt_manager_v2": True, "negative_prompt": "bad", "loras_a": []}
        result = await self.save(data, library)
        self.assertEqual(result["A"]["Original"]["loras_a"], [])
        self.assertEqual(result["A"]["Original"]["negative_prompt"], "bad")

    async def test_v2_overwrite_synchronizes_an_existing_recipe_when_draft_has_none(self):
        recipe = {"version": 2, "models": {"model_a": {"positive_prompt": "old",
                  "model": "checkpoint", "loras": [{"name": "old"}]}}}
        library = {"A": {"Original": {"prompt": "old", "workflow_data": recipe}}}
        data = {"category": "A", "name": "Original", "text": "edited", "workflow_data": None,
                "prompt_manager_v2": True, "loras_a": []}
        result = await self.save(data, library)
        saved = result["A"]["Original"]
        self.assertEqual(saved["prompt"], "edited")
        self.assertEqual(saved["loras_a"], [])
        self.assertEqual(saved["workflow_data"]["models"]["model_a"]["positive_prompt"], "edited")
        self.assertEqual(saved["workflow_data"]["models"]["model_a"]["loras"], [])
        self.assertEqual(saved["workflow_data"]["models"]["model_a"]["model"], "checkpoint")

    async def test_v2_text_save_preserves_omitted_recipe_lora_slots(self):
        recipe = {"version": 2, "models": {
            "model_a": {"positive_prompt": "old", "loras": [{"name": "recipe lora", "strength": 0.6}]},
            "model_b": {"loras": [{"name": "other", "strength": 0.4}]},
        }}
        data = {"category": "A", "name": "Copy", "text": "edited", "workflow_data": recipe,
                "prompt_manager_v2": True}
        result = await self.save(data, {"A": {}})
        saved = result["A"]["Copy"]
        self.assertEqual(saved["prompt"], "edited")
        self.assertEqual(saved["loras_a"][0]["name"], "recipe lora")
        self.assertEqual(saved["loras_b"][0]["name"], "other")
        self.assertEqual(saved["workflow_data"]["models"]["model_b"]["loras"][0]["name"], "other")

    async def test_legacy_save_still_uses_authored_recipe_and_keeps_empty_slots(self):
        recipe = {"version": 2, "models": {"model_a": {"positive_prompt": "recipe text",
                  "loras": [{"name": "recipe lora", "strength": 0.8}]}}}
        library = {"A": {"Original": {"prompt": "old", "loras_b": [{"name": "kept"}]}}}
        data = {"category": "A", "name": "Original", "text": "input text",
                "workflow_data": recipe, "loras_a": [], "loras_b": []}
        result = await self.save(data, library)
        saved = result["A"]["Original"]
        self.assertEqual(saved["prompt"], "recipe text")
        self.assertEqual(saved["loras_a"][0]["name"], "recipe lora")
        self.assertEqual(saved["loras_b"][0]["name"], "kept")


if __name__ == "__main__":
    unittest.main()
