"""The prompt written into a saved workflow is the one the node received, not the empty box it was queued with."""

import unittest

from py.prompt_metadata import record_prompt


def _v2_workflow(text="", use_input=True):
    node = {
        "id": 7,
        "type": "PromptManagerV2",
        "widgets_values": ["Cat", "Name", use_input, "Combine LoRAs", text, "{}"],
        "widgets_values_named": {
            "category": "Cat",
            "name": "Name",
            "use_prompt_input": use_input,
            "lora_mode": "Combine LoRAs",
            "text": text,
            "state": "{}",
        },
        "inputs": [
            {"name": "prompt", "type": "STRING", "link": 3},
            {"name": "lora_stacks", "type": "LORA_STACK", "link": None},
        ],
    }
    source = {
        "id": 1,
        "type": "PromptGenerator",
        "outputs": [{"name": "prompt", "type": "STRING", "links": [3]}],
    }
    return {
        "nodes": [source, node],
        "links": [[3, 1, 0, 7, 0, "STRING"]],
    }


class RecordPromptTests(unittest.TestCase):
    def test_incoming_prompt_replaces_empty_text_and_turns_input_off(self):
        workflow = _v2_workflow()
        api_prompt = {"7": {"class_type": "PromptManagerV2", "inputs": {
            "use_prompt_input": True,
            "text": "",
            "prompt": ["1", 0],
            "category": "Cat",
        }}}

        record_prompt("7", "the prompt that arrived", {"workflow": workflow}, api_prompt,
                      toggle="use_prompt_input", link_input="prompt", text_index=4)

        node = workflow["nodes"][1]
        self.assertFalse(node["widgets_values"][2])
        self.assertEqual(node["widgets_values"][4], "the prompt that arrived")
        self.assertFalse(node["widgets_values_named"]["use_prompt_input"])
        self.assertEqual(node["widgets_values_named"]["text"], "the prompt that arrived")
        self.assertEqual(node["widgets_values_named"]["category"], "Cat")
        self.assertIsNone(node["inputs"][0]["link"])
        self.assertEqual(workflow["links"], [])
        self.assertEqual(workflow["nodes"][0]["outputs"][0]["links"], [])
        saved = api_prompt["7"]["inputs"]
        self.assertFalse(saved["use_prompt_input"])
        self.assertEqual(saved["text"], "the prompt that arrived")
        self.assertNotIn("prompt", saved)

    def test_list_only_workflow_still_uses_widget_index(self):
        node = {"id": 4, "type": "PromptManager", "widgets_values": ["A", "B", True, ""], "inputs": []}
        workflow = {"nodes": [node], "links": []}
        record_prompt(4, "from the llm", {"workflow": workflow}, {},
                      toggle="use_external", link_input="llm_input", text_index=3)
        self.assertFalse(node["widgets_values"][2])
        self.assertEqual(node["widgets_values"][3], "from the llm")
        self.assertNotIn("widgets_values_named", node)


if __name__ == "__main__":
    unittest.main()
