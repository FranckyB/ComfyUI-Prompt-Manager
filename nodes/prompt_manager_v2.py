"""Prompt Manager: a saved prompt, typed or taken from the prompt input, with the LoRA stacks and trigger words that
go with it. The node face only shows what is in use: one LoRA panel per slot that has LoRAs, trigger words when there
are any. On/off and strength edits live in the `state` widget, as overrides by slot and LoRA name; the rows the panels
show go back to the frontend as the node's UI output."""

import json
import os

from ..py.lora_stacks import (
    LORA_MODE_COMBINE,
    LORA_MODE_INPUT_ONLY,
    LORA_MODE_PROMPT_ONLY,
    LORA_MODES,
    MODEL_SLOT_KEYS,
    PROMPT_MANAGER_RECIPE_KEY,
    derive_prompt_fields,
    flatten_lora_slots,
    merge_prompt_composer_input_data,
    normalize_lora_slots,
)
from ..py.lora_utils import get_available_loras, get_lora_relative_path, normalize_path_separators, strip_lora_extension
from ..py.prompt_metadata import record_prompt
from ..py.prompt_store import is_hidden_key, load_prompts
from ..py.workflow_data_utils import build_v2_recipe_data_from_prompt, ensure_v2_recipe_data


def _saved_entry(category, name):
    entry = load_prompts().get(category, {}).get(name, {})
    return entry if isinstance(entry, dict) else {}


def _parse_state(state):
    """The node's edits: {"loras": {slot: {name: {"active", "strength", "removed"}}}, "order": {slot: [name]},
    "trigger_words": {text: {"active", "removed"}}}, names and texts in lower case."""
    try:
        parsed = json.loads(state) if isinstance(state, str) and state else {}
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _lora_name(path):
    return strip_lora_extension(os.path.basename(normalize_path_separators(path)))


def _saved_row(lora):
    """A LoRA saved with the prompt (or in its recipe), as a panel row; found among the local LoRAs by name."""
    name = str(lora.get("name", "")).strip()
    strength = float(lora.get("strength", lora.get("model_strength", 1.0)))
    path, available = get_lora_relative_path(name)
    return {
        "name": name,
        "path": path if available else name,
        "strength": strength,
        "clip_strength": float(lora.get("clip_strength", strength)),
        "active": lora.get("active", True) is not False,
        "available": available,
        "from_input": False,
    }


def _input_row(path, model_strength, clip_strength, lora_files):
    """A LoRA from the lora_stacks input, as a panel row."""
    name = _lora_name(path)
    available = path in lora_files
    if not available:
        found_path, available = get_lora_relative_path(name)
        if available:
            path = found_path
    return {
        "name": name,
        "path": path,
        "strength": float(model_strength),
        "clip_strength": float(clip_strength),
        "active": True,
        "available": available,
        "from_input": True,
    }


def _apply_override(row, override):
    """The row with the node's on/off, strength and removal edits; clip strength follows the strength by the same
    ratio. The row keeps its own strength and state as base_strength and base_active, for the frontend's reset."""
    row["base_strength"] = row["strength"]
    row["base_active"] = row["active"]
    row["removed"] = override.get("removed") is True
    if "active" in override:
        row["active"] = override["active"] is not False
    if isinstance(override.get("strength"), (int, float)):
        strength = float(override["strength"])
        row["clip_strength"] *= strength / row["strength"] if row["strength"] else 1.0
        row["strength"] = strength
    return row


def _slot_rows(prompt_loras, input_stack, mode, overrides, order, lora_files):
    """One slot's panel rows: the prompt's LoRAs, the input's, or both (the prompt's first, an input LoRA of the same
    name left out), with the node's edits, in the node's order (LoRAs it does not name after, as they came)."""
    rows = []
    if mode != LORA_MODE_INPUT_ONLY:
        rows += [_saved_row(lora) for lora in prompt_loras if isinstance(lora, dict) and str(lora.get("name", "")).strip()]
    if mode != LORA_MODE_PROMPT_ONLY:
        rows += [_input_row(*item, lora_files) for item in input_stack]
    unique, seen = [], set()
    for row in rows:
        key = row["name"].lower()
        if key not in seen:
            seen.add(key)
            unique.append(_apply_override(row, overrides.get(key, {})))
    unique.sort(key=lambda row: order.index(row["name"].lower()) if row["name"].lower() in order else len(order))
    return unique


def _trigger_rows(saved_words, connected_words, overrides):
    """Trigger words saved with the prompt, then the connected ones not already there, with the node's on/off and
    removal edits. Connected words come as one string, groups split by ",," (as LoRA Manager sends them)."""
    rows, seen = [], set()
    candidates = [(word.get("text", "") if isinstance(word, dict) else word, word.get("active", True) if isinstance(word, dict) else True, False)
                  for word in saved_words or []]
    if isinstance(connected_words, str):
        candidates += [(word, True, True) for word in connected_words.split(",,")]
    for text, active, from_input in candidates:
        text = str(text or "").strip()
        if text and text.lower() not in seen:
            seen.add(text.lower())
            override = overrides.get(text.lower(), {})
            rows.append({"text": text, "active": override.get("active", active is not False) is not False, "base_active": active is not False,
                         "removed": override.get("removed") is True, "from_input": from_input})
    return rows


def _prompt_input_linked(unique_id, api_prompt):
    """Whether the queued graph still links this node's prompt input.

    None when the node is not in that graph, so a link that cannot be seen is still requested.
    """
    if not isinstance(api_prompt, dict) or unique_id is None:
        return None
    node = api_prompt.get(str(unique_id))
    if node is None:
        node = api_prompt.get(unique_id)
    inputs = node.get("inputs") if isinstance(node, dict) else None
    if not isinstance(inputs, dict):
        return None
    link = inputs.get("prompt")
    return isinstance(link, (list, tuple)) and len(link) == 2


def _with_trigger_words(prompt, words):
    """Trigger words before the prompt, the block ending in punctuation."""
    block = ", ".join(words).strip()
    if not block:
        return prompt
    if not block.endswith((".", ",", ":")):
        block += ","
    prompt = str(prompt or "").strip()
    return f"{block} {prompt}" if prompt else block


class PromptManagerV2:
    CATEGORY = "Prompt Manager/Prompts"
    DESCRIPTION = "A saved prompt, typed or from the prompt input, with its LoRA stacks and trigger words. LoRA stacks go out as a plain LoRA stack when one slot has LoRAs, as a multi LoRA stack when several do."

    @classmethod
    def INPUT_TYPES(cls):
        prompts = load_prompts()
        categories = list(prompts) or ["Default"]
        names = sorted({key for entries in prompts.values() for key in entries if not is_hidden_key(key)} | {""}, key=str.lower)
        return {
            "required": {
                "category": (categories, {"default": categories[0]}),
                "name": (names, {"default": ""}),
                "use_prompt_input": ("BOOLEAN", {"default": False, "tooltip": "Use the connected prompt instead of the typed one."}),
                "lora_mode": (list(LORA_MODES), {"default": LORA_MODE_COMBINE, "tooltip": "Which LoRAs go out: the prompt's, both (the prompt's first), or the input's."}),
                "text": ("STRING", {"multiline": True, "default": "", "dynamicPrompts": False}),
            },
            "optional": {
                "prompt": ("STRING", {"forceInput": True, "lazy": True, "tooltip": "A prompt to use instead of the typed one."}),
                "lora_stacks": ("LORA_STACK,MULTI_LORA_STACK", {"forceInput": True, "tooltip": "LoRA stacks to combine with the prompt's; a plain LoRA stack is slot A."}),
                "manager_data": ("MANAGER_DATA", {"forceInput": True, "tooltip": "A recipe: its LoRAs are the prompt's, its prompt is used when none is typed."}),
                "trigger_words": ("STRING", {"forceInput": True, "tooltip": "Trigger words to put before the prompt, groups separated by ,,"}),
                "state": ("STRING", {"default": "{}"}),
            },
            "hidden": {
                "unique_id": "UNIQUE_ID",
                "extra_pnginfo": "EXTRA_PNGINFO",
                "api_prompt": "PROMPT",
            },
        }

    RETURN_TYPES = ("STRING", "LORA_STACK,MULTI_LORA_STACK", "MANAGER_DATA")
    RETURN_NAMES = ("prompt", "lora_stacks", "manager_data")
    OUTPUT_TOOLTIPS = (
        "The prompt, its active trigger words first.",
        "The active LoRAs: a plain LoRA stack when one slot has LoRAs, a multi LoRA stack (slots A-D) when several do.",
        "The prompt and its LoRAs as a recipe.",
    )
    FUNCTION = "get_prompt"
    # Runs on its own (ComfyUI's run-node button) to pull in a prompt from a generator upstream.
    OUTPUT_NODE = True

    @classmethod
    def VALIDATE_INPUTS(cls, category, name):
        # A prompt or category renamed or deleted since the workflow was saved still runs, from its typed text.
        return True

    @classmethod
    def IS_CHANGED(cls, category, name, **kwargs):
        # The prompt's saved LoRAs and trigger words can change in the library without any input changing.
        return json.dumps(_saved_entry(category, name), sort_keys=True, default=str)

    def check_lazy_status(self, use_prompt_input, prompt=None, unique_id=None, api_prompt=None, **kwargs):
        # A lazy input that is not linked raises when it is requested. The toggle can still be on
        # after the link is removed; that run uses the prompt already on the node.
        if not use_prompt_input:
            return []
        linked = _prompt_input_linked(unique_id, api_prompt)
        return ["prompt"] if linked is not False else []

    def get_prompt(self, category, name, use_prompt_input, lora_mode, text, prompt=None, lora_stacks=None, manager_data=None,
                   trigger_words=None, state="{}", unique_id=None, extra_pnginfo=None, api_prompt=None):
        overrides = _parse_state(state)
        entry = _saved_entry(category, name)
        stored_recipe = entry.get("workflow_data")
        recipe = (ensure_v2_recipe_data(manager_data, source="PromptManager") if isinstance(manager_data, dict)
                  else ensure_v2_recipe_data(stored_recipe, source="PromptManager") if isinstance(stored_recipe, dict) else None)
        fields = derive_prompt_fields(recipe)

        # The connected prompt when that input is on and has text. Nothing connected means the toggle
        # was left on: use the prompt already on the node, and tell the UI to turn the toggle off.
        released_prompt_input = bool(use_prompt_input) and not isinstance(prompt, str)
        if released_prompt_input:
            use_prompt_input = False
        if use_prompt_input and prompt:
            output_text = prompt
        else:
            output_text = text if text.strip() else fields["prompt"]

        inputs = normalize_lora_slots(lora_stacks, "a")
        lora_files = get_available_loras()
        lora_overrides = overrides.get("loras") if isinstance(overrides.get("loras"), dict) else {}
        orders = overrides.get("order") if isinstance(overrides.get("order"), dict) else {}
        shown, rows, stacks = {}, {}, {}
        for slot in MODEL_SLOT_KEYS:
            # The prompt's LoRAs: the connected recipe's, else the saved prompt's, else its saved recipe's.
            prompt_loras = fields[f"loras_{slot}"] if isinstance(manager_data, dict) else (entry.get(f"loras_{slot}") or fields[f"loras_{slot}"])
            slot_overrides = lora_overrides.get(slot) if isinstance(lora_overrides.get(slot), dict) else {}
            order = orders.get(slot) if isinstance(orders.get(slot), list) else []
            shown[slot] = _slot_rows(prompt_loras, inputs[slot], lora_mode, slot_overrides, order, lora_files)
            rows[slot] = [row for row in shown[slot] if not row["removed"]]
            stacks[slot] = [(row["path"], row["strength"], row["clip_strength"]) for row in rows[slot] if row["active"] and row["available"]]

        word_overrides = overrides.get("trigger_words") if isinstance(overrides.get("trigger_words"), dict) else {}
        shown_words = _trigger_rows(entry.get("trigger_words"), trigger_words, word_overrides)
        final_output = _with_trigger_words(output_text, [word["text"] for word in shown_words if word["active"] and not word["removed"]])

        # The text on the node after the run: the incoming prompt when that input is on, otherwise what was typed.
        # Save nodes embed the workflow from queue time, so this is written into that copy (toggle off, link dropped).
        record_prompt(unique_id, output_text, extra_pnginfo, api_prompt, toggle="use_prompt_input", link_input="prompt", text_index=4)

        filled = [slot for slot in MODEL_SLOT_KEYS if stacks[slot]]
        lora_output = stacks if len(filled) > 1 else (stacks[filled[0]] if filled else [])

        recipe_out = build_v2_recipe_data_from_prompt(
            prompt_text=final_output,
            negative_prompt=fields["negative_prompt"],
            **{f"loras_{slot}": rows[slot] for slot in MODEL_SLOT_KEYS},
            source="PromptManager",
            base_recipe_data=recipe,
        )
        prompt_input_text = prompt or ""
        recipe_out = merge_prompt_composer_input_data(
            recipe_out,
            input_prompt=prompt_input_text,
            prompt_enabled=bool(use_prompt_input and prompt_input_text),
            input_lora_stack=flatten_lora_slots(stacks),
        )
        recipe_out[PROMPT_MANAGER_RECIPE_KEY] = {"category": category, "name": name}

        # The panels' rows for the frontend (onExecuted), for the prompt they were made for; removed rows included,
        # so undoing a removal needs no new run.
        panels = {"category": category, "name": name, "lora_mode": lora_mode, "loras": shown, "trigger_words": shown_words,
                  "prompt_input": prompt if use_prompt_input else None, "release_prompt_input": released_prompt_input}
        return {"ui": {"prompt_manager": [panels]}, "result": (final_output, lora_output, recipe_out)}
