"""Multi-slot LoRA stacker outputting four independent LORA_STACK outputs (A/B/C/D)."""

import json
import importlib
import os
import sys

from ..py.lora_stacks import coerce_lora_stack, normalize_lora_slots
from ..py.lora_utils import resolve_lora_path
try:
    from ..py.lora_utils import get_lora_relative_path
except Exception:
    def get_lora_relative_path(lora_name):
        return str(lora_name or ""), False


def _try_get_lm_get_lora_info():
    """Return LM's get_lora_info function when available."""
    # First, try already-loaded modules.
    for mod_name, mod in list(sys.modules.items()):
        if mod is None:
            continue

        mod_dict = getattr(mod, "__dict__", None)
        if not isinstance(mod_dict, dict):
            continue

        # Use module __dict__ lookup to avoid invoking module-level __getattr__.
        fn = mod_dict.get("get_lora_info")
        if callable(fn):
            file_path = str(mod_dict.get("__file__") or "").lower()
            has_absolute_variant = callable(mod_dict.get("get_lora_info_absolute"))
            if "comfyui-lora-manager" in file_path or has_absolute_variant:
                return fn

    # If not loaded yet, try common module paths directly.
    candidate_modules = (
        "custom_nodes.ComfyUI_Lora_Manager.py.utils.utils",
        "ComfyUI_Lora_Manager.py.utils.utils",
        "py.utils.utils",
    )
    for module_name in candidate_modules:
        try:
            mod = importlib.import_module(module_name)
        except Exception:
            continue
        fn = getattr(mod, "get_lora_info", None)
        if callable(fn):
            return fn
    return None


def _build_lora_stack(loras_json):
    """
    Build a LORA_STACK list from the JSON state persisted by the JS widget.

    Each entry: {"name": str, "strength": float, "clipStrength": float, "active": bool}
    Returns a list of (lora_path, model_strength, clip_strength) tuples.
    """
    empty_result = ([], [])

    if isinstance(loras_json, str):
        raw = loras_json.strip()
        if not raw or raw == "[]":
            return empty_result
        try:
            loras = json.loads(raw)
        except Exception:
            return empty_result
    elif isinstance(loras_json, dict) and "__value__" in loras_json:
        loras = loras_json["__value__"]
    elif isinstance(loras_json, list):
        loras = loras_json
    else:
        return empty_result

    if not isinstance(loras, list):
        return empty_result

    get_lora_info = _try_get_lm_get_lora_info()
    stack = []
    trigger_words = []

    def _normalize_to_relative_lora(raw_value, fallback_name):
        candidate = str(raw_value or "").strip()
        if candidate:
            rel_path, available = get_lora_relative_path(candidate)
            if available and rel_path:
                return rel_path

            candidate_base = os.path.basename(candidate.replace("\\", "/")).strip()
            if candidate_base:
                rel_path, available = get_lora_relative_path(candidate_base)
                if available and rel_path:
                    return rel_path

        fallback = str(fallback_name or "").strip()
        if fallback:
            rel_path, available = get_lora_relative_path(fallback)
            if available and rel_path:
                return rel_path
        return fallback

    for lora in loras:
        if not isinstance(lora, dict):
            continue
        if not lora.get("active", True):
            continue

        name = str(lora.get("name", "")).strip()
        if not name:
            continue

        try:
            strength = float(lora.get("strength", 1.0))
        except (TypeError, ValueError):
            strength = 1.0

        try:
            clip_strength = float(lora.get("clipStrength", strength))
        except (TypeError, ValueError):
            clip_strength = strength

        # Prefer LM's path resolver (has full cache); fall back to folder_paths scan.
        lora_path = None
        if get_lora_info is not None:
            try:
                result = get_lora_info(name)
                if isinstance(result, tuple):
                    if len(result) >= 1 and result[0]:
                        lora_path = _normalize_to_relative_lora(result[0], name)
                    if len(result) >= 2:
                        raw_triggers = result[1]
                        if isinstance(raw_triggers, str):
                            token = raw_triggers.strip()
                            if token:
                                trigger_words.append(token)
                        elif isinstance(raw_triggers, (list, tuple, set)):
                            for trigger in raw_triggers:
                                token = str(trigger or "").strip()
                                if token:
                                    trigger_words.append(token)
            except Exception:
                pass

        if not lora_path:
            resolved, available = resolve_lora_path(name)
            lora_path = _normalize_to_relative_lora(resolved if (available and resolved) else name, name)

        stack.append((lora_path, strength, clip_strength))

    return stack, trigger_words


def _widget_entries(stack):
    """The LoRA Manager rows for one slot: name, strength, clip strength, on."""
    entries = []
    for path, strength, clip_strength in coerce_lora_stack(stack):
        name = str(path).replace("\\", "/").strip()
        if not name:
            continue
        entries.append({
            "name": name,
            "strength": strength,
            "clipStrength": clip_strength,
            "active": True,
        })
    return entries


class MultiLoraStackerLM:
    """Multi-slot LoRA stacker with per-slot and combined stack outputs."""

    NAME = "Multi Lora Stacker (LoraManager)"
    CATEGORY = "Prompt Manager"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                # JSON arrays persisted by the JS loras widget – one per slot.
                "loras_state_a": ("STRING", {"default": "[]", "multiline": True}),
                "loras_state_b": ("STRING", {"default": "[]", "multiline": True}),
                "loras_state_c": ("STRING", {"default": "[]", "multiline": True}),
                "loras_state_d": ("STRING", {"default": "[]", "multiline": True}),
            },
            "optional": {
                "stack_count": ("INT", {
                    "default": 2,
                    "min": 1,
                    "max": 4,
                    "tooltip": "Number of LoRA stacks to expose and combine.",
                }),
                "replace_from_input": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "When on, a run replaces the stacks shown here with the connected multi_lora_stack.",
                }),
                "multi_lora_stack": ("MULTI_LORA_STACK", {
                    "tooltip": "The same multi_lora_stack this node outputs. With Replace on, a run copies it into the stacks.",
                }),
            },
        }

    RETURN_TYPES = ("MULTI_LORA_STACK", "LORA_STACK", "STRING")
    RETURN_NAMES = ("multi_lora_stack", "lora_stack", "trigger_words")
    FUNCTION = "stack_multi"
    DESCRIPTION = (
        "Multi-slot LoRA stacker with a visual 4-panel UI (A / B / C / D). "
        "Outputs one MULTI_LORA_STACK payload plus one combined LORA_STACK "
        "containing A+B+C+D in order. With Replace on, a connected multi_lora_stack "
        "replaces the stacks shown on the node."
    )

    def stack_multi(
        self,
        loras_state_a="[]",
        loras_state_b="[]",
        loras_state_c="[]",
        loras_state_d="[]",
        stack_count=2,
        replace_from_input=False,
        multi_lora_stack=None,
        **kwargs,
    ):
        replaced = None
        if replace_from_input and multi_lora_stack is not None:
            incoming = normalize_lora_slots(multi_lora_stack, "a")
            replaced = {slot: _widget_entries(incoming[slot]) for slot in "abcd"}
            built = {slot: _build_lora_stack(replaced[slot]) for slot in "abcd"}
            slot_stacks = [built[slot][0] for slot in "abcd"]
            slot_triggers = [built[slot][1] for slot in "abcd"]
            occupied = [index for index, stack in enumerate(slot_stacks) if stack]
            count = (occupied[-1] + 1) if occupied else 1
        else:
            stack_a, triggers_a = _build_lora_stack(loras_state_a)
            stack_b, triggers_b = _build_lora_stack(loras_state_b)
            stack_c, triggers_c = _build_lora_stack(loras_state_c)
            stack_d, triggers_d = _build_lora_stack(loras_state_d)
            count = max(1, min(4, int(stack_count or 2)))
            slot_stacks = [stack_a, stack_b, stack_c, stack_d]
            slot_triggers = [triggers_a, triggers_b, triggers_c, triggers_d]
        slot_keys = ["a", "b", "c", "d"]

        multi_lora_stack = {}
        combined_lora_stack = []
        trigger_words = []
        for i in range(4):
            if i < count:
                multi_lora_stack[slot_keys[i]] = slot_stacks[i]
                combined_lora_stack.extend(slot_stacks[i])
                trigger_words.extend(slot_triggers[i])
            else:
                multi_lora_stack[slot_keys[i]] = []

        trigger_words_text = ",, ".join(trigger_words) if trigger_words else ""
        result = (multi_lora_stack, combined_lora_stack, trigger_words_text)
        if replaced is None:
            return result
        return {"ui": {"pm_replace": [{**replaced, "stack_count": count}]}, "result": result}


class MultiLoraCombine:
    """Combine optional multi stack + optional A/B/C/D stacks into one MULTI_LORA_STACK."""

    NAME = "Multi LoRA Combine"
    CATEGORY = "Prompt Manager"
    DEPRECATED = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {},
            "optional": {
                "multi_lora_stack": ("MULTI_LORA_STACK", {
                    "tooltip": "Optional existing MULTI_LORA_STACK to merge into.",
                }),
                "lora_stack_a": ("LORA_STACK", {
                    "tooltip": "Optional stack to append to slot A.",
                }),
                "lora_stack_b": ("LORA_STACK", {
                    "tooltip": "Optional stack to append to slot B.",
                }),
                "lora_stack_c": ("LORA_STACK", {
                    "tooltip": "Optional stack to append to slot C.",
                }),
                "lora_stack_d": ("LORA_STACK", {
                    "tooltip": "Optional stack to append to slot D.",
                }),
            },
        }

    RETURN_TYPES = ("MULTI_LORA_STACK",)
    RETURN_NAMES = ("multi_lora_stack",)
    FUNCTION = "combine_multi"
    DESCRIPTION = (
        "Combine an optional MULTI_LORA_STACK with optional LORA_STACK A/B/C/D "
        "inputs and output one MULTI_LORA_STACK payload."
    )

    def combine_multi(
        self,
        multi_lora_stack=None,
        lora_stack_a=None,
        lora_stack_b=None,
        lora_stack_c=None,
        lora_stack_d=None,
        **kwargs,
    ):
        # A plain LoRA stack (the Prompt Manager's when one slot has LoRAs) is slot A.
        slots = normalize_lora_slots(multi_lora_stack, "a")
        out_a, out_b, out_c, out_d = (slots[slot] for slot in "abcd")

        # Append separate stack inputs to each slot (if connected).
        out_a.extend(coerce_lora_stack(lora_stack_a))
        out_b.extend(coerce_lora_stack(lora_stack_b))
        out_c.extend(coerce_lora_stack(lora_stack_c))
        out_d.extend(coerce_lora_stack(lora_stack_d))

        merged = {
            "a": out_a,
            "b": out_b,
            "c": out_c,
            "d": out_d,
        }
        return (merged,)


class MultiLoraSplitter:
    """Split one MULTI_LORA_STACK payload into A/B/C/D LORA_STACK outputs."""

    NAME = "Multi LoRA Splitter"
    CATEGORY = "Prompt Manager"
    DEPRECATED = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "multi_lora_stack": ("MULTI_LORA_STACK", {
                    "tooltip": "Input MULTI_LORA_STACK payload to split into A/B/C/D stacks.",
                }),
            },
        }

    RETURN_TYPES = ("LORA_STACK", "LORA_STACK", "LORA_STACK", "LORA_STACK")
    RETURN_NAMES = ("lora_stack_a", "lora_stack_b", "lora_stack_c", "lora_stack_d")
    FUNCTION = "split_multi"
    DESCRIPTION = "Split a MULTI_LORA_STACK payload into LORA_STACK outputs A/B/C/D."

    def split_multi(self, multi_lora_stack, **kwargs):
        # A plain LoRA stack (the Prompt Manager's when one slot has LoRAs) is slot A.
        slots = normalize_lora_slots(multi_lora_stack, "a")
        return tuple(slots[slot] for slot in "abcd")


class MultiLoraRelay:
    """LoRA stacks in and out as one set of slots A-D and as four plain stacks: a stack wired to a slot is appended
    to it, so the node combines and splits, and passes through on both ends like Recipe Relay."""

    CATEGORY = "Prompt Manager"

    @classmethod
    def INPUT_TYPES(cls):
        slots = {f"lora_stack_{slot}": ("LORA_STACK", {"tooltip": f"Appended to slot {slot.upper()}."}) for slot in "abcd"}
        return {
            "required": {},
            "optional": {
                "lora_stacks": ("LORA_STACK,MULTI_LORA_STACK", {
                    "tooltip": "LoRA stacks for slots A-D, from a Prompt Manager or another relay; a plain LoRA stack is slot A.",
                }),
                **slots,
            },
        }

    RETURN_TYPES = ("MULTI_LORA_STACK", "LORA_STACK", "LORA_STACK", "LORA_STACK", "LORA_STACK")
    RETURN_NAMES = ("lora_stacks", "lora_stack_a", "lora_stack_b", "lora_stack_c", "lora_stack_d")
    FUNCTION = "relay"
    DESCRIPTION = "Combine and split LoRA stacks: slots A-D come in as one set and as separate stacks, and go out both ways."

    def relay(self, lora_stacks=None, lora_stack_a=None, lora_stack_b=None, lora_stack_c=None, lora_stack_d=None):
        incoming = normalize_lora_slots(lora_stacks, "a")
        added = {"a": lora_stack_a, "b": lora_stack_b, "c": lora_stack_c, "d": lora_stack_d}
        out = {slot: incoming[slot] + coerce_lora_stack(added[slot]) for slot in "abcd"}
        return (out, out["a"], out["b"], out["c"], out["d"])


class LoraStackCombine:
    """Combine up to four LORA_STACK inputs into one merged LORA_STACK output."""

    NAME = "LoRA Stack Combine"
    CATEGORY = "Prompt Manager"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {},
            "optional": {
                "lora_stack_a": ("LORA_STACK", {
                    "tooltip": "Optional LORA_STACK to append first.",
                }),
                "lora_stack_b": ("LORA_STACK", {
                    "tooltip": "Optional LORA_STACK to append second.",
                }),
                "lora_stack_c": ("LORA_STACK", {
                    "tooltip": "Optional LORA_STACK to append third.",
                }),
                "lora_stack_d": ("LORA_STACK", {
                    "tooltip": "Optional LORA_STACK to append fourth.",
                }),
            },
        }

    RETURN_TYPES = ("LORA_STACK",)
    RETURN_NAMES = ("lora_stack",)
    FUNCTION = "combine_lora_stacks"
    DESCRIPTION = "Combine up to four LORA_STACK inputs into one LORA_STACK output."

    def combine_lora_stacks(
        self,
        lora_stack_a=None,
        lora_stack_b=None,
        lora_stack_c=None,
        lora_stack_d=None,
        **kwargs,
    ):
        merged = []
        merged.extend(coerce_lora_stack(lora_stack_a))
        merged.extend(coerce_lora_stack(lora_stack_b))
        merged.extend(coerce_lora_stack(lora_stack_c))
        merged.extend(coerce_lora_stack(lora_stack_d))
        return (merged,)
