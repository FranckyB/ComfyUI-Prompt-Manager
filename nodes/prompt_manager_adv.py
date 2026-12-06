"""
ComfyUI Prompt Manager Advanced - Extended prompt management with LoRA stack support
Saves prompts along with associated LoRA configurations
"""
import os
import json
from datetime import datetime, timezone
import server
from ..py.lora_stacks import (
    has_meaningful_workflow_data,
    normalize_workflow_loras,
    derive_prompt_fields,
    combine_lora_inputs,
    flatten_lora_slots,
    merge_prompt_composer_input_data,
    MODEL_SLOT_KEYS,
    LORA_MODE_PROMPT_ONLY,
    LORA_MODE_COMBINE,
    LORA_MODE_INPUT_ONLY,
    LORA_MODES,
    PROMPT_MANAGER_RECIPE_KEY,
)
from ..py.lora_utils import (
    get_available_loras,
    normalize_path_separators,
    strip_lora_extension,
    get_lora_relative_path,
)
from ..py.prompt_metadata import record_prompt
from ..py.prompt_store import is_hidden_key, load_prompts, save_prompts
from ..py.workflow_data_utils import ensure_v2_recipe_data, to_json_safe_workflow_data, build_v2_recipe_data_from_prompt


class PromptManagerAdvanced:
    """
    Advanced Prompt Manager with LoRA stack integration.
    Supports saving/loading prompts with associated LoRA configurations.
    Features two LoRA stack inputs/outputs for dual LoRA workflows (e.g., Wan video).
    Legacy: kept for saved workflows; Prompt Manager (PromptManagerV2) replaces it.
    """

    DEPRECATED = True

    def __init__(self):
        # Per node: the last run's prompt, input LoRA paths and input prompt, to tell when the frontend resets.
        self._last_known_state = {}

    @classmethod
    def INPUT_TYPES(s):
        prompts_data = load_prompts()
        categories = list(prompts_data.keys()) if prompts_data else ["Default"]

        all_prompts = set()
        for category_prompts in prompts_data.values():
            all_prompts.update(k for k in category_prompts.keys() if not is_hidden_key(k))

        all_prompts.add("")
        all_prompts_list = sorted(list(all_prompts))

        first_category = categories[0] if categories else "Default"

        # Get first prompt from first category
        # Keep new node instances empty until the user explicitly selects a prompt.
        first_prompt = ""
        first_prompt_text = ""

        return {
            "required": {
                "category": (categories, {"default": first_category}),
                "name": (all_prompts_list, {"default": first_prompt}),
                "use_prompt_input": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Toggle to use connected prompt input instead of internal text"}),
                "use_lora_input": (LORA_MODES, {
                    "default": LORA_MODE_PROMPT_ONLY,
                    "tooltip": (
                        "LoRA mode. Prompt LoRAs Only = use saved prompt stacks only. "
                        "Combine LoRAs = merge connected stacks with prompt stacks. "
                        "Input LoRAs Only = use only connected input stacks."
                    ),
                }),
                "text": ("STRING", {
                    "multiline": True,
                    "default": first_prompt_text,
                    "placeholder": "Enter prompt text",
                    "dynamicPrompts": False,
                    "tooltip": "Enter prompt text directly"
                }),
            },
            "optional": {
                "prompt": ("STRING", {"multiline": True, "forceInput": True, "lazy": True, "tooltip": "Connect prompt text input here"}),
                "manager_data": ("MANAGER_DATA", {"forceInput": True, "tooltip": "Optional saved recipe or composer payload."}),
                "lora_stack_a": ("LORA_STACK,MULTI_LORA_STACK", {"forceInput": True, "tooltip": "First LoRA stack input. Accepts LORA_STACK or MULTI_LORA_STACK."}),
                "lora_stack_b": ("LORA_STACK,MULTI_LORA_STACK", {"forceInput": True, "tooltip": "Second LoRA stack input. Accepts LORA_STACK or MULTI_LORA_STACK."}),
                "trigger_words": ("STRING", {"forceInput": True, "tooltip": "Comma-separated trigger words to append to prompt"}),
            },
            "hidden": {
                "unique_id": "UNIQUE_ID",
                "loras_a_toggle": "STRING",
                "loras_b_toggle": "STRING",
                "loras_c_toggle": "STRING",
                "loras_d_toggle": "STRING",
                "trigger_words_toggle": "STRING",
                "extra_pnginfo": "EXTRA_PNGINFO",
                "api_prompt": "PROMPT",
            }
        }

    CATEGORY = "Prompt Manager/Prompts"
    DESCRIPTION = "Full-featured prompt manager with multi-slot LoRA stack support, trigger words, and thumbnail browser."
    RETURN_TYPES = ("STRING", "LORA_STACK", "LORA_STACK", "MULTI_LORA_STACK", "MANAGER_DATA")
    RETURN_NAMES = ("prompt", "lora_stack_a", "lora_stack_b", "multi_lora_stack", "manager_data")
    OUTPUT_TOOLTIPS = ("", "", "", "", "Prompt, LoRAs and saved recipe data; connect to Library Manager to save it.")
    FUNCTION = "get_prompt"
    OUTPUT_NODE = True

    @staticmethod
    def _normalize_lora_input_mode(mode_value):
        """Normalize legacy bool/new string modes to canonical dropdown values."""
        if mode_value is False:
            return LORA_MODE_PROMPT_ONLY
        if mode_value is True:
            return LORA_MODE_COMBINE

        value = str(mode_value or "").strip()
        if value in LORA_MODES:
            return value

        lowered = value.lower()
        if lowered in ("off", "false", "0", "prompt", "prompt only", "prompt loras", "prompt loras only"):
            return LORA_MODE_PROMPT_ONLY
        if lowered in ("on", "true", "1", "combine", "combine loras"):
            return LORA_MODE_COMBINE
        if lowered in ("2", "input", "input only", "input loras", "input loras only"):
            return LORA_MODE_INPUT_ONLY

        return LORA_MODE_PROMPT_ONLY

    @staticmethod
    def _should_use_combined_loras(mode_value):
        return PromptManagerAdvanced._normalize_lora_input_mode(mode_value) == LORA_MODE_COMBINE

    @staticmethod
    def _should_use_input_only_loras(mode_value):
        return PromptManagerAdvanced._normalize_lora_input_mode(mode_value) == LORA_MODE_INPUT_ONLY

    @classmethod
    def IS_CHANGED(cls, category, name, use_prompt_input, use_lora_input=LORA_MODE_PROMPT_ONLY, text="", **kwargs):
        """
        Track changes to the node's inputs to determine if re-execution is needed.
        Returns a tuple of relevant values that should trigger re-execution when changed.
        """
        # Get optional inputs
        prompt_input = kwargs.get('prompt', None)
        lora_stack_a = kwargs.get('lora_stack_a', None)
        lora_stack_b = kwargs.get('lora_stack_b', None)
        trigger_words = kwargs.get('trigger_words', None)
        # Return tuple of all values that should trigger re-execution when changed
        # Convert lists/objects to strings for hashable comparison
        return (
            category,
            name,
            use_prompt_input,
            cls._normalize_lora_input_mode(use_lora_input),
            text,
            str(prompt_input) if prompt_input else None,
            str(lora_stack_a) if lora_stack_a else None,
            str(lora_stack_b) if lora_stack_b else None,
            trigger_words,
        )

    @classmethod
    def VALIDATE_INPUTS(cls, name, input_types=None, **kwargs):
        """Allow any name and validate optional LoRA input socket types."""
        for key in ("lora_stack_a", "lora_stack_b"):
            t = (input_types or {}).get(key) if isinstance(input_types, dict) else None
            if t is None:
                continue
            if t not in ("LORA_STACK", "MULTI_LORA_STACK"):
                return f"Unsupported type for {key}: {t}"
        return True

    def _merge_lora_stacks(self, preset_stack, connected_stack):
        """
        Merge preset loras with connected loras, avoiding duplicates.
        Preset loras come first, then connected loras that aren't already in preset.

        Args:
            preset_stack: List of tuples from saved preset
            connected_stack: List of tuples from connected input

        Returns:
            Combined lora stack with no duplicates (by lora name, case-insensitive)
        """
        if not connected_stack:
            return preset_stack if preset_stack else []
        if not preset_stack:
            return list(connected_stack)

        # Build set of lora names from preset (case-insensitive)
        preset_names = set()
        for lora_path, _, _ in preset_stack:
            # Normalize path separators for OS-aware basename extraction
            normalized_path = normalize_path_separators(lora_path)
            lora_name = strip_lora_extension(os.path.basename(normalized_path)).lower()
            preset_names.add(lora_name)

        # Start with preset, add non-duplicate connected loras
        merged = list(preset_stack)
        for lora_path, model_strength, clip_strength in connected_stack:
            # Normalize path separators for OS-aware basename extraction
            normalized_path = normalize_path_separators(lora_path)
            lora_name = strip_lora_extension(os.path.basename(normalized_path)).lower()
            if lora_name not in preset_names:
                merged.append((lora_path, model_strength, clip_strength))
                preset_names.add(lora_name)  # Prevent duplicates within connected too

        return merged

    def _process_lora_toggle(self, lora_stack, toggle_data):
        """
        Process lora stack with toggle data to filter active loras and apply strength adjustments.
        Also attempts to resolve LoRA paths that may not exist locally by searching by name.

        Args:
            lora_stack: List of tuples (lora_path, model_strength, clip_strength)
            toggle_data: JSON string or list of toggle states [{name, active, strength}, ...]

        Returns:
            Filtered lora stack with adjusted strengths and resolved paths
        """
        if not lora_stack:
            return []

        if not toggle_data:
            # Even without toggle data, still try to resolve paths (skip unfound)
            resolved_stack = []
            lora_files = get_available_loras()
            for lora_path, model_strength, clip_strength in lora_stack:
                resolved_path, found = self._resolve_lora_path_with_status(lora_path, lora_files)
                if found:
                    resolved_stack.append((resolved_path, model_strength, clip_strength))
                else:
                    print(f"[PromptManagerAdvanced] Skipping unfound LoRA: {lora_path}")
            return resolved_stack

        # Parse toggle data if it's a string
        try:
            if isinstance(toggle_data, str):
                toggle_data = json.loads(toggle_data)
        except (json.JSONDecodeError, TypeError):
            return list(lora_stack)

        if not isinstance(toggle_data, list):
            return list(lora_stack)

        # Create a map of toggle states by lora name (case-insensitive)
        toggle_map = {}
        for item in toggle_data:
            if isinstance(item, dict):
                name = item.get('name', '')
                toggle_map[name.lower()] = {
                    'active': item.get('active', True),
                    'strength': item.get('strength'),
                    'original_name': name  # Keep original for debugging
                }

        # Filter and adjust lora stack
        filtered_stack = []
        lora_files = get_available_loras()

        for lora_path, model_strength, clip_strength in lora_stack:
            # Extract lora name from path - normalize separators for OS-aware basename extraction
            normalized_path = normalize_path_separators(lora_path)
            lora_name = strip_lora_extension(os.path.basename(normalized_path))

            # Check toggle state (case-insensitive lookup)
            toggle_state = toggle_map.get(lora_name.lower(), {'active': True, 'strength': None})

            if not toggle_state['active']:
                continue  # Skip inactive loras

            # Apply strength adjustment if provided
            if toggle_state['strength'] is not None:
                adjusted_strength = float(toggle_state['strength'])
                # Scale both model and clip strength proportionally
                ratio = adjusted_strength / model_strength if model_strength != 0 else 1.0
                model_strength = adjusted_strength
                clip_strength = clip_strength * ratio

            # Try to resolve the path to a local LoRA - skip if not found
            resolved_path, found = self._resolve_lora_path_with_status(lora_path, lora_files)
            if found:
                filtered_stack.append((resolved_path, model_strength, clip_strength))

        return filtered_stack

    def _resolve_lora_path_with_status(self, lora_path, lora_files):
        """
        Try to resolve a LoRA path to an available local LoRA.
        First checks if the exact path exists, then searches by name.

        Args:
            lora_path: The original path from the stack
            lora_files: List of available LoRA files

        Returns:
            Tuple of (resolved_path, found) - path and whether it was found
        """
        # Check if exact path exists
        if lora_path in lora_files:
            return lora_path, True

        # Try to find by name
        lora_name = strip_lora_extension(os.path.basename(lora_path))
        found_path, found = get_lora_relative_path(lora_name)
        if found:
            return found_path, True

        # Not found
        return lora_path, False

    def get_prompt(self, category, name, use_prompt_input, use_lora_input=LORA_MODE_PROMPT_ONLY,
                   text="", prompt=None, manager_data=None, lora_stack_a=None, lora_stack_b=None,
                   trigger_words=None,
                   unique_id=None, loras_a_toggle=None, loras_b_toggle=None, loras_c_toggle=None, loras_d_toggle=None, trigger_words_toggle=None,
                   extra_pnginfo=None, api_prompt=None):
        """Return the prompt text and filtered lora stacks based on toggle states"""
        toggles = {"a": loras_a_toggle, "b": loras_b_toggle, "c": loras_c_toggle, "d": loras_d_toggle}
        inputs = combine_lora_inputs(lora_stack_a, lora_stack_b)
        input_paths = {slot: [path for path, _, _ in inputs.get(slot, [])] for slot in MODEL_SLOT_KEYS}
        prompt_input_text = prompt if prompt else ""

        # Tell the frontend to reset its toggles when the prompt changed, when the input LoRAs and the input prompt
        # changed together (a new extraction), or when the input LoRAs were cleared; not when only toggles changed.
        node_key = str(unique_id) if unique_id else "default"
        last = self._last_known_state.get(node_key, {"prompt_key": "", "input_paths": {slot: [] for slot in MODEL_SLOT_KEYS}, "prompt_input_text": ""})
        prompt_key = f"{category}|{name}"
        input_loras_changed = input_paths != last["input_paths"]
        loras_were_cleared = any(last["input_paths"].values()) and not any(input_paths.values())
        should_reset = (prompt_key != last["prompt_key"]
                        or (input_loras_changed and prompt_input_text != last["prompt_input_text"])
                        or loras_were_cleared)
        self._last_known_state[node_key] = {"prompt_key": prompt_key, "input_paths": input_paths, "prompt_input_text": prompt_input_text}

        lora_input_mode = self._normalize_lora_input_mode(use_lora_input)
        use_combined_loras = self._should_use_combined_loras(lora_input_mode)
        use_input_only_loras = self._should_use_input_only_loras(lora_input_mode)

        prompt_entry = load_prompts().get(category, {}).get(name, {})
        if not isinstance(prompt_entry, dict):
            prompt_entry = {}
        stored_prompt_wf = prompt_entry.get("workflow_data")
        connected_recipe_data = ensure_v2_recipe_data(manager_data, source="PromptManagerAdvanced") if isinstance(manager_data, dict) else None
        resolved_workflow_data = connected_recipe_data or (ensure_v2_recipe_data(stored_prompt_wf, source="PromptManagerAdvanced") if isinstance(stored_prompt_wf, dict) else None)
        workflow_fields = derive_prompt_fields(resolved_workflow_data)

        # The prompt input when it is on and has text, else the typed text, else the recipe's prompt.
        if use_prompt_input and prompt:
            output_text = prompt
        else:
            output_text = text if text else ""
            if not output_text.strip() and workflow_fields.get("prompt"):
                output_text = workflow_fields.get("prompt", "")

        trigger_words_display = self._process_trigger_words(trigger_words, trigger_words_toggle)
        active_trigger_words = self._get_active_trigger_words(trigger_words_toggle, trigger_words)

        update = {}
        out_stacks = {}
        for slot in MODEL_SLOT_KEYS:
            toggle = toggles[slot]
            connected = inputs.get(slot)
            # The connected LoRAs as they came in, for the frontend to notice an input change.
            input_display = self._format_loras_for_display(connected) if connected else []

            # Strengths before any adjustment, for "Reset Strength": the saved prompt's, then the inputs'.
            original_strengths = {}
            for lora in prompt_entry.get(f"loras_{slot}", []) if category and name else []:
                if lora.get("name"):
                    original_strengths[lora["name"]] = lora.get("strength", lora.get("model_strength", 1.0))
            for lora in input_display:
                if lora.get("name") and lora["name"] not in original_strengths:
                    original_strengths[lora["name"]] = lora.get("strength", lora.get("model_strength", 1.0))

            # The prompt's own LoRAs: the saved toggle payload, else the recipe's LoRAs.
            recipe_loras = [lora for lora in workflow_fields.get(f"loras_{slot}", []) if isinstance(lora, dict) and lora.get("name")]
            preset_stack = self._build_stack_from_toggle(toggle) if toggle else []
            all_preset_loras = self._get_all_loras_from_toggle(toggle) if toggle else []
            if not toggle:
                preset_stack = [
                    (lora.get("name", ""), lora.get("strength", lora.get("model_strength", 1.0)),
                     lora.get("clip_strength", lora.get("strength", lora.get("model_strength", 1.0))))
                    for lora in recipe_loras
                ]
                all_preset_loras = [
                    {
                        "name": lora.get("name", ""),
                        "strength": float(lora.get("strength", lora.get("model_strength", 1.0))),
                        "clip_strength": float(lora.get("clip_strength", lora.get("strength", lora.get("model_strength", 1.0)))),
                        "active": lora.get("active", True),
                        "available": bool(lora.get("available", True)),
                    }
                    for lora in recipe_loras
                ]

            if use_input_only_loras:
                stack = connected or []
            elif use_combined_loras and connected:
                stack = self._merge_lora_stacks(preset_stack, connected)
            else:
                stack = preset_stack

            out_stacks[slot] = self._process_lora_toggle(stack, None if use_input_only_loras else toggle) or []
            if use_input_only_loras:
                display = self._format_loras_for_display(stack)
                unavailable = [lora.get("name") for lora in display if lora.get("available") is False]
            else:
                display = self._format_loras_for_display_with_unavailable(stack, all_preset_loras)
                unavailable = [lora["name"] for lora in all_preset_loras if not lora.get("available", False)]

            update[f"loras_{slot}"] = display
            update[f"input_loras_{slot}"] = input_display
            update[f"unavailable_loras_{slot}"] = unavailable
            update[f"original_strengths_{slot}"] = original_strengths

        if unique_id is not None:
            server.PromptServer.instance.send_sync("prompt-manager-advanced-update", {
                "node_id": unique_id,
                "prompt": output_text,
                "use_prompt_input": use_prompt_input,
                "prompt_input": prompt,
                **update,
                "trigger_words": trigger_words_display,
                "connected_thumbnail": None,
                "should_reset": should_reset,
                "lora_input_mode": lora_input_mode,
                "use_lora_input": use_combined_loras,
                "use_input_only_loras": use_input_only_loras,
                "has_multi_lora_input": bool(inputs.get("c") or inputs.get("d")),
            })

        final_output = self._append_trigger_words_to_prompt(output_text, active_trigger_words)

        # Saver nodes embed the final prompt as typed text, not the link that fed it.
        record_prompt(unique_id, final_output, extra_pnginfo, api_prompt, toggle="use_prompt_input", link_input="prompt", text_index=4)

        out_workflow_data = build_v2_recipe_data_from_prompt(
            prompt_text=final_output,
            negative_prompt=str(workflow_fields.get("negative_prompt", "") or ""),
            **{f"loras_{slot}": update[f"loras_{slot}"] for slot in MODEL_SLOT_KEYS},
            source="PromptManagerAdvanced",
            base_recipe_data=resolved_workflow_data,
        )
        out_workflow_data = merge_prompt_composer_input_data(
            out_workflow_data,
            input_prompt=prompt_input_text,
            prompt_enabled=bool(use_prompt_input and prompt_input_text),
            input_lora_stack=flatten_lora_slots(out_stacks),
        )
        out_workflow_data[PROMPT_MANAGER_RECIPE_KEY] = {"category": category, "name": name}

        return (final_output, out_stacks["a"], out_stacks["b"], out_stacks, out_workflow_data)

    def check_lazy_status(self, category, name, use_prompt_input, use_lora_input=LORA_MODE_PROMPT_ONLY,
                          text="", prompt=None, lora_stack_a=None, lora_stack_b=None,
                          trigger_words=None,
                          unique_id=None, loras_a_toggle=None, loras_b_toggle=None, loras_c_toggle=None, loras_d_toggle=None,
                          trigger_words_toggle=None, extra_pnginfo=None, api_prompt=None,
                          **kwargs):
        """Tell ComfyUI which lazy inputs are needed based on current settings.

        When use_prompt_input is enabled, we need to request the prompt_input
        so ComfyUI will evaluate any connected nodes.
        """
        needed = []
        if use_prompt_input:
            needed.append("prompt")
        return needed

    def _build_stack_from_toggle(self, toggle_data):
        """
        Build a lora stack from toggle data by resolving paths at runtime.
        This is used when no input stack is connected but we have saved lora data.
        """
        if not toggle_data:
            return []

        # Parse toggle data if it's a string
        try:
            if isinstance(toggle_data, str):
                toggle_data = json.loads(toggle_data)
        except (json.JSONDecodeError, TypeError):
            return []

        if not isinstance(toggle_data, list):
            return []

        stack = []
        missing_loras = []

        for item in toggle_data:
            if not isinstance(item, dict):
                continue

            lora_name = item.get('name', '')
            if not lora_name:
                continue

            # Skip inactive loras
            if item.get('active', True) is False:
                continue

            # Resolve the path at runtime
            relative_path, found = get_lora_relative_path(lora_name)

            if not found:
                missing_loras.append(lora_name)
                continue  # Skip missing loras

            strength = float(item.get('strength', 1.0))
            clip_strength = float(item.get('clip_strength', strength))

            stack.append((relative_path, strength, clip_strength))

        # Log warning for missing loras
        if missing_loras:
            print(f"[PromptManagerAdvanced] Warning: Could not find LoRAs: {', '.join(missing_loras)}")

        return stack

    def _format_loras_for_display(self, lora_stack):
        """Format lora stack for frontend display, checking availability and deduplicating by name"""
        if not lora_stack:
            return []

        display_list = []
        seen_names = set()  # Track seen LoRA names (case-insensitive) to avoid duplicates
        lora_files = get_available_loras()

        for lora_path, model_strength, clip_strength in lora_stack:
            # Normalize path separators for OS-aware basename extraction
            normalized_path = normalize_path_separators(lora_path)
            lora_name = strip_lora_extension(os.path.basename(normalized_path))
            lora_name_lower = lora_name.lower()

            # Skip if we've already added this LoRA (case-insensitive)
            if lora_name_lower in seen_names:
                continue

            # Check if LoRA is available locally
            # First try exact path match, then try name-based search
            available = False
            resolved_path = lora_path

            # Check if exact path exists in available loras
            if lora_path in lora_files:
                available = True
                resolved_path = lora_path
            else:
                # Try to find by name
                found_path, found = get_lora_relative_path(lora_name)
                if found:
                    available = True
                    resolved_path = found_path

            display_list.append({
                "name": lora_name,
                "path": resolved_path,
                "model_strength": model_strength,
                "clip_strength": clip_strength,
                "active": True,
                "strength": model_strength,
                "available": available,
            })
            seen_names.add(lora_name_lower)

        return display_list

    def _get_all_loras_from_toggle(self, toggle_data):
        """
        Get ALL loras from toggle data including unavailable ones.
        Returns list of dicts with name, strength, active, and available status.
        Used for building complete display list.
        """
        if not toggle_data:
            return []

        try:
            if isinstance(toggle_data, str):
                toggle_data = json.loads(toggle_data)
        except (json.JSONDecodeError, TypeError):
            return []

        if not isinstance(toggle_data, list):
            return []

        all_loras = []
        for item in toggle_data:
            if not isinstance(item, dict):
                continue

            lora_name = item.get('name', '')
            if not lora_name:
                continue

            # Check availability using same fuzzy matching as actual loading
            # UI should match what Python will actually do
            _, found = get_lora_relative_path(lora_name)

            all_loras.append({
                "name": lora_name,
                "strength": float(item.get('strength', 1.0)),
                "clip_strength": float(item.get('clip_strength', item.get('strength', 1.0))),
                "active": item.get('active', True),
                "available": found,
            })

        return all_loras

    def _format_loras_for_display_with_unavailable(self, lora_stack, all_preset_loras):
        """
        Format lora stack for frontend display, including unavailable preset loras.
        This ensures the UI shows all saved loras even if they're not found locally.
        """
        # Start with the available loras from the stack
        display_list = self._format_loras_for_display(lora_stack) if lora_stack else []
        preset_by_name = {
            str(item.get('name', '')).lower(): item
            for item in (all_preset_loras or [])
            if isinstance(item, dict) and item.get('name')
        }

        # Preserve active state from preset/toggle/workflow payload for rows
        # that are already present in the display list.
        for row in display_list:
            row_name_lower = str(row.get('name', '')).lower()
            preset = preset_by_name.get(row_name_lower)
            if preset is not None:
                row['active'] = preset.get('active', True)

        seen_names = set(item['name'].lower() for item in display_list)

        # Add any unavailable preset loras that aren't already in the list
        for lora in all_preset_loras:
            lora_name_lower = lora['name'].lower()
            if lora_name_lower not in seen_names:
                display_list.append({
                    "name": lora['name'],
                    "path": lora['name'],  # Just use name as path for unavailable
                    "model_strength": lora['strength'],
                    "clip_strength": lora['clip_strength'],
                    "active": lora['active'],
                    "strength": lora['strength'],
                    "available": lora['available'],
                })
                seen_names.add(lora_name_lower)

        return display_list

    def _process_trigger_words(self, connected_trigger_words, toggle_data):
        """
        Process trigger words from connected input and saved toggle states.
        Connected-origin words are pruned when missing, while prompt-saved words remain.
        """
        connected_words = []
        connected_word_set = set()
        if connected_trigger_words and isinstance(connected_trigger_words, str):
            connected_words = [w.strip() for w in connected_trigger_words.split(',,') if w.strip()]
            connected_word_set = {w.lower() for w in connected_words}

        # Parse saved toggle data
        saved_words = {}
        if toggle_data:
            try:
                if isinstance(toggle_data, str):
                    toggle_data = json.loads(toggle_data)
                if isinstance(toggle_data, list):
                    for item in toggle_data:
                        if isinstance(item, dict) and item.get('text'):
                            word = item['text'].strip()
                            word_lower = word.lower()
                            from_input = item.get('fromInput') is True
                            if from_input and word_lower not in connected_word_set:
                                continue
                            saved_words[word.lower()] = {
                                'text': word,
                                'active': item.get('active', True),
                                'fromInput': from_input,
                            }
            except (json.JSONDecodeError, TypeError):
                pass

        # Merge: saved words + new connected words (no duplicates)
        result = []
        seen = set()

        # First, add all saved words (preserving their state)
        for word_lower, data in saved_words.items():
            if word_lower not in seen:
                result.append({
                    'text': data['text'],
                    'active': data['active'],
                    'source': 'connected' if data.get('fromInput') else 'saved',
                    'fromInput': data.get('fromInput', False),
                })
                seen.add(word_lower)

        # Then add connected words that aren't already saved
        for word in connected_words:
            word_lower = word.lower()
            if word_lower not in seen:
                result.append({
                    'text': word,
                    'active': True,
                    'source': 'connected',
                    'fromInput': True,
                })
                seen.add(word_lower)

        return result

    def _get_active_trigger_words(self, toggle_data, connected_trigger_words=None):
        """
        Get list of active trigger word strings from toggle data and connected input.
        Connected-origin words are pruned when missing, while prompt-saved words remain.
        """
        active_words = []
        active_seen = set()
        saved_seen = set()
        has_authoritative_toggle_data = False
        connected_word_set = set()

        if connected_trigger_words and isinstance(connected_trigger_words, str):
            connected_word_set = {
                word.strip().lower()
                for word in connected_trigger_words.split(',,')
                if word.strip()
            }

        # First, get active words from saved toggle data
        if toggle_data is not None:
            try:
                if isinstance(toggle_data, str):
                    toggle_data = json.loads(toggle_data)
                if isinstance(toggle_data, list):
                    has_authoritative_toggle_data = True
                    for item in toggle_data:
                        if not isinstance(item, dict):
                            continue
                        word = item.get('text', '').strip()
                        if not word:
                            continue

                        word_lower = word.lower()
                        if item.get('fromInput') is True and word_lower not in connected_word_set:
                            continue
                        saved_seen.add(word_lower)

                        if item.get('active', True) and word_lower not in active_seen:
                            active_words.append(word)
                            active_seen.add(word_lower)
            except (json.JSONDecodeError, TypeError):
                pass

        # Also include connected trigger words that aren't already in the saved data
        # but only when no authoritative toggle payload exists yet.
        if (not has_authoritative_toggle_data) and connected_trigger_words and isinstance(connected_trigger_words, str):
            for word in connected_trigger_words.split(',,'):
                word = word.strip()
                word_lower = word.lower()
                if word and word_lower not in saved_seen and word_lower not in active_seen:
                    active_words.append(word)
                    active_seen.add(word_lower)

        return active_words

    def _append_trigger_words_to_prompt(self, prompt, trigger_words):
        """
        Prepend trigger words before the prompt.
        Ensures the trigger-word block ends with punctuation; if it doesn't end with
        period/comma/colon, append a comma.
        """
        if not trigger_words:
            return prompt

        trigger_block = ', '.join(trigger_words).strip()
        if not trigger_block:
            return prompt

        if not trigger_block.endswith(('.', ',', ':')):
            trigger_block += ','

        prompt = str(prompt or '').strip()
        if not prompt:
            return trigger_block

        return f"{trigger_block} {prompt}"


# API Routes for Advanced Prompt Manager

def _normalize_saved_loras(loras):
    """LoRAs from the frontend in the saved schema; the path is kept when present for a lossless restore."""
    return [
        {
            "name": lora.get("name"),
            "path": lora.get("path", lora.get("name")),
            "strength": lora.get("strength", lora.get("model_strength", 1.0)),
            "clip_strength": lora.get("clip_strength", lora.get("strength", 1.0)),
            "active": lora.get("active", True),
            "available": bool(lora.get("available", True)),
        }
        for lora in loras
        if isinstance(lora, dict) and lora.get("name")
    ]


def _normalize_trigger_words(words):
    """Trigger words as {text, active}, each once whatever its case."""
    normalized = []
    seen = set()
    for word in words:
        if isinstance(word, dict) and word.get("text"):
            text, active = word["text"].strip(), word.get("active", True)
        elif isinstance(word, str):
            text, active = word.strip(), True
        else:
            continue
        if text and text.lower() not in seen:
            normalized.append({"text": text, "active": active})
            seen.add(text.lower())
    return normalized


# Keys the save route writes; any other key on a saved prompt (workflow_config from RecipeManager, future fields)
# is kept as it was.
_SAVED_KEYS = {"prompt", "negative_prompt", "loras_a", "loras_b", "loras_c", "loras_d", "trigger_words", "thumbnail", "nsfw", "workflow_data", "saved_from", "saved_at"}


@server.PromptServer.instance.routes.post("/prompt-manager-advanced/save-prompt")
async def save_prompt_advanced(request):
    """Save a prompt with its LoRAs, trigger words and recipe data; old_category / old_name rename or move it."""
    try:
        data = await request.json()
        category = data.get("category", "").strip()
        name = data.get("name", "").strip()
        text = data.get("text", "").strip()
        old_category = data.get("old_category", "").strip() or category
        old_name = data.get("old_name", "").strip() or name

        if not category or not name:
            return server.web.json_response({"success": False, "error": "Category and name are required"})

        prompts = load_prompts()

        if category not in prompts:
            prompts[category] = {}

        source_prompts = prompts.get(old_category, {}) if isinstance(prompts.get(old_category), dict) else {}
        target_prompts = prompts[category]

        existing_old_name = None
        existing_prompt = {}
        if old_category in prompts:
            existing_old_name = next((key for key in source_prompts.keys() if str(key).lower() == old_name.lower()), None)
            if existing_old_name:
                existing_prompt = source_prompts.get(existing_old_name, {})

        existing_target_name = next((key for key in target_prompts.keys() if str(key).lower() == name.lower() and not is_hidden_key(key)), None)
        if existing_target_name:
            same_entry = (
                existing_old_name is not None
                and old_category == category
                and str(existing_target_name).lower() == str(existing_old_name).lower()
            )
            if not same_entry:
                return server.web.json_response({
                    "success": False,
                    "error": f"A prompt named '{existing_target_name}' already exists in '{category}'"
                })

        if existing_old_name and (old_category != category or existing_old_name != name):
            existing_prompt = source_prompts.pop(existing_old_name, existing_prompt)

        # The same prompt under another casing is replaced by this one.
        existing_prompts_lower = {k.lower(): k for k in prompts[category].keys() if not is_hidden_key(k)}
        if name.lower() in existing_prompts_lower:
            casing_name = existing_prompts_lower[name.lower()]
            existing_prompt = prompts[category].get(casing_name, existing_prompt)
            if casing_name != name:
                del prompts[category][casing_name]

        thumbnail = data.get("thumbnail")
        if thumbnail is None:
            thumbnail = existing_prompt.get("thumbnail")

        workflow_data = data.get("workflow_data")
        if isinstance(workflow_data, str) and workflow_data.strip():
            try:
                workflow_data = json.loads(workflow_data)
            except json.JSONDecodeError:
                workflow_data = None
        wf_to_save = to_json_safe_workflow_data(ensure_v2_recipe_data(workflow_data, source="PromptManagerAdvanced")) if isinstance(workflow_data, dict) else None
        v2_draft = data.get("prompt_manager_v2") is True
        if v2_draft and not wf_to_save and isinstance(existing_prompt.get("workflow_data"), dict):
            wf_to_save = to_json_safe_workflow_data(ensure_v2_recipe_data(existing_prompt["workflow_data"], source="PromptManagerAdvanced"))
        if v2_draft and wf_to_save:
            models = wf_to_save["models"]
            model_a = models.setdefault("model_a", {})
            model_a["positive_prompt"] = text
            if "negative_prompt" in data:
                model_a["negative_prompt"] = data["negative_prompt"]
            for slot in MODEL_SLOT_KEYS:
                if f"loras_{slot}" not in data:
                    continue
                slot_loras = _normalize_saved_loras(data.get(f"loras_{slot}", []))
                model = models.get(f"model_{slot}")
                if isinstance(model, dict):
                    model["loras"] = slot_loras
                elif slot_loras:
                    models[f"model_{slot}"] = {"loras": slot_loras}
        wf_models = wf_to_save.get("models", {}) if wf_to_save and isinstance(wf_to_save.get("models"), dict) else {}
        recipe_is_authored = bool(wf_to_save) and has_meaningful_workflow_data(wf_to_save)

        prompt_data = {"prompt": text}
        for slot in MODEL_SLOT_KEYS:
            loras = _normalize_saved_loras(data.get(f"loras_{slot}", []))
            # An authored recipe's LoRAs are authoritative, as in Workflow Saver.
            recipe_loras = normalize_workflow_loras((wf_models.get(f"model_{slot}") or {}).get("loras", []))
            if recipe_is_authored and recipe_loras:
                loras = recipe_loras
            # A side sent with no LoRAs keeps the saved ones: transient UI state must not erase them.
            if not v2_draft and not loras and isinstance(existing_prompt.get(f"loras_{slot}"), list):
                loras = existing_prompt[f"loras_{slot}"]
            prompt_data[f"loras_{slot}"] = loras
        prompt_data["trigger_words"] = _normalize_trigger_words(data.get("trigger_words", []))
        if v2_draft and "negative_prompt" in data:
            prompt_data["negative_prompt"] = data["negative_prompt"]

        if wf_to_save:
            model_a_block = wf_models.get("model_a") if isinstance(wf_models.get("model_a"), dict) else {}
            if isinstance(model_a_block.get("positive_prompt"), str) and model_a_block.get("positive_prompt", "").strip():
                prompt_data["prompt"] = model_a_block["positive_prompt"]
            if isinstance(model_a_block.get("negative_prompt"), str):
                prompt_data["negative_prompt"] = model_a_block["negative_prompt"]
            prompt_data["saved_from"] = str(wf_to_save.get("_source") or "RecipeManager")
            prompt_data["saved_at"] = datetime.now(timezone.utc).replace(tzinfo=None).isoformat() + "Z"
            prompt_data["workflow_data"] = wf_to_save
        elif isinstance(existing_prompt.get("workflow_data"), dict):
            # Prompt or LoRA edits saved without a connected recipe keep the saved recipe.
            prompt_data["workflow_data"] = to_json_safe_workflow_data(ensure_v2_recipe_data(existing_prompt["workflow_data"], source="PromptManagerAdvanced"))

        if thumbnail:
            prompt_data["thumbnail"] = thumbnail

        nsfw = data.get("nsfw")
        if nsfw is not None:
            prompt_data["nsfw"] = bool(nsfw)
        elif existing_prompt.get("nsfw"):
            prompt_data["nsfw"] = existing_prompt["nsfw"]

        for extra_key, extra_val in existing_prompt.items():
            if extra_key not in _SAVED_KEYS and extra_key not in prompt_data:
                prompt_data[extra_key] = extra_val

        prompts[category][name] = prompt_data
        save_prompts(prompts)

        return server.web.json_response({"success": True, "prompts": prompts})
    except Exception as e:
        print(f"[PromptManagerAdvanced] Error in save_prompt API: {e}")
        return server.web.json_response({"success": False, "error": str(e)}, status=500)


@server.PromptServer.instance.routes.post("/prompt-manager-advanced/check-loras")
async def check_loras_advanced(request):
    """API endpoint to check which LoRAs are available in the system"""
    try:
        data = await request.json()
        lora_names = data.get("lora_names", [])

        results = {}
        for lora_name in lora_names:
            _, found = get_lora_relative_path(lora_name)
            results[lora_name] = found

        return server.web.json_response({"success": True, "results": results})
    except Exception as e:
        print(f"[PromptManagerAdvanced] Error in check_loras API: {e}")
        return server.web.json_response({"success": False, "error": str(e)}, status=500)


@server.PromptServer.instance.routes.get("/prompt-manager-advanced/available-loras")
async def get_available_loras_api(request):
    """API endpoint to get list of all available LoRA names"""
    try:
        lora_files = get_available_loras()
        # Return just the names without extensions for easier matching
        lora_names = [strip_lora_extension(os.path.basename(f)) for f in lora_files]
        return server.web.json_response({"success": True, "loras": sorted(set(lora_names))})
    except Exception as e:
        print(f"[PromptManagerAdvanced] Error in available_loras API: {e}")
        return server.web.json_response({"success": False, "error": str(e)}, status=500)
