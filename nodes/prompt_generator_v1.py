from .prompt_generator import PromptGenerator
from ..py.model_manager import _preferences_cache


class PromptGeneratorV1:
    """Compatibility node for the Prompt Generator node from main."""

    DEPRECATED = True
    CATEGORY = "Prompt Manager"
    DESCRIPTION = "Legacy Prompt Generator. Use Prompt Generator V2 for new workflows."
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("output", "thoughts")
    FUNCTION = "convert_prompt"

    @classmethod
    def INPUT_TYPES(cls):
        current = PromptGenerator.INPUT_TYPES()
        optional = current["optional"]
        return {
            "required": current["required"],
            "optional": {
                "system_prompt": optional["system_prompt"],
                "prompt": optional["prompt"],
                "image": ("IMAGE", {
                    "tooltip": "Image input for the legacy Prompt Generator."
                }),
                "format_as_json": optional["format_as_json"],
                "enable_thinking": optional["enable_thinking"],
                "stop_server_after": optional["stop_server_after"],
                "clear_vram_on_run": optional["clear_vram_on_run"],
                "options": ("OPTIONS", {
                    "tooltip": "Legacy input retained for workflow compatibility."
                }),
                "clip": ("CLIP", {
                    "tooltip": "Optional connected text encoder."
                }),
                "prompt_input": ("STRING", {
                    "forceInput": True,
                    "tooltip": "Legacy connected prompt input."
                }),
                "model": optional["model"],
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    @classmethod
    def IS_CHANGED(cls, seed, **kwargs):
        return seed

    @classmethod
    def VALIDATE_INPUTS(cls, model="(use default)", **kwargs):
        return True if isinstance(model, str) else "Model must be a string."

    def convert_prompt(
        self,
        seed,
        system_prompt="Image / Enhance Prompt",
        prompt="",
        image=None,
        format_as_json=False,
        enable_thinking=True,
        stop_server_after=True,
        clear_vram_on_run=True,
        options=None,
        clip=None,
        prompt_input=None,
        model="(use default)",
        unique_id=None,
        **kwargs,
    ):
        has_prompt_input = isinstance(prompt_input, str) and bool(prompt_input.strip())
        if has_prompt_input:
            prompt = prompt_input
        if unique_id is not None:
            import server
            server.PromptServer.instance.send_sync("prompt-generator-update-text", {
                "node_id": unique_id,
                "prompt": prompt,
                "has_prompt_input": has_prompt_input,
            })

        legacy_options = options if isinstance(options, dict) else {}
        if legacy_options.get("llm_backend", _preferences_cache.get("llm_backend")) == "ollama":
            raise RuntimeError(
                "The legacy Prompt Generator's Ollama backend is no longer available. "
                "Use the Llama engine in Prompt Generator V2."
            )
        selected_model = legacy_options.get("model")
        if (
            model == "(use default)"
            and isinstance(selected_model, str)
            and not selected_model.startswith("No models found")
        ):
            model = selected_model

        option_names = (
            "use_model_default_sampling",
            "temperature",
            "top_k",
            "top_p",
            "min_p",
            "repeat_penalty",
            "context_size",
            "max_length",
            "gpu_device",
            "show_everything_in_console",
        )
        forwarded_options = {
            name: legacy_options[name]
            for name in option_names
            if legacy_options.get(name) is not None
        }
        legacy_images = {
            f"image_{index}": legacy_options[f"image{index}"]
            for index in range(2, 6)
            if legacy_options.get(f"image{index}") is not None
        }

        return PromptGenerator().convert_prompt(
            seed=seed,
            system_prompt=system_prompt,
            prompt=prompt,
            images=image,
            format_as_json=format_as_json,
            enable_thinking=enable_thinking,
            stop_server_after=stop_server_after,
            clear_vram_on_run=clear_vram_on_run,
            model=model,
            engine="llama",
            clip=clip,
            legacy_options=legacy_options,
            **forwarded_options,
            **legacy_images,
        )
