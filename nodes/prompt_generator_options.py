import time

from ..py.model_manager import _preferences_cache, get_all_models
from .prompt_generator import get_default_context_size


_last_model_update = time.time()
_NO_MODEL = "No models found - check HuggingFace"


class PromptGenOptions:
    """Legacy settings node used by Prompt Generator (legacy)."""

    @classmethod
    def INPUT_TYPES(cls):
        models = list(get_all_models() or [])
        if not models:
            models = [_NO_MODEL]
        preferred_model = str(_preferences_cache.get("preferred_model", "") or "").strip()
        default_model = preferred_model if preferred_model in models else models[0]

        return {
            "optional": {
                "model": (models, {
                    "default": default_model,
                    "tooltip": "Model used by Prompt Generator (legacy).",
                }),
                **{
                    f"image{i}": ("IMAGE", {
                        "tooltip": "Additional image input for Prompt Generator (legacy).",
                    })
                    for i in range(2, 6)
                },
                "system_prompt_mode": (["replace", "append"], {
                    "default": "append",
                    "tooltip": "Replace the selected system prompt, or append these instructions to it.",
                }),
                "system_prompt": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "placeholder": "Custom LLM instructions…",
                    "tooltip": "Optional instructions for Prompt Generator (legacy).",
                }),
                "use_model_default_sampling": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Use the model's default sampling parameters.",
                }),
                "temperature": ("FLOAT", {
                    "default": 0.7,
                    "min": 0.0,
                    "max": 2.0,
                    "step": 0.01,
                }),
                "top_k": ("INT", {
                    "default": 20,
                    "min": 0,
                    "max": 100,
                    "step": 1,
                }),
                "top_p": ("FLOAT", {
                    "default": 0.9,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.01,
                }),
                "min_p": ("FLOAT", {
                    "default": 0.05,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.01,
                }),
                "repeat_penalty": ("FLOAT", {
                    "default": 1.0,
                    "min": 1.0,
                    "max": 2.0,
                    "step": 0.01,
                }),
                "context_size": ("INT", {
                    "default": get_default_context_size(),
                    "min": 512,
                    "max": 32768,
                    "step": 512,
                }),
                "show_everything_in_console": ("BOOLEAN", {
                    "default": False,
                }),
                "max_length": ("INT", {
                    "default": 512,
                    "min": 1,
                    "max": 32768,
                    "step": 1,
                }),
                "gpu_device": ("STRING", {
                    "default": "",
                    "tooltip": "Llama GPU index; leave empty to use the configured default.",
                }),
            },
        }

    CATEGORY = "Prompt Manager"
    DESCRIPTION = "Legacy model, sampling, image, and instruction settings for Prompt Generator (legacy)."
    DEPRECATED = True
    RETURN_TYPES = ("OPTIONS",)
    RETURN_NAMES = ("options",)
    FUNCTION = "create_options"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return _last_model_update

    def create_options(
        self,
        model=None,
        image2=None,
        image3=None,
        image4=None,
        image5=None,
        system_prompt=None,
        system_prompt_mode="append",
        use_model_default_sampling=None,
        temperature=None,
        top_k=None,
        top_p=None,
        min_p=None,
        repeat_penalty=None,
        context_size=None,
        show_everything_in_console=None,
        max_length=None,
        gpu_device=None,
    ):
        options = {}
        if model and model != _NO_MODEL:
            options["model"] = model
        if _preferences_cache.get("llm_backend") == "ollama":
            options["llm_backend"] = "ollama"

        for index, image in enumerate((image2, image3, image4, image5), start=2):
            if image is not None:
                options[f"image{index}"] = image

        if isinstance(system_prompt, str) and system_prompt.strip():
            options["system_prompt"] = system_prompt
            options["system_prompt_mode"] = system_prompt_mode

        settings = {
            "use_model_default_sampling": use_model_default_sampling,
            "temperature": temperature,
            "top_k": top_k,
            "top_p": top_p,
            "min_p": min_p,
            "repeat_penalty": repeat_penalty,
            "context_size": context_size,
            "show_everything_in_console": show_everything_in_console,
            "max_length": max_length,
        }
        options.update({name: value for name, value in settings.items() if value is not None})

        gpu_device = str(gpu_device or "").strip() or _preferences_cache.get("llama_gpu_device")
        if gpu_device:
            options["gpu_device"] = str(gpu_device)
        return (options,)
