"""Extract prompt metadata from a connected image or video."""

import os
import re

import torch

from .prompt_extractor import PromptExtractor, VIDEO_EXTS, _resolve_media_path
from ..py.lora_stacks import coerce_lora_stack


def _image_source_path(prompt, unique_id):
    """IMAGE tensors have no file metadata; use the directly connected loader."""
    if not isinstance(prompt, dict):
        raise ValueError("Cannot identify the image source. Connect Load Image or Load Image+ directly.")
    node = prompt.get(str(unique_id), {})
    link = node.get("inputs", {}).get("source")
    if not isinstance(link, (list, tuple)) or len(link) != 2:
        raise ValueError("Connect Load Image or Load Image+ directly to the image source.")
    loader = prompt.get(str(link[0]), {})
    if loader.get("class_type") not in {"LoadImage", "LoadImagePlus"} or link[1] not in (0, 2):
        raise ValueError("Image metadata is only available when Load Image or Load Image+ is connected directly.")
    inputs = loader.get("inputs", {})
    name = inputs.get("image")
    if not isinstance(name, str) or not name.strip() or name in {"(none)", "(blank)"}:
        raise ValueError("The connected image loader has no file selected.")
    source_folder = inputs.get("source_folder", "input")
    match = re.match(r"^(.*?)\s*\[(input|output|temp)\]\s*$", name)
    if match:
        name, source_folder = match.groups()
    path = _resolve_media_path(name, source_folder, allow_temp_fallback=True)
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(f"Image source not found: {name}")
    return path


def _other_slots(workflow_data):
    models = workflow_data.get("models", {}) if isinstance(workflow_data, dict) else {}
    stacks = {}
    for slot in ("c", "d"):
        block = models.get(f"model_{slot}", {}) if isinstance(models, dict) else {}
        loras = block.get("loras", []) if isinstance(block, dict) else []
        active = [item for item in loras if not isinstance(item, dict) or item.get("active", True)] if isinstance(loras, list) else []
        stacks[slot] = coerce_lora_stack(active)
    return stacks


class SimplePromptExtractor:
    CATEGORY = "Prompt Manager/Extract"
    DESCRIPTION = (
        "Extract saved prompts and multi-slot LoRAs from a connected file-backed video "
        "or a directly connected Load Image / Load Image+ node."
    )
    RETURN_TYPES = ("STRING", "STRING", "MULTI_LORA_STACK")
    RETURN_NAMES = ("positive_prompt", "negative_prompt", "lora_stacks")
    FUNCTION = "extract"
    OUTPUT_NODE = False

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "source": ("IMAGE,VIDEO", {
                    "tooltip": "Connect a file-backed VIDEO or an IMAGE directly from Load Image / Load Image+.",
                }),
            },
            "hidden": {"unique_id": "UNIQUE_ID", "prompt": "PROMPT"},
        }

    def extract(self, source, unique_id=None, prompt=None):
        if isinstance(source, torch.Tensor):
            if source.ndim != 4 or source.shape[0] == 0:
                raise ValueError("The connected image must contain at least one frame.")
            path = _image_source_path(prompt, unique_id)
            extension = os.path.splitext(path)[1].lower()
            if extension not in {".png", ".jpg", ".jpeg", ".webp"} | VIDEO_EXTS:
                raise ValueError(f"Unsupported image source format: {extension}")
        elif callable(getattr(source, "get_stream_source", None)):
            path = source.get_stream_source()
            if not isinstance(path, str) or not os.path.isfile(path):
                raise ValueError("Video metadata requires a file-backed VIDEO source.")
            if os.path.splitext(path)[1].lower() not in VIDEO_EXTS:
                raise ValueError(f"Unsupported video format: {os.path.splitext(path)[1]}")
        else:
            raise TypeError("Source must be an IMAGE or a file-backed VIDEO.")

        extractor = PromptExtractor()
        result = extractor.extract(image=path, fresh_source_metadata=True, include_image=False)
        positive, negative, stack_a, stack_b, _ = result["result"]
        stacks = {"a": stack_a, "b": stack_b, **_other_slots(extractor._workflow_data)}
        return (positive, negative, stacks)
