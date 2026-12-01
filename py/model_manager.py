"""
Utility functions for managing llama.cpp models
"""
import json
import os
import re
import folder_paths
import server
from huggingface_hub import HfApi
from tqdm.auto import tqdm
import requests
# Add preference cache and API endpoints for preferences
_preferences_cache = {
    "preferred_model": "",
    "hide_downloadable_models": False,
    "custom_llama_path": "",
    "custom_llama_model_path": "",
    "close_llama_on_exit": True,
    "custom_llama_port": 8080,
    "llama_gpu_device": "",              # GPU device index for llama.cpp (e.g. "0", "1")
    "preferred_native_model": "",        # Native engine's model for "(use default)"
}

# Predefined models - use real filenames as keys
# Qwen3.5 models are unified vision+text — every model supports vision via its mmproj.
# "mmproj" is the LOCAL filename we store on disk.
# "mmproj_repo_filename" is the filename in the HuggingFace repo (may differ).
QWEN_MODELS = {
    "Qwen3.5-9B-UD-Q4_K_XL.gguf": {
        "repo": "unsloth/Qwen3.5-9B-GGUF",
        "mmproj": "mmproj-Qwen3.5-9B-F16.gguf",
        "mmproj_repo_filename": "mmproj-F16.gguf"
    },
    "Qwen3.5-9B-Q8_0.gguf": {
        "repo": "unsloth/Qwen3.5-9B-GGUF",
        "mmproj": "mmproj-Qwen3.5-9B-F16.gguf",
        "mmproj_repo_filename": "mmproj-F16.gguf"
    },
    "Qwen3.5-9B-UD-Q8_K_XL.gguf": {
        "repo": "unsloth/Qwen3.5-9B-GGUF",
        "mmproj": "mmproj-Qwen3.5-9B-F16.gguf",
        "mmproj_repo_filename": "mmproj-F16.gguf"
    },
}

@server.PromptServer.instance.routes.get("/prompt-manager/load-preferences")
async def load_preferences(request):
    """API endpoint to get cached preferences (set from ComfyUI settings)"""
    return server.web.json_response(_preferences_cache)


@server.PromptServer.instance.routes.post("/prompt-manager/save-preference")
async def save_preference(request):
    """API endpoint to update preference cache when settings change"""
    try:
        data = await request.json()
        key = data.get("key")
        value = data.get("value", "")

        if key not in ["preferred_model",
                       "hide_downloadable_models",
                       "custom_llama_path",
                       "custom_llama_model_path",
                       "close_llama_on_exit",
                       "custom_llama_port",
                       "llama_gpu_device",
                       "preferred_native_model"]:
            return server.web.json_response({"success": False, "error": "Invalid preference key"})

        # Update in-memory cache
        _preferences_cache[key] = value

        return server.web.json_response({"success": True, "preferences": _preferences_cache})
    except Exception as e:
        print(f"[Model Manager] Error saving preference: {e}")
        return server.web.json_response({"success": False, "error": str(e)}, status=500)


def _saved_setting(key):
    """A ComfyUI setting as stored for the default user. The in-memory copy is
    only filled when the page pushes it, so a restart would otherwise forget it."""
    path = os.path.join(folder_paths.get_user_directory(), "default", "comfy.settings.json")
    try:
        with open(path, encoding="utf-8") as handle:
            value = json.load(handle).get(key, "")
    except (OSError, json.JSONDecodeError, TypeError):
        return ""
    if isinstance(value, dict):
        value = value.get("value") or value.get("text") or ""
    value = str(value or "").strip()
    if value in ("", "(None)", "Default (auto-select)"):
        return ""
    return value


def preferred_native_model():
    """The text encoder '(use default)' stands for."""
    cached = str(_preferences_cache.get("preferred_native_model", "") or "").strip()
    if cached and cached not in ("(None)", "Default (auto-select)"):
        return cached
    return _saved_setting("PromptManager.PreferredNativeModel")


def get_native_models():
    """Every .safetensors text encoder ComfyUI lists, in folder order."""
    names = [name for name in folder_paths.get_filename_list("text_encoders")
             if name.replace("\\", "/").lower().endswith(".safetensors")]
    return sorted(names, key=lambda name: name.replace("\\", "/").lower())


def resolve_native_model(name):
    """The listed text encoder `name` refers to, whatever slash style it uses."""
    wanted = str(name or "").replace("\\", "/").strip().lower()
    if not wanted:
        return ""
    models = get_native_models()
    for candidate in models:
        if candidate.replace("\\", "/").lower() == wanted:
            return candidate
    file_name = wanted.split("/")[-1]
    matches = [candidate for candidate in models if candidate.replace("\\", "/").lower().split("/")[-1] == file_name]
    return matches[0] if len(matches) == 1 else ""


@server.PromptServer.instance.routes.get("/prompt-manager/native-models")
async def list_native_models(request):
    return server.web.json_response({"models": get_native_models()})


@server.PromptServer.instance.routes.get("/prompt-manager/available-models")
async def list_available_models(request):
    """API endpoint to discover preferred-model dropdown options for the active backend."""
    try:
        preferred_model = str(_preferences_cache.get("preferred_model", "") or "").strip()
        hide_downloadable_models = _preferences_cache.get("hide_downloadable_models", False) is True

        models = get_all_models()
        if hide_downloadable_models:
            status = "Only locally available models are shown."
            tooltip = "Select a locally available model. Leave blank to auto-select."
        else:
            status = "Local models are listed first, then built-in HuggingFace download entries."
            tooltip = "Select a model to use. Leave blank to auto-select."

        return server.web.json_response({
            "models": list(models or []),
            "backend": "llama.cpp",
            "preferred_model": preferred_model,
            "hide_downloadable_models": hide_downloadable_models,
            "status": status,
            "tooltip": tooltip,
        })
    except Exception as e:
        return server.web.json_response({
            "models": [],
            "backend": "llama.cpp",
            "preferred_model": str(_preferences_cache.get("preferred_model", "") or ""),
            "hide_downloadable_models": _preferences_cache.get("hide_downloadable_models", False) is True,
            "status": f"Error: {e}",
            "tooltip": "Select a model to use. Leave blank to auto-select.",
        }, status=500)


def get_models_directory():
    """Get the path to the primary models directory (ComfyUI/models/gguf) for downloads"""
    # Register both gguf and LLM folders
    if "gguf" not in folder_paths.folder_names_and_paths:
        gguf_dir = os.path.join(folder_paths.models_dir, "gguf")
        folder_paths.add_model_folder_path("gguf", gguf_dir)

    if "LLM" not in folder_paths.folder_names_and_paths:
        llm_dir = os.path.join(folder_paths.models_dir, "LLM")
        folder_paths.add_model_folder_path("LLM", llm_dir)

    custom_llama_model_path = _preferences_cache.get("custom_llama_model_path", "")

    if custom_llama_model_path and os.path.isdir(custom_llama_model_path):
        # Add custom path if not already present
        if "CustomLLM" not in folder_paths.folder_names_and_paths:
            folder_paths.add_model_folder_path("CustomLLM", custom_llama_model_path)
        models_dir = custom_llama_model_path
    else:
        models_dir = folder_paths.get_folder_paths("gguf")[0]
        os.makedirs(models_dir, exist_ok=True)  # Create directory if it doesn't exist

    return models_dir

def get_all_model_directories():
    """Get all directories where models can be found"""
    get_models_directory()  # Ensure folders are registered

    directories = []
    for folder_type in ["gguf", "LLM", "CustomLLM"]:
        if folder_type in folder_paths.folder_names_and_paths:
            dirs = folder_paths.get_folder_paths(folder_type)
            directories.extend(dirs)

    return directories

def get_local_models():
    """Get list of local .gguf model files from all model directories"""
    all_dirs = get_all_model_directories()

    all_models = set()  # Use set to avoid duplicates
    for models_dir in all_dirs:
        if os.path.exists(models_dir):
            for dirpath, _subdirs, filenames in os.walk(models_dir, followlinks=True):
                for filename in filenames:
                    if not filename.lower().endswith(".gguf") or 'mmproj' in filename.lower():
                        continue
                    full_path = os.path.join(dirpath, filename)
                    rel_path = os.path.relpath(full_path, models_dir)
                    all_models.add(rel_path)

    # Return sorted list of unique filenames
    return sorted(list(all_models))

def get_huggingface_models():
    """Get list of predefined Qwen models available for download"""
    if _preferences_cache.get("hide_downloadable_models", False):
        return []
    return list(QWEN_MODELS.keys())

def get_all_models():
    """Get combined list of local and HuggingFace models, excluding already downloaded ones and mmproj files"""
    local_models = get_local_models()  # Already filtered

    # List all known filenames, local ones first
    all_models = []
    # Add local models first (already filtered by get_local_models)
    if local_models:
        all_models.extend(local_models)

    if _preferences_cache.get("hide_downloadable_models", False):
        return all_models

    # Add remote models (not present locally), excluding mmproj files
    for filename in QWEN_MODELS.keys():
        if filename not in all_models and 'mmproj' not in filename.lower():
            all_models.append(filename)
    return all_models

def is_model_local(model_name):
    """Check if a model exists locally in any of the model directories"""
    if model_name == "--- Download from HuggingFace ---":
        return False

    all_dirs = get_all_model_directories()
    for models_dir in all_dirs:
        model_path = os.path.join(models_dir, model_name)
        if os.path.exists(model_path):
            return True

    return False

def get_model_path(model_name):
    """Get the full path to a model file, searching all model directories"""
    all_dirs = get_all_model_directories()

    # Check each directory for the model
    for models_dir in all_dirs:
        model_path = os.path.join(models_dir, model_name)
        if os.path.exists(model_path):
            return model_path

    # If not found, return path in primary directory (gguf)
    models_dir = get_models_directory()
    return os.path.join(models_dir, model_name)

# Quantization-related filename parts — stripped when matching models to mmproj files
_QUANT_PARTS = frozenset({
    "Q2", "Q3", "Q4", "Q5", "Q6", "Q8",
    "K", "M", "S", "L", "XS", "XL", "XXS", "XXL",
    "IQ1", "IQ2", "IQ3", "IQ4", "NL",
    "BF16", "F16", "F32",
    "0", "1", "UD",
})


def _get_model_keywords(name):
    """Extract normalised keyword set from a model filename for fuzzy matching.

    Splits on hyphens, underscores, dots, and spaces, lowercases everything,
    and strips quantisation tags + the literal 'mmproj' token.

    Example: 'qwen3.5-9b-nsfw-captioning-v3.Q8_0.gguf'
             → {'qwen3.5', '9b', 'nsfw', 'captioning', 'v3'}
             'qwen3.5-9b-nsfw-captioning-v3.mmproj-Q8_0.gguf'
             → {'qwen3.5', '9b', 'nsfw', 'captioning', 'v3'}
    """
    base = os.path.splitext(os.path.basename(name))[0]
    # First split on hyphens, underscores, spaces (not dots)
    raw_parts = [p for p in re.split(r"[-_ ]", base) if p]
    # Then split tokens on dots, UNLESS the token is a version string like 'qwen3.5'
    parts = []
    for token in raw_parts:
        if re.match(r'^[a-zA-Z]+\d+\.\d+$', token):
            # Version string (e.g. 'qwen3.5') — keep intact
            parts.append(token)
        elif '.' in token:
            # Split other dotted tokens (e.g. 'v3.Q8' → 'v3', 'Q8')
            parts.extend(p for p in token.split('.') if p)
        else:
            parts.append(token)
    lc_quant = {q.lower() for q in _QUANT_PARTS}
    return {p.lower() for p in parts if p.lower() not in lc_quant and p.lower() != "mmproj" and p.lower() != "gguf"}


def get_mmproj_for_model(model_name):
    """Get the mmproj filename for a given model from the predefined registry."""
    if model_name in QWEN_MODELS and "mmproj" in QWEN_MODELS[model_name]:
        return QWEN_MODELS[model_name]["mmproj"]
    return None


def get_mmproj_path(model_name):
    """Get the path to the mmproj file for a model, if it exists.

    1. Check the explicit QWEN_MODELS mapping first.
    2. If the model's own folder contains exactly one mmproj file, use it.
    3. Fall back to heuristic matching by model identity (strips quant parts).
    """
    # --- 1. Explicit mapping ---
    mmproj_name = get_mmproj_for_model(model_name)
    if mmproj_name:
        all_dirs = get_all_model_directories()
        for d in all_dirs:
            p = os.path.join(d, mmproj_name)
            if os.path.exists(p):
                return p
        # Mapped but file not found on disk
        return None

    # --- 2. Same-folder single-candidate fallback ---
    # If the model lives in its own subfolder alongside exactly one mmproj
    # file, assume that's the one to use — no naming convention required.
    model_dir = os.path.dirname(get_model_path(model_name))
    if os.path.isdir(model_dir):
        sibling_mmprojs = [
            f for f in os.listdir(model_dir)
            if f.lower().endswith('.gguf') and 'mmproj' in f.lower()
        ]
        if len(sibling_mmprojs) == 1:
            return os.path.join(model_dir, sibling_mmprojs[0])

    # --- 3. Heuristic: keyword-based matching ---
    # Split the model name into normalised keywords (no quant tags, no 'mmproj')
    # and find the mmproj file that shares the most keywords (minimum 4).
    model_keywords = _get_model_keywords(model_name)
    if len(model_keywords) < 2:
        return None

    MIN_KEYWORD_MATCH = min(4, len(model_keywords))  # at least 4, or all if fewer

    all_dirs = get_all_model_directories()
    best_match = None
    best_match_count = 0
    for models_dir in all_dirs:
        if not os.path.exists(models_dir):
            continue
        for dirpath, _subdirs, filenames in os.walk(models_dir, followlinks=True):
            for f in filenames:
                if 'mmproj' not in f.lower() or not f.lower().endswith('.gguf'):
                    continue
                mmproj_keywords = _get_model_keywords(f)
                common = model_keywords & mmproj_keywords
                if len(common) >= MIN_KEYWORD_MATCH and len(common) > best_match_count:
                    best_match = os.path.join(dirpath, f)
                    best_match_count = len(common)

    return best_match


def has_vision_support(model_name):
    """Check whether a model has vision capabilities.

    Returns True if an mmproj file is available (on disk or in the registry).
    """
    # Check explicit registry first (even if not yet downloaded)
    if get_mmproj_for_model(model_name):
        return True
    # Check if a matching mmproj file already exists on disk
    return get_mmproj_path(model_name) is not None

def download_model(model_name):
    """Download a model from HuggingFace with automatic progress display.
    Also downloads the matching mmproj file if one is defined.

    The mmproj file in the repo may have a generic name (e.g. 'mmproj-F16.gguf').
    We rename it on download to a model-specific name to avoid conflicts when
    multiple model sizes are installed side-by-side.

    Args:
        model_name: Filename of the model (e.g., 'Qwen3.5-9B-Q8_0.gguf')

    Returns:
        Path to downloaded model or None on error
    """
    if model_name not in QWEN_MODELS:
        print(f"[Model Manager] Error: Unknown model: {model_name}")
        return None

    model_info = QWEN_MODELS[model_name]
    repo_id = model_info["repo"]
    models_dir = get_models_directory()

    # Build list of files to download
    # Each entry: repo_filename (name in the HF repo), local_filename (name on disk), desc
    files_to_download = [
        {"repo_filename": model_name, "local_filename": model_name, "desc": "Downloading model"}
    ]

    # Add mmproj file if this model has one
    mmproj_local = get_mmproj_for_model(model_name)
    if mmproj_local:
        mmproj_repo = model_info.get("mmproj_repo_filename", mmproj_local)
        files_to_download.append({
            "repo_filename": mmproj_repo,
            "local_filename": mmproj_local,
            "desc": "Downloading mmproj"
        })

    # Download each file if it doesn't exist
    for file_info in files_to_download:
        repo_filename = file_info["repo_filename"]
        local_filename = file_info["local_filename"]
        local_path = os.path.join(models_dir, local_filename)

        if os.path.exists(local_path):
            print(f"[Model Manager] File already exists: {local_filename}")
            continue

        # Download the file
        try:
            print(f"[Model Manager] Downloading {repo_filename} from {repo_id}...")
            api = HfApi()
            repo_info_obj = api.repo_info(repo_id=repo_id, files_metadata=True)
            file_metadata = next((f for f in repo_info_obj.siblings if f.rfilename == repo_filename), None)
            if not file_metadata or file_metadata.size is None:
                print(f"[Model Manager] Could not find file size for {repo_filename} in {repo_id}")
                return None
            total_size = file_metadata.size
            download_url = f"https://huggingface.co/{repo_id}/resolve/main/{repo_filename}"
            if local_filename != repo_filename:
                print(f"[Model Manager] Will save as: {local_filename}")
            pbar = tqdm(total=total_size, unit="B", unit_scale=True, desc=file_info["desc"])
            with requests.get(download_url, stream=True) as r, open(local_path, "wb") as f:
                r.raise_for_status()
                for chunk in r.iter_content(chunk_size=65536):
                    if chunk:
                        f.write(chunk)
                        pbar.update(len(chunk))
            pbar.close()
            print(f"[Model Manager] Successfully downloaded {local_filename}")
        except Exception as e:
            print(f"[Model Manager] Error downloading {repo_filename}: {e}")
            return None

    return os.path.join(models_dir, model_name)
