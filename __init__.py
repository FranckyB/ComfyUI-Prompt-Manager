"""
ComfyUI Prompt Manager - A comprehensive prompt and workflow management system for ComfyUI.
Features: prompt & workflow management, LoRA stacks, workflow extraction, workflow generation.
"""
__version__ = "3.1.0"
__author__ = "François Beaudry"
__license__ = "MIT"

from .py.storage_paths import migrate_legacy_data

# Migration must finish before importing nodes that may load or seed user data.
_migrated_legacy_data = migrate_legacy_data()

from .py.backup_manager import check_backup
from .py.prompt_store import prompts_path
from .py.prompt_composer_store import PromptComposerStore
from .nodes.prompt_manager_adv import PromptManagerAdvanced
from .nodes.prompt_manager_basic import PromptManager
from .nodes.prompt_manager_v2 import PromptManagerV2
from .nodes import prompt_library_routes  # the routes on the shared prompt library
from .nodes.prompt_composer import PromptComposer
from .nodes.library_manager import LibraryManager
from .nodes.prompt_generator import PromptGeneratorDataStore
from .nodes.prompt_generator_v2 import PromptGeneratorV2
from .nodes.prompt_generator_v1 import PromptGeneratorV1
from .nodes.prompt_generator_options import PromptGenOptions
from .nodes.prompt_generator_kill_switch import PromptGeneratorKillSwitch
from .nodes.prompt_extractor import PromptExtractor
from .nodes.simple_prompt_extractor import SimplePromptExtractor
from .nodes.prompt_layout_builder import PromptLayoutBuilder, BboxConverter
from .nodes.prompt_extractor import WorkflowExtractor as RecipeExtractor
from .nodes.recipe_builder import RecipeBuilder
from .nodes.recipe_renderer import WorkflowRenderer as RecipeRenderer
from .nodes.recipe_relay import WorkflowRelay as RecipeRelay
from .nodes.recipe_model_loader import WorkflowModelLoader as RecipeModelLoader
from .nodes.recipe_model_picker import RecipeModelPicker
from .nodes.multi_prompt import RecipeBuilderMultiPrompts
from .nodes.multi_lora_stacker import MultiLoraStackerLM, MultiLoraCombine, MultiLoraSplitter, MultiLoraRelay

NODE_CLASS_MAPPINGS = {
    "PromptManagerV2":           PromptManagerV2,
    "PromptManagerAdvanced":     PromptManagerAdvanced,
    "PromptManager":             PromptManager,
    "PromptComposer":            PromptComposer,
    "LibraryManager":            LibraryManager,
    "PromptGenerator":           PromptGeneratorV1,
    "PromptGeneratorV2":         PromptGeneratorV2,
    "PromptGenOptions":          PromptGenOptions,
    "PromptGeneratorKillSwitch": PromptGeneratorKillSwitch,
    "PromptExtractor":           PromptExtractor,
    "SimplePromptExtractor":     SimplePromptExtractor,
    "PromptLayoutBuilder":       PromptLayoutBuilder,
    "BboxConverter":             BboxConverter,
    "RecipeExtractor":           RecipeExtractor,
    "RecipeBuilder":             RecipeBuilder,
    "RecipeRenderer":            RecipeRenderer,
    "RecipeRelay":               RecipeRelay,
    "RecipeModelLoader":         RecipeModelLoader,
    "RecipeModelPicker":         RecipeModelPicker,
    "RecipeBuilderMultiPrompts": RecipeBuilderMultiPrompts,
    "MultiLoraStackerLM":        MultiLoraStackerLM,
    "MultiLoraCombine":          MultiLoraCombine,
    "MultiLoraSplitter":         MultiLoraSplitter,
    "MultiLoraRelay":            MultiLoraRelay,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "PromptManagerV2":            "Prompt Manager",
    "PromptManagerAdvanced":      "Prompt Manager (legacy)",
    "PromptManager":              "Prompt Manager (Basic, legacy)",
    "PromptComposer":             "Prompt Composer",
    "LibraryManager":             "Library Manager",
    "PromptGenerator":            "Prompt Generator (legacy)",
    "PromptGeneratorV2":          "Prompt Generator",
    "PromptGenOptions":           "Prompt Generator Options (legacy)",
    "PromptGeneratorKillSwitch":  "Prompt Generator Kill Switch",
    "PromptExtractor":            "Prompt Extractor",
    "SimplePromptExtractor":      "Simple Prompt Extractor",
    "PromptLayoutBuilder":        "Prompt Layout Builder",
    "BboxConverter":              "Bbox Converter",
    "RecipeExtractor":            "Recipe Extractor",
    "RecipeBuilder":              "Recipe Builder",
    "RecipeRenderer":             "Recipe Renderer",
    "RecipeRelay":                "Recipe Relay",
    "RecipeModelLoader":          "Recipe Model Loader",
    "RecipeModelPicker":          "Recipe Model Picker",
    "RecipeBuilderMultiPrompts":  "Multi Prompts",
    "MultiLoraStackerLM":         "Multi LoRA Stacker",
    "MultiLoraCombine":           "Multi LoRA Combine (legacy)",
    "MultiLoraSplitter":          "Multi LoRA Splitter (legacy)",
    "MultiLoraRelay":             "Multi LoRA Relay",
}

WEB_DIRECTORY = "./js"
__all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS', 'WEB_DIRECTORY']

# Ensure rotating backups exist for all prompt data files on ComfyUI startup.
try:
    if not _migrated_legacy_data:
        check_backup(prompts_path())
        check_backup(PromptComposerStore.get_data_path())
        check_backup(PromptGeneratorDataStore.get_data_path())
except Exception as e:
    print(f"[PromptManager] Backup initialization skipped: {e}")

print("[PromptManager] Nodes registered: Prompt Manager, Prompt Composer, Prompt Generator V2, Prompt Generator (legacy), Prompt Generator Kill Switch, Prompt Extractor, Recipe Extractor, Recipe Builder, Recipe Renderer, Recipe Relay, Library Manager")
