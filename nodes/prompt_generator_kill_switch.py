from .prompt_generator import PromptGenerator


class PromptGeneratorKillSwitch:
    """Pass-through node that also stops the local llm server."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "value": ("*", {"forceInput": True, "tooltip": "Any input value to pass through unchanged."}),
            }
        }

    RETURN_TYPES = ("*",)
    RETURN_NAMES = ("value",)
    FUNCTION = "pass_and_kill"
    CATEGORY = "Prompt Manager/Generator"
    DESCRIPTION = "Pass-through any value and stop Prompt Generator's llama.cpp server."

    @classmethod
    def VALIDATE_INPUTS(cls, **kwargs):
        return True

    def pass_and_kill(self, value):
        PromptGenerator.stop_server()
        return (value,)
