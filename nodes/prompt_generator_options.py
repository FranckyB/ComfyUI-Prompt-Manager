class PromptGenOptions:
    """Compatibility notice for workflows containing the former options node."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    CATEGORY = "Prompt Manager/Generator"
    DESCRIPTION = "No longer needed. Use the options and image inputs on Prompt Generator instead."
    DEPRECATED = True
    RETURN_TYPES = ()
    FUNCTION = "notice"

    def notice(self):
        return ()
