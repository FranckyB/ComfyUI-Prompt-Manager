from comfy_api.latest import io

from .prompt_generator import PromptGenerator

IMAGE_NAMES = [f"image_{i}" for i in range(1, 11)]


def _widget_input(name, spec, optional):
    """Build a V3 widget input from PromptGenerator's classic input spec."""
    kind = spec[0]
    opts = spec[1] if len(spec) > 1 else {}
    common = {"optional": optional, "tooltip": opts.get("tooltip"), "default": opts.get("default")}
    if isinstance(kind, list):
        return io.Combo.Input(name, options=kind, **common)
    if kind == "STRING":
        return io.String.Input(name, multiline=opts.get("multiline", False), placeholder=opts.get("placeholder"), **common)
    if kind == "BOOLEAN":
        return io.Boolean.Input(name, **common)
    if kind == "INT":
        return io.Int.Input(name, min=opts.get("min"), max=opts.get("max"), step=opts.get("step"),
                            control_after_generate=opts.get("control_after_generate"), **common)
    if kind == "FLOAT":
        return io.Float.Input(name, min=opts.get("min"), max=opts.get("max"), step=opts.get("step"), **common)
    raise TypeError(f"Unsupported Prompt Generator input type for '{name}': {kind!r}")


class PromptGeneratorV2(io.ComfyNode):
    """Prompt Generator with growing image inputs and STRING prompt inputs below them.

    Growing inputs use ComfyUI's Autogrow, which the frontend inserts inside the
    image group and relinks safely; classic nodes cannot receive Autogrow inputs.
    """

    @classmethod
    def define_schema(cls):
        settings = PromptGenerator.INPUT_TYPES()
        widgets = [
            _widget_input(name, spec, optional=(group == "optional"))
            for group in ("required", "optional")
            for name, spec in settings.get(group, {}).items()
        ]
        return io.Schema(
            node_id="PromptGeneratorV2",
            display_name="Prompt Generator",
            category=PromptGenerator.CATEGORY,
            description=PromptGenerator.DESCRIPTION,
            inputs=[
                io.Autogrow.Input(
                    "images",
                    optional=True,
                    template=io.Autogrow.TemplateNames(
                        input=io.Image.Input("image", optional=True, tooltip="An image or image batch. Connect one to reveal the next input."),
                        names=IMAGE_NAMES,
                        min=0,
                    ),
                ),
                io.String.Input("input_system", display_name="system_prompt", optional=True, force_input=True,
                                tooltip="Override system prompt (toggle System in Options)."),
                io.String.Input("input_user", display_name="user_prompt", optional=True, force_input=True,
                                tooltip="Override user prompt (toggle User in Options)."),
                *widgets,
            ],
            outputs=[
                io.String.Output("output", display_name="output"),
                io.String.Output("thoughts", display_name="thoughts"),
            ],
        )

    @classmethod
    def fingerprint_inputs(cls, seed, **kwargs):
        return seed

    @classmethod
    def validate_inputs(cls, model="(use default)", text_encoder=""):
        return PromptGenerator.VALIDATE_INPUTS(model=model, text_encoder=text_encoder)

    @classmethod
    def execute(cls, seed, images=None, input_system=None, input_user=None, **kwargs):
        pictures = {name: image for name, image in (images or {}).items() if image is not None}
        answer, thoughts = PromptGenerator().convert_prompt(
            seed=seed,
            input_system=input_system,
            input_user=input_user,
            **pictures,
            **kwargs,
        )
        return io.NodeOutput(answer, thoughts)
