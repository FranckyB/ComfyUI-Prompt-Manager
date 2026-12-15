# Node guide

Prompt Manager shares its appearance with [FBnodes](https://github.com/FranckyB/ComfyUI-FBnodes) and H3 RefMod Picker on the classic canvas and in Nodes 2.0.

For detailed node documentation, see [feature-reference.md](feature-reference.md). Release notes are in [changelog.md](changelog.md).

## Prompt Manager

**Prompt Manager v2** shows the prompt and the LoRA slots and trigger words it uses. Turning one off, or changing its strength, is remembered with the workflow.

Legacy nodes remain available:

- **Prompt Manager (legacy)**
- **Prompt Manager (Basic, legacy)**

Existing workflows can continue to use them; for a new workflow, use Prompt Manager.

## The browser and the other nodes

- The **Prompt Browser** is available through the sidebar **Prompts** button and from nodes. Browse categories in a grid or list and edit entries in the browser
- **Prompt Generator** creates prompts (the previous version remains as **Prompt Generator (legacy)**), **Prompt Extractor** reads metadata, and **Prompt Layout Builder** arranges scene elements
- **Prompt Composer** builds prompts from a grid of reusable fragments
- **Recipe Model Picker**, **Bbox Converter**, **Recipe Relay**, and **Recipe Renderer** provide additional workflow tools

## Multi LoRA Relay

One node that can join LoRA stacks and split them back apart, the way Recipe Relay does for a recipe. A stack you wire into a slot is added to that slot.

Multi LoRA Combine and Multi LoRA Splitter remain available for existing workflows.
