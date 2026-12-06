# What changed in 3.1.0

Prompt Manager now shares its look with [FBnodes](https://github.com/FranckyB/ComfyUI-FBnodes) and H3 RefMod Picker. Same colours, same switches, same buttons, same file browser, on the classic canvas and in Nodes 2.0.

Your old workflows still open. If something in the new layout feels wrong, it will get fixed.

Shorter notes are in [changelog.md](changelog.md). How each node works is in [feature-reference.md](feature-reference.md).

## Prompt Manager

There is a new **Prompt Manager**. You see the prompt first, then only the LoRA slots and trigger words that prompt actually uses. Turning one off, or changing its strength, is remembered with the workflow.

The old nodes are still there:

- The full Prompt Manager is now **Prompt Manager (legacy)**
- The simple one is **Prompt Manager (Basic, legacy)**

Workflows you already saved still find them. For a new workflow, use Prompt Manager.

## The browser and the other nodes

- The **Prompt Browser** (the **Prompts** button in the sidebar, and the browser a node opens) has the new look: categories, the grid and the list, the edit panel, and the dialogs
- **Prompt Generator**, **Prompt Generator Options**, **Prompt Extractor**, and **Prompt Layout Builder** do too
- **Prompt Composer** keeps its own grid of fragments. Its buttons and colours match the rest
- **Recipe Model Picker**, **Bbox Converter**, **Recipe Relay**, and **Recipe Renderer** match as well

The legacy Prompt Manager still opens, in the new colours.

## Multi LoRA Relay

One node that can join LoRA stacks and split them back apart, the way Recipe Relay does for a recipe. A stack you wire into a slot is added to that slot.

Multi LoRA Combine and Multi LoRA Splitter are the old way. Workflows that use them still run.

## Fixes

- Saving from Prompt Manager (Basic) no longer wipes the extra LoRAs, recipe data, and negative prompt stored by the full Prompt Manager
- Importing a library keeps the whole prompt, including the category's base prompt and prefix
- LoRA and trigger-word switches stay as you set them when a run has no LoRAs plugged in
- Prompt Manager (Basic) warns about unsaved edits again, and switching to an empty category no longer errors
- The library is read once when it loads. A file that can't be read is never replaced with the default prompts
- Only JSON files can be opened as a library
