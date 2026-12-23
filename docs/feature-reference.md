**This documentation is ongoing and will continue to improve**

### Prompt Manager
Allows for Saving and Loading prompts quickly using the Prompt Browser UI.
- Clicking the Blue Prompt Name button, under the text area, will open the Prompt Browser.
- Pressing the < > on each side of the button will quickly switch to the next prompt.
- **In Prompt Browser mode:**
  - Click the + to create new Categories.
  - Generate Thumbnails for Prompts or Categories (Right Click)
    - If not set, a Pop Up will ask you to select the model to use for generation.
  - Enable Edit mode to enable writing Prompts directly in the Browser.
    - Be sure to save the prompt before generating its thumbnail
    - Use the load icon on the thumbnail to preview the latest saved Save Image+ output; save the prompt to keep it. For batches, the last saved image is used. Outputs are tracked only while this browser session is open; run a workflow with saving enabled if none is available.
  - Right click provides other options such as:
    - Tagging as NSFW (filtering by default can be enabled in prefs)
    - Moving or Renaming
    - Pasting an image in as a Prompt
    - Generating a thumbnail for a Prompt
  - It is also possible to simply drag an image over a prompt to replace its Thumbnail.
- **On the node's Main UI:**
- Use Prompt input toggle to display incoming prompt (from Prompt Generator for example).
    - Toggling off allows editing that new prompt.
- Use LoRA input allows choosing which LoRAs are used:
    - Prompt LoRAs Only: This turns off any LoRAs connected to our node.
    - Combine LoRAs: This uses both the prompt and incoming LoRAs, but will remove duplicates.
    - Input LoRAs Only: For those times when you want just the Prompt but use your own new recipe.
    - **Do note: If a prompt is saved again, this can change the LoRAs assigned to the Prompt**
- LoRA Support:
    - Supports the Add-On LoRA Manager to display LoRA Thumbnails on Hover.
    - LoRA input supports either Traditional LoRA Stackers or the new included Multi LoRA Stacker.
    - Using normal LoRA Stackers, two stacks of LoRAs can be used and will be displayed in our UI.
    - Connecting Multi LoRA Stacker instead allows up to four stacks to be displayed.
        - Multi LoRA Stacker uses the LoRA Manager add-on at its core and is needed for it to work.
    - When LoRAs are used, the UI will display them as tags, allowing strength editing or toggling On or Off.
    - A list of Trigger words can be connected and will be displayed as Tags that can be toggled On or Off.
    - LoRAs are saved with prompt entries; this includes their state (On or Off) as well as their Strength.
    - Missing LoRAs will be displayed as Red.
- The Save Button opens up the Prompt Browser, allowing saving under any category.
- The New Prompt Button is practical when you want to clear everything, including LoRAs, and start fresh.
- The More button allows access to Exporting your Saved Prompt, but also merging another JSON. Be careful.

### Prompt Manager v2
- Click the prompt selector to browse the library. The disk icon opens the save editor and has a blue outline when the prompt text, LoRAs or trigger words have unsaved edits.
- The save editor starts with a copy name, so saving a changed prompt does not replace the original. Change the name and category as needed; saving over an existing name requires confirmation.
- The save icon works even when it is grey, including to save connected LoRAs and trigger words. The arrows step through prompts. When unsaved-change warnings are enabled, opening the browser, switching or clearing offers Save, Discard and Switch, or Cancel. Canceling the browser keeps the draft.
- The clear icon starts a blank draft without deleting the library entry. Connected inputs remain connected and can contribute LoRAs and trigger words after a run.
- Right-click the selector to undo LoRA and trigger-word edits. Delete prompts from their browser context menu; import and export libraries from the prompts sidebar.

### Prompt Manager (Basic)
A simpler no frills version that supports only Prompts. (This is the OG node)
- Select category and prompt using a purely comfy UI.
- If saving over an existing prompt, LoRAs and Thumbnails will be preserved.
- If NSFW filtering is enabled, NSFW Prompts will be hidden.
- LLM input toggle works similar to full node.

### Simple Prompt Extractor
- Connect a file-backed VIDEO or an IMAGE directly from Load Image or Load Image+. The node reads embedded metadata and outputs positive and negative prompts and a `MULTI_LORA_STACK` compatible with Multi LoRA Stacker.
- Images are tensors without embedded metadata, so arbitrary image-processing nodes cannot provide the original file; connect the loader directly. Videos without a file-backed source cannot be extracted.
- The source file must still exist and contain supported prompt metadata. LoRA slots C and D are available when the embedded recipe provides them.


### Prompt Generator (V2)
Generates prompts with ComfyUI's own text encoders (the Native engine, the default, and the one recommended for memory use). It lists every `.safetensors` in `models/text_encoders`, grouped by folder. Llama.cpp is still available if you prefer a GGUF model.
Allows downloading of 3 different sizes of Unsloth's Qwen 3.5, but users are free to add more models in models/gguf. If found, the add-on will list them. (Refresh when adding new ones)

- Comes with a bundle of pre-made System Prompts. 
- Use the arrows beside the system prompt name to cycle through saved prompts across categories, or click the name to open Prompt Browser on System Prompts. When loading workflows, legacy names such as `Enhance Prompt (Image)` are matched to current entries. Missing prompts fall back to `Image / Enhance Prompt` (or the first available entry if that default was removed), without changing other widget values.
- The prompt selector below the text box browses Prompt Manager's saved prompts. Use the disk icon to save (a blue outline marks unsaved text), the arrows to switch, and the clear icon for a blank prompt. When warnings are enabled, unsaved text is protected before browsing, switching or clearing. Saving an existing prompt starts with a copy name and retains its saved LoRAs, trigger words and recipe data.
- The browser and save editor open in the existing **LLM** category when available; otherwise they use the previous category behavior. You can still select another category.
- Create your own system prompts with the **Prompt Library Hub** (sidebar) or by clicking the system prompt name
- I highly recommend using the **rgthree add-on** and enable *"Auto Nest Subdirectories in Menus"*. This will display categories as submenus.
- Options to output in JSON format and enable Thinking mode.
- The stop_server_after toggle:
  - Drops the native text encoder, or stops llama.cpp, after generating the prompt
- The clear_vram_on_run toggle:
  - Unloads Comfy's model from memory before generating the prompt
  - Clears Vram again once the prompt is generated.
  - It is recommended to leave on, unless you are using small models
- On the Native engine, Clear VRAM is skipped and ComfyUI makes room for the text encoder itself. Unload after still drops that encoder when the run ends.
- Expected llama.cpp startup failures log one actionable summary without a console traceback. Enable **Show console** under Options and retry to see the traceback, full launch command, and server stderr. The workflow still fails normally, and unexpected errors retain their tracebacks.
- Lastly, the **Model Selection**:
  - Llama, (use default): uses the preferred Llama model, or the first one found when that preference is left on auto-select.
  - Native: (use default) only when Preferred Native Model is set. Otherwise the first choice is (select model). A run with nothing selected warns you to pick an encoder or set one in settings. It does not take the first file in the folder.
  - Missing saved model selections fall back to the default selection with a console warning. If no suitable model is available, generation still reports an error.
  - 3 Different Quant size of Qwen 3.5 can be automatically downloaded.
  - Any models you add in models/gguf, or any custom folder if set in preferences.
  - If you no longer want to see the built-in download entries, enable the `Hide downloadable built-in models` preference under Prompt Manager settings.
- Connect an image to `image_1` to reveal `image_2`, and so on, up to 10 inputs. Each input also accepts an image batch. Images are sent in input order.
- The `system_prompt` and `user_prompt` STRING inputs sit below the image inputs. Under **Options**, turn on **System** or **User** to use the connected text instead of the selected system prompt or the prompt text area. The replaced control is greyed out, and a toggle can only be turned on while its input is connected.
- Expand **Options** to set sampling parameters, Llama context and GPU, Native maximum length, and console logging. Native max length defaults to 4096 for both modes; increase it manually if thinking is cut off. Context and Max length appear for their respective engines.

The previous **Prompt Generator (legacy)** node from the main branch remains available with its old input names; new workflows should use **Prompt Generator** (V2). The legacy node uses V2's Llama backend (or a connected CLIP encoder); its former Ollama backend is not supported.

The **Prompt Generator Options (legacy)** node is available for existing **Prompt Generator (legacy)** workflows. It provides model and sampling settings, custom system-prompt instructions, and up to four additional images. Prompt Generator V2 has these controls integrated; the options node does not connect to V2. Create or edit V2 system prompts in the Prompt Library Hub instead of using instruction overrides.

### Prompt Library Hub
The **Prompts** button in ComfyUI's left sidebar opens the Prompt Library Hub (hide it with Settings > Prompt Manager > 4. Advanced Preferences > Show Prompts Sidebar Button): one place to browse, edit, import and export every Prompt Manager library. It has three sections:
- **Saved Prompts**: everything saved through Prompt Manager or Library Manager (prompts, recipes, Composer setups and layouts); the Prompt Browser's **Type** button filters them.
- **Saved Snippets**: the snippets used by Prompt Composer.
- **Saved System Prompts**: the system prompts used by Prompt Generator.

Every section has the same three buttons:
- **Browse & Edit**: opens the Prompt Browser on that library with the Edit tab on.
- **Import**: merge a file, choosing whether to keep or overwrite existing entries, or replace the library from a file. Replacing Saved Prompts replaces the entire shared library, including recipes, Composer setups and layouts. Saved Prompts and System Prompts can also restore missing built-in prompts without overwriting yours.
- **Export**: pick the categories to export as one JSON file (Snippets export selected prompt groups as a ZIP).

The Prompt Generator's system prompts are stored in *prompt_generator_data.json*, so you can author your own. Built-in prompts added by updates can be brought into your saved system prompts with **Restore defaults**.

### Prompt Extractor
Extract prompt, model, and LoRA info out of images, videos, and JSON workflow files.
- Supports ComfyUI, A1111/Forge, and WebP metadata formats.
- Grabs the frame of your choice from videos using a time slider.
- Dual LoRA stack extraction for compatible workflows.
- Can browse from either the input or output folders directly.
- Can also be used as an advanced media loader with metadata awareness

### Prompt Layout Builder
Draw a layout of boxes over a scene prompt, or load one from an LLM, and output it as a layout prompt for MOSS-Image, Ideogram 4 or Krea 2.
- The canvas follows the aspect ratio and megapixels, or a connected image's ratio with **Use Reference Ratio**. A connected image is also shown behind the boxes.
- Draw, move and resize boxes on the canvas, or type exact x/y/width/height values. Each box is an **Object**, **Character**, **Text** (with the exact words to render) or **Panel** (shown in Krea 2 mode), with a description and an optional color palette.
- The thumbnail button beside a description picks a Prompt Composer snippet for the box.
- Full screen editor, grid overlay, canvas text size, undo/redo (Ctrl/Cmd+Z), duplicate (Ctrl/Cmd+D) and delete (Del).
- A hint lists what is missing, such as a box without a description.
- **Output** formats:
  - **MOSS**: MOSS-Image layout JSON (the same format as the core MOSS-Image Layout Prompt), with meta tags, canvas type and palettes.
  - **Ideogram**: Ideogram 4 JSON caption (the same format as Build JSON Prompt (Ideogram)), with background, photo or art style, aesthetics, lighting, medium and a style palette.
  - **Krea 2**: Krea 2 grounding lines: a one-sentence summary, `@style; medium`, `~background`, then one line per box (panels first). Character boxes get a Person / Anime character / Furry tag and an optional ID; reuse the ID to keep the same character across panels. Requires the **krea2-turbo-bbox** model or LoRA, found here: [jimmycarter/krea2-turbo-bbox](https://huggingface.co/jimmycarter/krea2-turbo-bbox). See its PROMPTING.md for the prompt format and sampler settings.
- **Use import_json** reads the layout from `import_json` and locks the editor. It accepts layout JSON (percent, 0-1000 or MOSS-native boxes), Ideogram 4 captions, Krea 2 grounding lines, Create Bounding Boxes elements, or a saved layout's `manager_data` from Library Manager. Turn it off to keep editing the imported boxes.
- Prompt Generator system prompts for layouts (**Bbox** category): **MOSS Layout**, **Ideogram Layout** and **Krea 2 Layout**, each with **Create** and **From Image** versions. If they are missing, use **Restore defaults** for System Prompts in the Prompt Library Hub.
- Outputs: prompt, preview (the boxes drawn over the canvas), width, height and `manager_data` (save it with Library Manager).
- **Bbox Converter** converts layouts to and from ComfyUI's bounding-box types, so the builder can be chained with other box nodes. Connect a `layout_json` (any format the builder imports) or `bboxes` (bounding boxes, Create Bounding Boxes elements or their JSON); with both connected, a toggle picks the source. It outputs `layout_json` (passed through, or a percent layout when converting bboxes, without a prompt), pixel `bboxes` and `elements`.

## Recipe Toolset (Experimental)

The Recipe Toolset are a set of experimental nodes to lets you build, manage, and rerun reusable pipelines. You can write recipes from scratch in Builder, combine them with Prompt Manager / Prompt Manager Advanced to reuse saved prompts, or import existing metadata through Extractor when you want to bootstrap from something you already made. Then saved them as complete Recipes.

As Stated these were an experiment into improving Manager, but as been put aside a bit.  The technology behind it is what allowed for Thumbnail Generation in Prompt Browser.  The Recipe Relay node is great when creating slick workflows with a single link between subgraph, as it can stack 4 workflows of data in a single connection.

### Recipe Builder
The main place to create or tweak recipes.
- Build or modify recipes from scratch in one central spot.
- Inspect and adjust recipe fields without wiring every parameter by hand.
- Use it standalone, or connect it with other recipe/prompt nodes.
- Works well with Prompt Manager so saved prompts can be slotted into recipe-driven pipelines.
- Great for iterative tuning: extract once, keep tweaking values and rerendering until the pipeline feels right.
- Helps standardize presets so repeated jobs start from the same known-good setup.

### Recipe Extractor
Reads and normalizes workflow metadata into reusable recipe data.
- Converts raw generation metadata into a cleaner recipe format that's easier to edit and pass between nodes.
- Keeps important settings intact when moving from one-off runs to reusable setups.
- Useful when you want to recreate a look/style from an existing output and iterate from there.

### Recipe Renderer
Runs recipe-driven generation so you can rerun pipelines quickly.
- Interprets recipe data during execution to reproduce prior results or batch variants with minimal manual work.
- Cuts down setup time for repeated jobs by moving configuration into reusable recipe data.
- Especially handy when testing different prompts or inputs while keeping the same core recipe.

### Recipe Relay
A clean handoff point for recipe data between nodes.
- Passes recipe data and compatible context across the graph.
- Keeps larger graphs modular and easier to follow.
- Preserves context through the pipeline, so you don't lose recipe continuity when splitting graphs into stages.

### Recipe Model Loader
Loads models/checkpoints based on recipe data.
- Resolves model selections encoded in recipes so execution follows the intended model path automatically.
- Supports model slot selection and loader-specific behavior.
- Makes recipe playback more reliable across sessions by tying loader behavior to the saved recipe, not memory.
- Useful for multi-model pipelines where model choice is part of the recipe itself.

### Saving Recipes (Library Manager)
Recipe nodes pass their data as `manager_data`, the same type used by Prompt Manager, Prompt Composer and Prompt Layout Builder. Save, browse, and reuse recipes with the **Library Manager** (it replaces the former Recipe Manager).
- Persistent recipe storage so successful setups can be cataloged and recalled quickly.
- Works with Builder for quick review and updates.
- Encourages a library-style workflow: capture working recipes, name/tag them, and reapply them across projects.
- Good for keeping repeatable production presets while still allowing safe edits over time.

## Model Family Support

Built-in support includes:
- Flux 1
- Flux 2
- Ernie
- SDXL
- Wan
- Qwen
- Z-Image
- Wan Image
- Wan Video (I2V and T2V)
