import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { mountCard } from "./fbui/card.js";
import { notifyChange, toast } from "./fbui/comfy.js";
import { button, helpBadge, ICONS } from "./fbui/controls.js";
import { chainCallback, el, keepKeyInField } from "./fbui/dom.js";
import { FONT, ROW_HEIGHT, T } from "./fbui/theme.js";
import { findWidget, hideInputsInDef, hideWidget } from "./fbui/widgets.js";
import { getHideNSFW, openPromptBrowserForSave, setHideNSFW, showThumbnailBrowser } from "./prompt_browser.js";
import { PROMPT_ADVANCED_ENDPOINT_PREFIX, SYSTEM_PROMPTS_ENDPOINT_PREFIX, buildSavePromptRequestBodyForEndpoint, getCategoryPromptEntries, isHiddenPromptEntryKey } from "./prompt_store_adapters.js";
import { mayLeavePrompt } from "./prompt_unsaved.js";

const NODE_NAME = "PromptGenerator";
const MIN_WIDTH = 380;
const TEXT_MIN_HEIGHT = 90;
const CSS_ID = "pg-css-v2";
const TWO = "display:grid;grid-template-columns:repeat(2,minmax(0,1fr))";

const ENGINE_LABELS = { native: "Native", llama: "Llama" };
const ENGINE_TITLES = {
    native: "ComfyUI runs a .safetensors text encoder from models/text_encoders itself. Recommended: Comfy manages its memory.",
    llama: "A llama.cpp server runs a GGUF model.",
};

const GUIDE = [
    "Pick a system prompt with ◀ ▶ or click its name to browse them.",
    "Write a prompt, connect an image, or both.",
    "Click the name to browse saved prompts, the disk to save, ◀ ▶ to step through them, or × to clear.",
    ["Native", "ComfyUI runs any .safetensors text encoder in models/text_encoders. Recommended, for the memory handling."],
    ["Llama", "a llama.cpp server runs a GGUF model, if you prefer that."],
    ["Unload after", "drop the native model, or stop the llama server, when the run ends."],
    ["Clear VRAM", "free VRAM before and after a Llama run."],
];

function ensureCss() {
    if (document.getElementById(CSS_ID)) return;
    const style = document.createElement("style");
    style.id = CSS_ID;
    style.textContent = `
.pg-name{flex:1 1 0;min-width:0;justify-content:flex-start;font:500 12px ${FONT}}
.pg-name span{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.fbui-btn.pg-save.dirty{border-color:${T.brand}}
.pg-text.fbui-text{width:100%;height:100%;min-height:${TEXT_MIN_HEIGHT}px;padding:6px 8px;box-sizing:border-box;resize:none;pointer-events:auto}
`;
    document.head.append(style);
}

// ---------------------------------------------------------------- system prompt

const getChoices = (prompts) => Object.entries(prompts)
    .filter(([category, entries]) => !category.startsWith("_") && entries && typeof entries === "object")
    .flatMap(([category, entries]) => Object.entries(getCategoryPromptEntries(entries, "generator"))
        .filter(([name, entry]) => {
            const text = entry && typeof entry === "object" ? entry.prompt : entry;
            return !name.startsWith("_") && String(text ?? "").trim();
        })
        .map(([name]) => `${category} / ${name}`))
    .sort((left, right) => left.toLowerCase().localeCompare(right.toLowerCase()));

const matchChoice = (value, choices, allowFallback) => {
    const normalized = String(value ?? "").trim().toLowerCase();
    const entries = choices.map(choice => {
        const separator = choice.indexOf(" / ");
        return { value: choice, category: choice.slice(0, separator), name: choice.slice(separator + 3) };
    });
    const exact = entries.find(entry => entry.value.toLowerCase() === normalized);
    const legacy = entries.find(entry => `${entry.name} (${entry.category})`.toLowerCase() === normalized);
    // A prompt moved to another category keeps its name.
    const previousName = normalized.includes(" / ") ? normalized.slice(normalized.indexOf(" / ") + 3) : normalized;
    const names = entries.filter(entry => entry.name.toLowerCase() === previousName);
    const match = exact || legacy || (names.length === 1 ? names[0] : null);
    if (match || !allowFallback) return match;
    return entries.find(entry => entry.value.toLowerCase() === "image / enhance prompt") || entries[0] || null;
};

async function loadSystemPrompts(node) {
    const response = await api.fetchApi(`${SYSTEM_PROMPTS_ENDPOINT_PREFIX}/get-prompts`, { cache: "no-store" });
    if (!response.ok) throw new Error(`Could not load system prompts (${response.status})`);
    const prompts = await response.json();
    node.prompts = prompts;
    // The combo list comes from page load; keep it current with prompts added or moved since.
    const widget = findWidget(node, "system_prompt");
    const choices = getChoices(prompts);
    if (choices.length && widget?.options && typeof widget.options.values !== "function") widget.options.values = choices;
    return prompts;
}

async function pickSystemPrompt(node, direction) {
    const pg = node._pg;
    if (pg.busy) return;
    pg.busy = true;
    try {
        const value = String(findWidget(node, "system_prompt")?.value ?? "");
        if (direction) {
            const choices = getChoices(await loadSystemPrompts(node));
            if (!choices.length) return;
            const index = choices.indexOf(value);
            const nextIndex = index < 0 ? (direction > 0 ? 0 : choices.length - 1) : (index + direction + choices.length) % choices.length;
            pg.card.setWidget("system_prompt", choices[nextIndex]);
        } else {
            const separator = value.indexOf(" / ");
            const selection = await showThumbnailBrowser(node, separator < 0 ? "" : value.slice(0, separator), separator < 0 ? value : value.slice(separator + 3), {
                title: "Select System Prompt",
                endpointPrefix: SYSTEM_PROMPTS_ENDPOINT_PREFIX,
                loadPromptsFn: () => loadSystemPrompts(node),
                preferenceScope: "system",
                promptOnly: true,
            });
            if (selection?.prompt) pg.card.setWidget("system_prompt", `${selection.category} / ${selection.prompt}`);
        }
    } catch (error) {
        console.error("[PromptGenerator] System prompt selection failed:", error);
        toast(String(error.message || error), { severity: "error", summary: "System prompts unavailable" });
    } finally {
        pg.busy = false;
    }
}

// A saved name that no longer matches (a legacy label, a prompt moved to
// another category) becomes its current "Category / Name".
function migrateSystemPrompt(node, choices, allowFallback) {
    const widget = findWidget(node, "system_prompt");
    const match = widget && choices.length ? matchChoice(widget.value, choices, allowFallback) : null;
    if (!match || widget.value === match.value) return;
    console.log(`[PromptGenerator] Migrated system prompt '${widget.value}' to '${match.value}'.`);
    widget.value = match.value;
    node._pg.card.refresh();
}

function systemPromptBar(node) {
    ensureCss();
    // The system prompt as a button that opens the browser, ‹ › stepping through them.
    const bar = el("div", "fbui-field");
    const label = el("span");
    const name = button("", { primary: true, onClick: () => pickSystemPrompt(node, 0) });
    name.classList.add("pg-name");
    name.append(label);
    const back = button("", { icon: ICONS.chevronLeft, title: "Previous system prompt", onClick: () => pickSystemPrompt(node, -1) });
    const next = button("", { icon: ICONS.chevronRight, title: "Next system prompt", onClick: () => pickSystemPrompt(node, 1) });
    bar.append(name, back, next);
    return {
        element: bar,
        sync(values) {
            label.textContent = String(values.system_prompt ?? "").replace(" / ", " : ");
            name.title = `System prompt: ${values.system_prompt ?? ""}\nClick to browse the system prompts`;
        },
    };
}

// ---------------------------------------------------------------- Prompt Manager library
// The generator's own prompts stay on node.prompts. The shared Prompt Manager
// library lives on node._pg.library, and is copied onto node.prompts only
// while its browser is open.

const entryText = (entry) => (typeof entry === "string" ? entry : String(entry?.prompt ?? ""));

function librarySelection(node) {
    return {
        category: String(node.properties?.pg_prompt_category || ""),
        name: String(node.properties?.pg_prompt_name || ""),
    };
}

function preferredLibraryCategory(node, fallback) {
    const library = node._pg?.library || {};
    const llm = Object.keys(library).find((key) => {
        const category = library[key];
        return key.trim().toLowerCase() === "llm"
            && category && typeof category === "object" && !Array.isArray(category)
            && !(getHideNSFW() === true && category.__meta__?.nsfw === true);
    });
    return llm || fallback;
}

function rememberLibraryPrompt(node, category, name) {
    if (!node.properties) node.properties = {};
    node.properties.pg_prompt_category = String(category || "");
    node.properties.pg_prompt_name = String(name || "");
    notifyChange();
}

const LIBRARY_ENDPOINT = PROMPT_ADVANCED_ENDPOINT_PREFIX;

async function fetchLibrary(node) {
    const response = await api.fetchApi(`${LIBRARY_ENDPOINT}/get-prompts`, { cache: "no-store" });
    if (!response.ok) throw new Error(`Could not load prompts (${response.status})`);
    const prompts = await response.json();
    node._pg.library = prompts;
    node._pg.card?.refresh();
    return prompts;
}

// The browser reads whichever library is on node.prompts.
async function loadManagerPrompts(node) {
    const prompts = await fetchLibrary(node);
    node.prompts = prompts;
    return prompts;
}

function managerLoaderWithInitialLibrary(prompts) {
    let initial = prompts;
    return async (node) => {
        if (initial) {
            node.prompts = initial;
            initial = null;
            return node.prompts;
        }
        return loadManagerPrompts(node);
    };
}

function libraryList(node) {
    const hide = getHideNSFW() === true;
    const out = [];
    for (const [category, entries] of Object.entries(node._pg?.library ?? {})) {
        if (!entries || typeof entries !== "object" || isHiddenPromptEntryKey(category)) continue;
        const categoryNsfw = entries.__meta__?.nsfw === true;
        for (const [name, entry] of Object.entries(getCategoryPromptEntries(entries, "manager"))) {
            if (hide && (categoryNsfw || entry?.nsfw === true)) continue;
            out.push({ category, name });
        }
    }
    return out;
}

function libraryEntry(node, category, name) {
    const entries = node._pg?.library?.[category];
    if (!entries || typeof entries !== "object" || !name) return null;
    return getCategoryPromptEntries(entries, "manager")[name] ?? null;
}

function libraryIsDirty(node) {
    const { category, name } = librarySelection(node);
    const entry = libraryEntry(node, category, name);
    const text = String(findWidget(node, "prompt")?.value ?? "");
    return entry == null ? text !== "" : text !== entryText(entry);
}

async function mayLeaveLibrary(node) {
    if (!node._pg.library) await fetchLibrary(node);
    return mayLeavePrompt(libraryIsDirty(node), () => saveLibraryPrompt(node, true));
}

function selectionIsNsfw(node) {
    const { category, name } = librarySelection(node);
    const entries = node._pg?.library?.[category];
    if (!entries || typeof entries !== "object") return false;
    if (entries.__meta__?.nsfw === true) return true;
    return name ? libraryEntry(node, category, name)?.nsfw === true : false;
}

// A workflow already sitting on an NSFW prompt should see it. The hide
// preference comes back on the next page load.
function revealNsfw(node) {
    if (selectionIsNsfw(node) && getHideNSFW() !== false) setHideNSFW(false);
}

// The text box ignores outside writes while it is focused, and its change
// handler writes that old text back. Hold it open, then put the new text in
// both places, or clear / load / step only land on the second try.
function applyPromptText(node, text) {
    const next = String(text ?? "");
    const area = node._pg?.area;
    if (area && document.activeElement === area) area.blur();
    node._pg.holdText = true;
    try {
        if (area && area.value !== next) area.value = next;
        const widget = findWidget(node, "prompt");
        if (widget && widget.value !== next) node._pg.card.setWidget("prompt", next);
        // setWidget writes the text and does not redraw the card, so the name
        // on the bar would stay on the previous prompt.
        node._pg.card.refresh();
    } finally {
        node._pg.holdText = false;
    }
}

function showLibraryPrompt(node, category, name) {
    rememberLibraryPrompt(node, category, name);
    applyPromptText(node, entryText(libraryEntry(node, category, name)));
}

async function clearLibraryPrompt(node) {
    const pg = node._pg;
    if (pg.busy) return;
    pg.busy = true;
    try {
        if (!(await mayLeaveLibrary(node))) return;
        rememberLibraryPrompt(node, "", "");
        applyPromptText(node, "");
    } catch (error) {
        console.error("[PromptGenerator] Could not clear prompt:", error);
        toast(String(error.message || error), { severity: "error", summary: "Prompts unavailable" });
    } finally {
        pg.busy = false;
    }
}

async function stepLibraryPrompt(node, direction) {
    const pg = node._pg;
    if (pg.busy) return;
    pg.busy = true;
    try {
        if (!(await mayLeaveLibrary(node))) return;
        revealNsfw(node);
        const list = libraryList(node);
        if (!list.length) {
            toast("No saved prompts yet.");
            return;
        }
        const { category, name } = librarySelection(node);
        const index = list.findIndex((item) => item.category === category && item.name === name);
        const start = index < 0 ? (direction > 0 ? -1 : 0) : index;
        const next = list[(start + direction + list.length) % list.length];
        showLibraryPrompt(node, next.category, next.name);
    } catch (error) {
        console.error("[PromptGenerator] Could not step saved prompts:", error);
        toast(String(error.message || error), { severity: "error", summary: "Prompts unavailable" });
    } finally {
        pg.busy = false;
    }
}

async function browseLibraryPrompt(node) {
    const pg = node._pg;
    if (pg.busy) return;
    pg.busy = true;
    let browserOpened = false;
    try {
        if (!(await mayLeaveLibrary(node))) return;
        const library = await fetchLibrary(node);
        const { category, name } = librarySelection(node);
        const initialCategory = preferredLibraryCategory(node, category);
        const initialName = initialCategory === category ? name : "";
        const entries = getCategoryPromptEntries(pg.library[initialCategory], "manager");
        const showEmptyDefault = initialCategory.trim().toLowerCase() === "llm"
            && !Object.values(entries).some((entry) => getHideNSFW() !== true || entry?.nsfw !== true);
        browserOpened = true;
        const picked = await showThumbnailBrowser(node, initialCategory, initialName, {
            title: "Select Prompt",
            endpointPrefix: LIBRARY_ENDPOINT,
            loadPromptsFn: managerLoaderWithInitialLibrary(library),
            preferenceScope: "manager",
            filterEmptyCategories: !showEmptyDefault,
            showAllCategoriesToggle: true,
            // One click loads the prompt. Edit mode would take the first click
            // for the side panel and only return the prompt on a second click.
            allowEditMode: false,
        });
        if (picked?.prompt) showLibraryPrompt(node, picked.category, picked.prompt);
    } catch (error) {
        console.error("[PromptGenerator] Prompt selection failed:", error);
        toast(String(error.message || error), { severity: "error", summary: "Prompts unavailable" });
    } finally {
        if (browserOpened) {
            try {
                await loadSystemPrompts(node);
            } catch (error) {
                console.warn("[PromptGenerator] Could not restore system prompts.", error);
            }
        }
        pg.busy = false;
    }
}

async function saveLibraryPrompt(node, withinAction = false) {
    const pg = node._pg;
    if (pg.busy && !withinAction) return null;
    const text = String(findWidget(node, "prompt")?.value ?? "");
    if (!text.trim()) {
        toast("Write a prompt before saving it.");
        return;
    }
    if (!withinAction) pg.busy = true;
    try {
        const library = await fetchLibrary(node);
        const { category, name } = librarySelection(node);
        const entry = libraryEntry(node, category, name);
        const initialCategory = preferredLibraryCategory(node, category);
        const initialName = name ? `${name} copy` : "New Prompt";
        const draft = { category: initialCategory, name: initialName, text, thumbnail: entry?.thumbnail || null };
        if (entry && typeof entry === "object") {
            for (const key of ["loras_a", "loras_b", "loras_c", "loras_d", "trigger_words", "workflow_data", "nsfw", "negative_prompt"]) {
                if (key in entry) draft[key] = entry[key];
            }
        }
        if (entry) {
            for (const key of ["trigger_words", ...(!draft.workflow_data ? ["loras_a", "loras_b", "loras_c", "loras_d"] : [])]) {
                if (!(key in draft)) draft[key] = [];
            }
            if (entry && selectionIsNsfw(node)) draft.nsfw = true;
        }
        const saved = await openPromptBrowserForSave({
            node,
            currentCategory: initialCategory,
            currentPrompt: initialCategory === category ? name : "",
            title: "Save Prompt",
            saveButtonText: "Save Prompt",
            saveDraftHint: name
                ? "A copy is named for you. Change the name to save a new prompt, or use an existing name to update it."
                : "Choose a name for your prompt, or use an existing name to update it.",
            namePlaceholder: "Prompt name",
            initialName,
            saveWithEditPanel: true,
            saveMode: true,
            showNSFWOnOpen: entry?.nsfw === true,
            saveDraft: draft,
            endpointPrefix: LIBRARY_ENDPOINT,
            loadPromptsFn: managerLoaderWithInitialLibrary(library),
            showAllCategoriesToggle: true,
            onSave: async ({ category: target, name: saveName, text: editedText, thumbnail, ...edited }) => {
                const promptName = String(saveName || "").trim();
                const targetCategory = String(target || "").trim();
                if (!promptName || !targetCategory) return { success: false, error: "Category and prompt name are required." };
                const payload = {
                    category: targetCategory,
                    name: promptName,
                    text: typeof editedText === "string" ? editedText : text,
                    thumbnail,
                    prompt_manager_v2: true,
                };
                for (const key of ["loras_a", "loras_b", "loras_c", "loras_d", "trigger_words", "workflow_data", "nsfw", "negative_prompt"]) {
                    if (key in edited) payload[key] = edited[key];
                }
                if (!entry) {
                    const targetEntry = libraryEntry(node, targetCategory, promptName);
                    if (targetEntry && typeof targetEntry === "object") {
                        for (const key of ["loras_a", "loras_b", "loras_c", "loras_d", "trigger_words", "workflow_data", "nsfw", "negative_prompt"]) {
                            if (!(key in payload) && key in targetEntry) payload[key] = targetEntry[key];
                        }
                    }
                }
                const body = buildSavePromptRequestBodyForEndpoint(LIBRARY_ENDPOINT, payload);
                const response = await api.fetchApi(`${LIBRARY_ENDPOINT}/save-prompt`, {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify(body),
                });
                const result = await response.json();
                if (!result?.success) return { success: false, error: result?.error || "Could not save the prompt." };
                if (!result.prompts || typeof result.prompts !== "object") return { success: false, error: "The saved prompt library was not returned." };
                node._pg.library = result.prompts;
                rememberLibraryPrompt(node, targetCategory, promptName);
                applyPromptText(node, entryText(libraryEntry(node, targetCategory, promptName)));
                return { success: true, category: targetCategory, name: promptName };
            },
        });
        if (saved?.success) pg.card.refresh();
        return saved;
    } catch (error) {
        console.error("[PromptGenerator] Save failed:", error);
        toast(String(error.message || error), { severity: "error", summary: "Could not save the prompt" });
    } finally {
        try {
            await loadSystemPrompts(node);
        } catch (error) {
            console.warn("[PromptGenerator] Could not restore system prompts.", error);
        }
        if (!withinAction) pg.busy = false;
    }
}

function libraryPromptBar(node) {
    ensureCss();
    const bar = el("div", "fbui-field");
    const label = el("span");
    const name = button("", { primary: true, onClick: () => browseLibraryPrompt(node) });
    name.classList.add("pg-name");
    name.append(label);
    const save = button("", { icon: ICONS.save, title: "Save this prompt to Prompt Manager", onClick: () => saveLibraryPrompt(node) });
    save.classList.add("pg-save");
    save.setAttribute("aria-label", "Save current prompt");
    const back = button("", { icon: ICONS.chevronLeft, title: "Previous saved prompt", onClick: () => stepLibraryPrompt(node, -1) });
    const next = button("", { icon: ICONS.chevronRight, title: "Next saved prompt", onClick: () => stepLibraryPrompt(node, 1) });
    const clear = button("", { icon: ICONS.close, title: "Clear the prompt", onClick: () => clearLibraryPrompt(node) });
    bar.append(name, save, back, next, clear);
    const control = {
        element: bar,
        sync() {
            const { category, name: prompt } = librarySelection(node);
            label.textContent = category && prompt ? `${category} : ${prompt}` : "Select a prompt";
            save.classList.toggle("dirty", libraryIsDirty(node));
            save.title = libraryIsDirty(node) ? "Unsaved changes: save this prompt to Prompt Manager" : "Save this prompt to Prompt Manager";
            name.title = category && prompt
                ? `${category} : ${prompt}\nClick to browse Prompt Manager`
                : "Click to browse Prompt Manager";
        },
    };
    node._pg.syncLibraryBar = () => control.sync();
    return control;
}

// A multiline widget as the card's text area.
function textPanel(name, placeholder) {
    return (node, card) => {
        const area = el("textarea", "fbui-text pg-text");
        // Spelling and grammar underlines, as on Prompt Manager's prompt box.
        area.spellcheck = true;
        if (name === "prompt" && node._pg) node._pg.area = area;
        const held = () => node._pg?.holdText === true;
        area.addEventListener("input", () => {
            if (held()) return;
            card.setWidget(name, area.value, { settle: false });
            if (name === "prompt") node._pg?.syncLibraryBar?.();
        });
        area.addEventListener("change", () => {
            if (held()) return;
            card.setWidget(name, area.value);
        });
        // Typing and selecting here must not drag the node or reach the canvas.
        // Ctrl/Cmd+Up/Down is left for ComfyUI, which weights the selected words.
        area.addEventListener("pointerdown", (event) => event.stopPropagation());
        area.addEventListener("keydown", keepKeyInField);
        return {
            element: area,
            sync(values) {
                area.placeholder = typeof placeholder === "function" ? placeholder(values) : placeholder;
                const shown = String(values[name] ?? "");
                if (area.value !== shown && (held() || document.activeElement !== area)) area.value = shown;
            },
        };
    };
}

// ---------------------------------------------------------------- chips

// A chip for a BOOLEAN widget: lit (the bright blue of an enabled choice)
// while on, greyed while `active()` says it has no effect.
function chip(node, card, name, { text, title, active = () => true }) {
    const element = button(text, { grow: true, title, onClick: () => card.setWidget(name, !findWidget(node, name)?.value) });
    return {
        element,
        sync() {
            const live = active();
            element.disabled = !live;
            element.classList.toggle("primary", live && Boolean(findWidget(node, name)?.value));
        },
    };
}

function chipPair(...chips) {
    return (node, card) => {
        const built = chips.map(([name, options]) => chip(node, card, name, options(node)));
        const field = el("div", "fbui-field");
        field.style.cssText = TWO;
        field.append(...built.map((item) => item.element));
        return { element: field, sync: () => built.forEach((item) => item.sync()) };
    };
}

// A model by its file name alone: no folder, no extension.
const pathParts = (path) => String(path).split(/[\\/]/);
const modelLabel = (value) => pathParts(value).pop().replace(/\.(gguf|safetensors)$/i, "");

// Folder heading for a text encoder, the way Load Model groups a path:
// "Krea2 / Edit" above the file name. A file sitting in text_encoders itself
// goes under that folder name.
const SELECT_DEFAULT = "(use default)";
const SELECT_MODEL = "(select model)";
const ENCODER_PLACEHOLDERS = new Set([SELECT_DEFAULT, SELECT_MODEL, "(Use Default)", "(Use Defaults)", "(Select Model)", "Select Default"]);

function preferredNativeModel() {
    const value = app?.ui?.settings?.getSettingValue?.("PromptManager.PreferredNativeModel");
    const raw = value && typeof value === "object" ? (value.value ?? value.text ?? "") : value;
    if (raw == null || raw === "" || raw === "(None)" || raw === "Default (auto-select)") return "";
    return String(raw);
}

// The list is built when the node is created, which can be after the preference
// was saved and before a settings refresh sees the node. Shape it here.
function applyNativeEncoderChoices(node) {
    const widget = findWidget(node, "text_encoder");
    const options = widget?.options;
    if (!options || typeof options.values === "function" || !Array.isArray(options.values)) return;
    const models = options.values.filter((value) => value && !ENCODER_PLACEHOLDERS.has(value));
    const placeholder = preferredNativeModel() ? SELECT_DEFAULT : SELECT_MODEL;
    options.values = [placeholder, ...models];
    if (widget.value == null || widget.value === "" || ENCODER_PLACEHOLDERS.has(widget.value)) widget.value = placeholder;
    node._pg?.card?.refresh?.();
}

function watchNativePreference() {
    if (watchNativePreference.installed || !app?.ui?.settings?.addEventListener) return;
    watchNativePreference.installed = true;
    app.ui.settings.addEventListener("PromptManager.PreferredNativeModel.change", () => {
        const seen = new Set();
        const walk = (graph) => {
            if (!graph || seen.has(graph)) return;
            seen.add(graph);
            for (const node of graph.nodes ?? []) {
                const kind = node?.comfyClass || node?.constructor?.comfyClass || node?.type;
                if (kind === NODE_NAME) applyNativeEncoderChoices(node);
                if (node?.subgraph) walk(node.subgraph);
            }
        };
        walk(app.graph);
    });
}

function encoderGroup(value) {
    if (!value || ENCODER_PLACEHOLDERS.has(value)) return null;
    return pathParts(value).slice(0, -1).join(" / ") || "text_encoders";
}

const isNative = (node) => findWidget(node, "engine")?.value === "native";

// ---------------------------------------------------------------- node

function setupNode(node) {
    ensureCss();
    watchNativePreference();
    applyNativeEncoderChoices(node);
    const pg = { busy: false };
    node._pg = pg;
    hideWidget(findWidget(node, "system_prompt"));
    pg.card = mountCard(node, {
        minWidth: MIN_WIDTH,
        rows: [
            // Set and forget: folded under Options.
            { group: "options", label: "Options" },
            { group: "options", widget: "engine", label: "Engine", kind: "segment", labels: ENGINE_LABELS, titles: ENGINE_TITLES },
            { group: "options", widget: "model", label: "Model", kind: "select", labels: modelLabel, when: (values) => values.engine !== "native" },
            { group: "options", widget: "text_encoder", label: "Model", kind: "select", labels: modelLabel, groups: encoderGroup, when: (values) => values.engine === "native" },
            {
                group: "options",
                label: "Output",
                widgets: ["format_as_json", "enable_thinking"],
                control: chipPair(
                    ["format_as_json", () => ({ text: "JSON", title: "Format the output as structured JSON with a scene breakdown" })],
                    ["enable_thinking", () => ({ text: "Thinking", title: "Let a model that can reason think first; its thoughts go to the thoughts output" })],
                ),
            },
            {
                group: "options",
                label: "Memory",
                widgets: ["stop_server_after", "clear_vram_on_run"],
                control: chipPair(
                    ["stop_server_after", () => ({ text: "Unload after", title: "Stop the llama server, or drop the native model, when the run ends" })],
                    ["clear_vram_on_run", (n) => ({ text: "Clear VRAM", title: "Free VRAM before and after a Llama run", active: () => !isNative(n) })],
                ),
            },
            { group: "options", pair: ["seed", "control_after_generate"], label: "Seed" },
            { panel: systemPromptBar, height: ROW_HEIGHT },
            { panel: textPanel("prompt", "Enter prompt…"), grow: true, height: TEXT_MIN_HEIGHT, widgets: ["prompt"] },
            { panel: libraryPromptBar, height: ROW_HEIGHT },
        ],
    });
    fetchLibrary(node).catch((error) => console.warn("[PromptGenerator] Could not load Prompt Manager prompts.", error));
    // The bar is a panel, so a new pick redraws the card here.
    chainCallback(findWidget(node, "system_prompt"), "callback", () => pg.card.refresh());
    helpBadge(node, GUIDE);
    chainCallback(node, "onConfigure", () => {
        applyNativeEncoderChoices(node);
        // Legacy labels such as "Enhance Prompt (Image)" migrate at once so an immediate queue never sends them.
        const widget = findWidget(node, "system_prompt");
        if (!String(widget?.value ?? "").includes(" / ")) {
            const values = widget?.options?.values;
            migrateSystemPrompt(node, Array.isArray(values) ? values : [], false);
        }
        // The combo's choices date from page load, so the value is checked against the live list.
        loadSystemPrompts(node)
            .then((prompts) => migrateSystemPrompt(node, getChoices(prompts), true))
            .catch((error) => console.warn("[PromptGenerator] Could not refresh system prompts; keeping the saved selection.", error));
    });
}

// ---------------------------------------------------------------- options node

const OPTIONS_NAME = "PromptGenOptions";
const OPTIONS_WIDGETS = ["model", "system_prompt_mode", "system_prompt", "use_model_default_sampling", "temperature", "top_k", "top_p", "min_p", "repeat_penalty", "context_size", "max_length", "gpu_device", "show_everything_in_console"];
const OPTIONS_GUIDE = [
    "Connect it to the Prompt Generator's options input.",
    ["Instructions", "replace the system prompt with the text below, or add it after."],
    ["Model sampling", "on: the model's own settings; off: the ones shown below it."],
    ["Llama", "context size and GPU for llama.cpp."],
    ["Native", "the longest answer, in tokens, for a native text encoder."],
    "image2 … image5 add pictures after the Prompt Generator's images.",
];
const custom = (values) => values.use_model_default_sampling === false;

function setupOptionsNode(node) {
    ensureCss();
    // The model moved to the Prompt Generator; old workflows still pass theirs through.
    hideWidget(findWidget(node, "model"));
    mountCard(node, {
        minWidth: 320,
        rows: [
            { widget: "system_prompt_mode", label: "Instructions", kind: "segment", labels: { replace: "Replace", append: "Append" } },
            { panel: textPanel("system_prompt", (values) => (values.system_prompt_mode === "append" ? "Added after the system prompt…" : "Replaces the system prompt…")), grow: true, height: TEXT_MIN_HEIGHT, widgets: ["system_prompt"] },
            { widget: "use_model_default_sampling", label: "Model sampling" },
            { widget: "temperature", label: "Temperature", when: custom },
            { pair: ["top_k", "top_p"], label: "Top K · P", when: custom },
            { pair: ["min_p", "repeat_penalty"], label: "Min P · Rep", when: custom },
            { section: "Llama" },
            { widget: "context_size", label: "Context" },
            { widget: "gpu_device", label: "GPU", kind: "text", placeholder: "system default" },
            { section: "Native" },
            { widget: "max_length", label: "Max length" },
            { section: "Console" },
            { widget: "show_everything_in_console", label: "Show all" },
        ],
    });
    helpBadge(node, OPTIONS_GUIDE);
}

function migrateLegacyPromptGenOptionsWidgets(node) {
    if (!node?.widgets || node.widgets.length === 0) {
        return false;
    }

    const byName = (name) => node.widgets.find(w => w.name === name);
    const modeWidget = byName("system_prompt_mode");
    const systemPromptWidget = byName("system_prompt");
    const useDefaultWidget = byName("use_model_default_sampling");
    const temperatureWidget = byName("temperature");
    const topKWidget = byName("top_k");
    const topPWidget = byName("top_p");
    const minPWidget = byName("min_p");
    const repeatPenaltyWidget = byName("repeat_penalty");
    const contextSizeWidget = byName("context_size");
    const showConsoleWidget = byName("show_everything_in_console");

    if (!modeWidget || !systemPromptWidget || !useDefaultWidget || !temperatureWidget ||
        !topKWidget || !topPWidget || !minPWidget || !repeatPenaltyWidget ||
        !contextSizeWidget || !showConsoleWidget) {
        return false;
    }

    const modeIsValid = modeWidget.value === "replace" || modeWidget.value === "append";
    const looksLegacyShape = typeof systemPromptWidget.value === "boolean" && typeof useDefaultWidget.value === "number";

    if (modeIsValid && !looksLegacyShape) {
        return false;
    }

    const oldSystemPrompt = modeWidget.value;
    const oldUseDefaultSampling = systemPromptWidget.value;
    const oldTemperature = useDefaultWidget.value;
    const oldTopK = temperatureWidget.value;
    const oldTopP = topPWidget.value;
    const oldMinP = topPWidget.value;
    const oldRepeatPenalty = repeatPenaltyWidget.value;
    const oldContextSize = contextSizeWidget.value;
    const oldShowInConsole = showConsoleWidget.value;

    modeWidget.value = "replace";
    systemPromptWidget.value = typeof oldSystemPrompt === "string" ? oldSystemPrompt : "";
    useDefaultWidget.value = Boolean(oldUseDefaultSampling);
    temperatureWidget.value = Number(oldTemperature);
    topKWidget.value = Number.isFinite(Number(oldTopK)) ? Math.round(Number(oldTopK)) : oldTopK;
    topPWidget.value = Number(oldTopP);
    minPWidget.value = Number(oldMinP);
    repeatPenaltyWidget.value = Number(oldRepeatPenalty);
    contextSizeWidget.value = Number.isFinite(Number(oldContextSize)) ? Math.round(Number(oldContextSize)) : oldContextSize;
    showConsoleWidget.value = Boolean(oldShowInConsole);

    node.serialize_widgets = true;
    app.graph.setDirtyCanvas(true, true);
    console.log("[PromptManager] Migrated legacy PromptGenOptions widget order for workflow compatibility.");
    return true;
}

app.registerExtension({
    name: "comfyui-prompt-manager.generator",
    async beforeRegisterNodeDef(nodeType, nodeData, app) {
        if (nodeData.name === OPTIONS_NAME) {
            hideInputsInDef(nodeData, OPTIONS_WIDGETS);
            chainCallback(nodeType.prototype, "onNodeCreated", function () {
                migrateLegacyPromptGenOptionsWidgets(this);
                setupOptionsNode(this);
                this.setSize([380, 460]);
            });
            chainCallback(nodeType.prototype, "onConfigure", function () {
                migrateLegacyPromptGenOptionsWidgets(this);
            });
        }

        if (nodeData.name === NODE_NAME) {
            hideInputsInDef(nodeData, ["system_prompt", "prompt", "engine", "model", "text_encoder", "format_as_json", "enable_thinking", "stop_server_after", "clear_vram_on_run", "seed"]);
            chainCallback(nodeType.prototype, "onNodeCreated", function () {
                setupNode(this);
                this.setSize([420, 520]);
            });
        }
    }
});

console.log("[PromptManager] PromptGenerator extension loaded");
