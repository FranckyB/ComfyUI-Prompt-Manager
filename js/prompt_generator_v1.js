import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { mountCard } from "./fbui/card.js";
import { toast } from "./fbui/comfy.js";
import { button, helpBadge, ICONS } from "./fbui/controls.js";
import { chainCallback, el, keepKeyInField } from "./fbui/dom.js";
import { FONT, ROW_HEIGHT } from "./fbui/theme.js";
import { findWidget, hideInputsInDef, hideWidget } from "./fbui/widgets.js";
import { showThumbnailBrowser } from "./prompt_browser.js";
import { SYSTEM_PROMPTS_ENDPOINT_PREFIX, getCategoryPromptEntries } from "./prompt_store_adapters.js";

// Prompt Generator (legacy): the main-branch node, drawn with the FB UI card.
// Its Python inputs and widget order are unchanged; the card hides the stock
// widgets in place, so saved widgets_values and links load as before.
const NODE_NAME = "PromptGenerator";
const MIN_WIDTH = 380;
const TEXT_MIN_HEIGHT = 90;
const CSS_ID = "pg-css-v1";
const TWO = "display:grid;grid-template-columns:repeat(2,minmax(0,1fr))";
const CARD_WIDGETS = ["system_prompt", "prompt", "format_as_json", "enable_thinking", "stop_server_after", "clear_vram_on_run", "model", "seed"];

const GUIDE = [
    "Legacy node, kept for older workflows. New workflows should use Prompt Generator.",
    "Pick a system prompt with ◀ ▶ or click its name to browse them.",
    "Connect prompt_input to use its text instead of the prompt box.",
    "Connect Prompt Generator Options (legacy) to options for model, sampling and extra images.",
];

function ensureCss() {
    if (document.getElementById(CSS_ID)) return;
    const style = document.createElement("style");
    style.id = CSS_ID;
    style.textContent = `
.pgl-name{flex:1 1 0;min-width:0;justify-content:flex-start;font:500 12px ${FONT}}
.pgl-name span{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.pgl-text.fbui-text{width:100%;height:100%;min-height:${TEXT_MIN_HEIGHT}px;padding:6px 8px;box-sizing:border-box;resize:none;pointer-events:auto}
.pgl-locked{opacity:.42;filter:grayscale(.45)}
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
    const pg = node._pgl;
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
                allowMultiSelect: false,
            });
            if (selection?.prompt) pg.card.setWidget("system_prompt", `${selection.category} / ${selection.prompt}`);
        }
    } catch (error) {
        console.error("[PromptGenerator] System prompt selection failed:", error);
        toast(String(error.message || error), { severity: "error", summary: "System prompts unavailable" });
    } finally {
        pg.busy = false;
        pg.card.refresh();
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
    node._pgl?.card?.refresh();
}

function systemPromptBar(node) {
    const bar = el("div", "fbui-field");
    const label = el("span");
    const name = button("", { primary: true, onClick: () => pickSystemPrompt(node, 0) });
    name.classList.add("pgl-name");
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

// ---------------------------------------------------------------- prompt box

function promptInputLinked(node) {
    const slot = node.inputs?.findIndex((input) => input.name === "prompt_input") ?? -1;
    if (slot < 0) return false;
    try {
        if (node.graph && typeof node.isInputConnected === "function") return node.isInputConnected(slot);
    } catch {
        // Fall back to the slot's own link below.
    }
    return node.inputs[slot].link != null;
}

// The prompt box; read-only and greyed while prompt_input is connected.
function promptPanel(node, card) {
    const area = el("textarea", "fbui-text pgl-text");
    area.spellcheck = true;
    area.placeholder = "Enter prompt…";
    area.addEventListener("input", () => {
        if (!area.readOnly) card.setWidget("prompt", area.value, { settle: false });
    });
    area.addEventListener("change", () => {
        if (!area.readOnly) card.setWidget("prompt", area.value);
    });
    // Typing and selecting here must not drag the node or reach the canvas.
    area.addEventListener("pointerdown", (event) => event.stopPropagation());
    area.addEventListener("keydown", keepKeyInField);
    return {
        element: area,
        sync(values) {
            const shown = String(values.prompt ?? "");
            if (area.value !== shown && document.activeElement !== area) area.value = shown;
            const locked = promptInputLinked(node);
            area.readOnly = locked;
            area.classList.toggle("pgl-locked", locked);
            area.title = locked ? "prompt_input is connected; its text is used instead" : "";
        },
    };
}

// ---------------------------------------------------------------- chips

// A chip for a BOOLEAN widget, lit while on.
function chipPair(...chips) {
    return (node, card) => {
        const built = chips.map(([name, text, title]) => {
            const element = button(text, { grow: true, title, onClick: () => card.setWidget(name, !findWidget(node, name)?.value) });
            return { element, sync: () => element.classList.toggle("primary", Boolean(findWidget(node, name)?.value)) };
        });
        const field = el("div", "fbui-field");
        field.style.cssText = TWO;
        field.append(...built.map((item) => item.element));
        return { element: field, sync: () => built.forEach((item) => item.sync()) };
    };
}

// A model by its file name alone: no folder, no extension.
const modelLabel = (value) => String(value).split(/[\\/]/).pop().replace(/\.(gguf|safetensors)$/i, "");

// ---------------------------------------------------------------- node

function setupNode(node) {
    ensureCss();
    const pg = { busy: false };
    node._pgl = pg;
    hideWidget(findWidget(node, "system_prompt"));
    pg.card = mountCard(node, {
        minWidth: MIN_WIDTH,
        rows: [
            { group: "options", label: "Options" },
            { group: "options", widget: "model", label: "Model", kind: "select", labels: modelLabel },
            {
                group: "options",
                label: "Output",
                widgets: ["format_as_json", "enable_thinking"],
                control: chipPair(
                    ["format_as_json", "JSON", "Format the output as structured JSON with a scene breakdown"],
                    ["enable_thinking", "Thinking", "Let a model that can reason think first; its thoughts go to the thoughts output"],
                ),
            },
            {
                group: "options",
                label: "Memory",
                widgets: ["stop_server_after", "clear_vram_on_run"],
                control: chipPair(
                    ["stop_server_after", "Unload after", "Stop the llama server when the run ends"],
                    ["clear_vram_on_run", "Clear VRAM", "Free VRAM before and after the run"],
                ),
            },
            { group: "options", pair: ["seed", "control_after_generate"], label: "Seed" },
            { panel: systemPromptBar, height: ROW_HEIGHT },
            { panel: promptPanel, grow: true, height: TEXT_MIN_HEIGHT, widgets: ["prompt"] },
        ],
    });
    // The bar is a panel, so a new pick redraws the card here.
    chainCallback(findWidget(node, "system_prompt"), "callback", () => pg.card.refresh());
    helpBadge(node, GUIDE);

    // At the start of a run the backend sends the prompt_input text it received; show it in the box.
    const onPromptText = (event) => {
        if (String(event.detail?.node_id) !== String(node.id) || !event.detail.has_prompt_input) return;
        const widget = findWidget(node, "prompt");
        if (widget) widget.value = event.detail.prompt || "";
        node.serialize_widgets = true;
        pg.card.refresh();
        app.graph?.setDirtyCanvas?.(true, true);
    };
    api.addEventListener("prompt-generator-update-text", onPromptText);
    chainCallback(node, "onRemoved", () => api.removeEventListener("prompt-generator-update-text", onPromptText));

    chainCallback(node, "onConfigure", () => {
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

function migrateLegacyPromptGenOptionsWidgets(node) {
    if (!node?.widgets?.length) return false;
    const widget = (name) => node.widgets.find((item) => item.name === name);
    const mode = widget("system_prompt_mode");
    const systemPrompt = widget("system_prompt");
    const useDefault = widget("use_model_default_sampling");
    const temperature = widget("temperature");
    const topK = widget("top_k");
    const topP = widget("top_p");
    const minP = widget("min_p");
    const repeatPenalty = widget("repeat_penalty");
    const contextSize = widget("context_size");
    const showConsole = widget("show_everything_in_console");
    if (![mode, systemPrompt, useDefault, temperature, topK, topP, minP, repeatPenalty, contextSize, showConsole].every(Boolean)) {
        return false;
    }

    const modeIsValid = mode.value === "replace" || mode.value === "append";
    const looksLegacyShape = typeof systemPrompt.value === "boolean" && typeof useDefault.value === "number";
    if (modeIsValid && !looksLegacyShape) return false;

    const oldValues = {
        systemPrompt: mode.value,
        useDefault: systemPrompt.value,
        temperature: useDefault.value,
        topK: temperature.value,
        topP: topP.value,
        minP: topP.value,
        repeatPenalty: repeatPenalty.value,
        contextSize: contextSize.value,
        showConsole: showConsole.value,
    };
    mode.value = "replace";
    systemPrompt.value = typeof oldValues.systemPrompt === "string" ? oldValues.systemPrompt : "";
    useDefault.value = Boolean(oldValues.useDefault);
    temperature.value = Number(oldValues.temperature);
    topK.value = Number.isFinite(Number(oldValues.topK)) ? Math.round(Number(oldValues.topK)) : oldValues.topK;
    topP.value = Number(oldValues.topP);
    minP.value = Number(oldValues.minP);
    repeatPenalty.value = Number(oldValues.repeatPenalty);
    contextSize.value = Number.isFinite(Number(oldValues.contextSize)) ? Math.round(Number(oldValues.contextSize)) : oldValues.contextSize;
    showConsole.value = Boolean(oldValues.showConsole);
    node.serialize_widgets = true;
    app.graph.setDirtyCanvas(true, true);
    return true;
}


app.registerExtension({
    name: "comfyui-prompt-manager.generator-v1",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name === "PromptGenOptions") {
            const hideLegacyModel = (node) => {
                const model = node.widgets?.find((widget) => widget.name === "model");
                if (!model) return;
                model.hidden = true;
                model.computeSize = () => [0, -4];
                if (model.inputEl) model.inputEl.style.display = "none";
            };
            chainCallback(nodeType.prototype, "onNodeCreated", function () {
                migrateLegacyPromptGenOptionsWidgets(this);
                hideLegacyModel(this);
                this.setSize([400, 420]);
            });
            chainCallback(nodeType.prototype, "onConfigure", function () {
                migrateLegacyPromptGenOptionsWidgets(this);
                hideLegacyModel(this);
            });
            chainCallback(nodeType.prototype, "onResize", function (size) {
                size[0] = Math.max(300, size[0]);
            });
        }
        if (nodeData.name === NODE_NAME) {
            hideInputsInDef(nodeData, CARD_WIDGETS);
            chainCallback(nodeType.prototype, "onNodeCreated", function () {
                setupNode(this);
                this.setSize([420, 520]);
            });
        }
    }
});

console.log("[PromptManager] PromptGenerator (legacy) extension loaded");
