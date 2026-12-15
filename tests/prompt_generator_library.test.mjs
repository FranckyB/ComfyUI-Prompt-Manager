import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

const hooks = `
const stubs = {
  "../../scripts/app.js": 'export const app = globalThis.__pg.app;',
  "../../scripts/api.js": 'export const api = { fetchApi: (...args) => globalThis.__pg.fetch(...args) };',
  "./fbui/card.js": 'export const mountCard = (node, config) => (globalThis.__pg.cardConfig = config, { refresh() {}, setWidget() {} });',
  "./fbui/comfy.js": 'export const notifyChange = () => {}, toast = (...args) => globalThis.__pg.toasts.push(args);',
  "./fbui/controls.js": 'export const button = (...args) => globalThis.__pg.button(...args), helpBadge = () => {}, ICONS = { save:"save", close:"close", chevronLeft:"left", chevronRight:"right" };',
  "./fbui/dom.js": 'export const chainCallback = (obj, name, fn) => { const prior = obj[name]; obj[name] = function (...args) { const result = prior?.apply(this, args); fn.apply(this, args); return result; }; }, el = (...args) => globalThis.__pg.el(...args), keepKeyInField = () => {};',
  "./fbui/theme.js": 'export const FONT = "", ROW_HEIGHT = 24, T = {brand:"#4299e1"};',
  "./fbui/widgets.js": 'export const findWidget = (node, name) => node.widgets.find(w => w.name === name), hideInputsInDef = () => {}, hideWidget = () => {};',
  "./prompt_browser.js": 'export const getHideNSFW = () => globalThis.__pg.hideNSFW === true, openPromptBrowserForSave = (...args) => globalThis.__pg.save(...args), setHideNSFW = () => {}, showThumbnailBrowser = (...args) => globalThis.__pg.browse(...args);',
  "./prompt_unsaved.js": 'export const mayLeavePrompt = (...args) => globalThis.__pg.leave(...args);',
};
export async function resolve(specifier, context, next) {
  if (context.parentURL?.endsWith("/js/prompt_generator.js") && stubs[specifier]) {
    return { url: "data:text/javascript," + encodeURIComponent(stubs[specifier]), shortCircuit: true };
  }
  return next(specifier, context);
}
export async function load(url, context, next) {
  const result = await next(url, context);
  if (url.endsWith("/js/prompt_generator.js")) {
    return { ...result, format: "module", source: result.source.toString() + "\\nexport { libraryPromptBar, libraryIsDirty, browseLibraryPrompt, clearLibraryPrompt, stepLibraryPrompt, saveLibraryPrompt, textPanel, systemPromptBar, setupNode, migrateMaxLength };" };
  }
  return result;
}`;
register(`data:text/javascript,${encodeURIComponent(hooks)}`);

const ui = globalThis.__pg = { app: { registerExtension(extension) { ui.extension = extension; } }, toasts: [] };
const { libraryPromptBar, libraryIsDirty, browseLibraryPrompt, clearLibraryPrompt, stepLibraryPrompt, saveLibraryPrompt, textPanel, systemPromptBar, setupNode, migrateMaxLength } = await import("../js/prompt_generator.js");

function element(tag, cls, text) {
  const classes = new Set();
  const handlers = {};
  return {
    tag, cls, textContent: text, style: {}, children: [], attributes: {},
    classList: { add: (...names) => names.forEach((name) => classes.add(name)), toggle: (name, enabled) => enabled ? classes.add(name) : classes.delete(name), contains: (name) => classes.has(name) },
    append(...children) { this.children.push(...children); },
    setAttribute(name, value) { this.attributes[name] = value; },
    addEventListener(name, handler) { handlers[name] = handler; },
    fire(name, event = {}) { return handlers[name]?.(event); },
  };
}
ui.el = element;
ui.button = (label, options = {}) => {
  const result = element("button");
  Object.assign(result, options);
  if (options.onClick) result.addEventListener("click", options.onClick);
  return result;
};
globalThis.document = { getElementById: () => ({}), body: { append() {} }, activeElement: null };

test("engine and sampling settings show only relevant options", () => {
  const node = { inputs: [], widgets: [{ name: "system_prompt" }, { name: "text_encoder", value: "" }] };
  ui.fetch = async () => ({ ok: true, json: async () => ({}) });
  setupNode(node);
  const rows = ui.cardConfig.rows;
  const row = (name) => rows.find((entry) => entry.widget === name);
  assert.equal(row("context_size").when({ engine: "llama" }), true);
  assert.equal(row("context_size").when({ engine: "native" }), false);
  assert.equal(row("max_length").when({ engine: "native" }), true);
  assert.equal(row("gpu_device").when({ engine: "native" }), false);
  assert.equal(row("temperature").when({ use_model_default_sampling: false }), true);
  assert.equal(row("temperature").when({ use_model_default_sampling: true }), false);
  assert.deepEqual(rows.find((entry) => entry.label === "Prompt inputs").widgets, ["use_system_input", "use_user_input"]);
  for (const name of ["input_system", "input_user"]) {
    assert.equal(rows.some((entry) => entry.widget === name || entry.widgets?.includes(name)), false);
  }
});

test("enabled prompt inputs ghost their local fields", () => {
  const node = {
    inputs: [
      { name: "input_system", link: 1 },
      { name: "input_user", link: 2 },
    ],
  };
  const system = systemPromptBar(node);
  system.sync({ system_prompt: "Image / Enhance", use_system_input: true });
  assert.equal(system.element.classList.contains("pg-source-ghost"), true);
  assert.equal(system.element.children[1].disabled, true);

  const local = textPanel("prompt", "Enter prompt…")(node, { setWidget() {} });
  local.sync({ prompt: "local prompt", use_user_input: true });
  assert.equal(local.element.readOnly, true);
  assert.equal(local.element.classList.contains("pg-source-ghost"), true);
  local.sync({ prompt: "local prompt", use_user_input: false });
  assert.equal(local.element.readOnly, false);
  assert.equal(local.element.classList.contains("pg-source-ghost"), false);
});

test("saved zero max length migrates without changing explicit lengths", () => {
  const node = { widgets: [{ name: "max_length", value: 0 }] };
  migrateMaxLength(node);
  assert.equal(node.widgets[0].value, 4096);
  node.widgets[0].value = 2048;
  migrateMaxLength(node);
  assert.equal(node.widgets[0].value, 2048);
});

function setup({ text = "saved", selected = true } = {}) {
  const library = { A: { One: { prompt: "saved" }, Two: { prompt: "other" } } };
  const node = {
    properties: { pg_prompt_category: selected ? "A" : "", pg_prompt_name: selected ? "One" : "" },
    widgets: [{ name: "prompt", value: text }, { name: "system_prompt", value: "", options: { values: [] } }],
    _pg: { busy: false, library },
  };
  node._pg.card = {
    refresh() {},
    setWidget(name, value) { node.widgets.find((item) => item.name === name).value = value; },
  };
  ui.toasts = [];
  ui.hideNSFW = false;
  ui.leave = async (dirty) => { ui.dirty = dirty; return true; };
  ui.browse = async () => null;
  ui.save = async () => null;
  ui.fetch = async (url) => ({ ok: true, json: async () => url.includes("prompt-generator") ? {} : library });
  return node;
}

test("library bar matches manager placement and updates its outline while typing", () => {
  const node = setup();
  const bar = libraryPromptBar(node);
  const panel = textPanel("prompt", "Enter prompt")(node, node._pg.card);
  const [name, save, back, next, clear] = bar.element.children;
  bar.sync();
  assert.equal(name.children[0].textContent, "A : One");
  assert.deepEqual([save.icon, back.icon, next.icon, clear.icon], ["save", "left", "right", "close"]);
  assert.equal(save.classList.contains("dirty"), false);
  panel.element.value = "edited";
  panel.element.fire("input");
  assert.equal(save.classList.contains("dirty"), true);
  assert.equal(libraryIsDirty(node), true);
  panel.element.value = "saved";
  panel.element.fire("input");
  assert.equal(save.classList.contains("dirty"), false);
});

test("browser warns first; cancel and a cancelled browser preserve the draft", async () => {
  const node = setup({ text: "edited" });
  let opened = false;
  let fetches = 0;
  ui.fetch = async () => { fetches++; return { ok: true, json: async () => ({}) }; };
  ui.leave = async (dirty) => { assert.equal(dirty, true); return false; };
  ui.browse = async () => { opened = true; return null; };
  await browseLibraryPrompt(node);
  assert.equal(opened, false);
  assert.equal(fetches, 0);
  assert.equal(node.widgets[0].value, "edited");
  ui.leave = async () => true;
  await browseLibraryPrompt(node);
  assert.equal(opened, true);
  assert.equal(node.widgets[0].value, "edited");
  assert.equal(node.properties.pg_prompt_name, "One");
  assert.equal(node._pg.busy, false);
});

test("clear and step protect dirty prompts and perform action after discard", async () => {
  const node = setup({ text: "edited" });
  ui.leave = async (dirty) => { assert.equal(dirty, true); return false; };
  await clearLibraryPrompt(node);
  await stepLibraryPrompt(node, 1);
  assert.equal(node.widgets[0].value, "edited");
  ui.leave = async () => true;
  await stepLibraryPrompt(node, 1);
  assert.equal(node.widgets[0].value, "other");
  await clearLibraryPrompt(node);
  assert.equal(node.widgets[0].value, "");
  const bar = libraryPromptBar(node);
  bar.sync();
  assert.equal(bar.element.children[0].children[0].textContent, "Select a prompt");
});

test("save defaults to a copy and carries recipe metadata and NSFW category", async () => {
  const node = setup({ text: "edited" });
  node._pg.library.A.__meta__ = { nsfw: true };
  node._pg.library.A.One = { prompt: "saved", workflow_data: { version: 2 }, loras_a: [{ name: "lora" }], negative_prompt: "bad" };
  let request;
  ui.fetch = async (url, options) => {
    if (url.includes("save-prompt")) {
      request = JSON.parse(options.body);
      return { ok: true, json: async () => ({ success: true, prompts: { A: { "One copy": { prompt: "edited" } } } }) };
    }
    return { ok: true, json: async () => node._pg.library };
  };
  ui.save = async (options) => {
    assert.equal(options.initialName, "One copy");
    assert.equal(options.saveDraft.nsfw, true);
    assert.equal("loras_b" in options.saveDraft, false);
    return options.onSave({ ...options.saveDraft, category: "A", name: "One copy" });
  };
  const result = await saveLibraryPrompt(node);
  assert.equal(result.success, true);
  assert.equal(request.prompt_manager_v2, true);
  assert.equal(request.negative_prompt, "bad");
  assert.equal(request.nsfw, true);
  assert.deepEqual(request.workflow_data, { version: 2 });
  assert.equal(node.properties.pg_prompt_name, "One copy");
  assert.equal(node.widgets[0].value, "edited");
});

test("saving from warning works while action is busy and opens browser after save", async () => {
  const node = setup({ text: "edited" });
  const events = [];
  ui.leave = async (dirty, save) => {
    assert.equal(dirty, true);
    events.push("warning");
    return (await save())?.success === true;
  };
  ui.save = async () => { events.push("save"); return { success: true }; };
  ui.browse = async () => { events.push("browse"); return null; };
  await browseLibraryPrompt(node);
  assert.deepEqual(events, ["warning", "save", "browse"]);
  assert.equal(node._pg.busy, false);
});

test("saving a new draft over an existing entry retains that entry's metadata", async () => {
  const node = setup({ text: "new text", selected: false });
  node._pg.library.A.One = { prompt: "saved", loras_a: [{ name: "model" }], trigger_words: ["word"], nsfw: true };
  let request;
  ui.fetch = async (url, options) => {
    if (url.includes("save-prompt")) {
      request = JSON.parse(options.body);
      return { ok: true, json: async () => ({ success: true, prompts: { A: { One: { prompt: "new text" } } } }) };
    }
    return { ok: true, json: async () => node._pg.library };
  };
  ui.save = async (options) => options.onSave({ ...options.saveDraft, category: "A", name: "One" });
  await saveLibraryPrompt(node);
  assert.deepEqual(request.loras_a, [{ name: "model" }]);
  assert.deepEqual(request.trigger_words, ["word"]);
  assert.equal(request.nsfw, true);
});

test("save cancellation and failures do not open the browser or replace the draft", async () => {
  const node = setup({ text: "edited" });
  let opened = false;
  ui.leave = async (_dirty, save) => (await save())?.success === true;
  ui.browse = async () => { opened = true; };
  await browseLibraryPrompt(node);
  assert.equal(opened, false);
  assert.equal(node.widgets[0].value, "edited");
  ui.save = async () => { throw new Error("failed"); };
  await browseLibraryPrompt(node);
  assert.equal(opened, false);
  assert.equal(node.widgets[0].value, "edited");
  assert.equal(ui.toasts.length, 1);
  assert.equal(node._pg.busy, false);
});

test("browser opens a freshly loaded LLM category without selecting a namesake", async () => {
  const node = setup();
  const refreshed = { A: node._pg.library.A, llm: { One: { prompt: "different" } } };
  let fetches = 0;
  ui.fetch = async (url) => {
    if (!url.includes("prompt-generator")) fetches++;
    return { ok: true, json: async () => url.includes("prompt-generator") ? {} : refreshed };
  };
  ui.browse = async (browserNode, category, name, options) => {
    assert.equal(category, "llm");
    assert.equal(name, "");
    assert.equal(options.filterEmptyCategories, true);
    await options.loadPromptsFn(browserNode);
    assert.equal(browserNode.prompts, refreshed);
    assert.equal(fetches, 1);
    await options.loadPromptsFn(browserNode);
    assert.equal(fetches, 2);
    return null;
  };
  await browseLibraryPrompt(node);
  assert.equal(node.properties.pg_prompt_category, "A");
});

test("a hidden NSFW LLM category does not reveal NSFW content", async () => {
  const node = setup();
  node._pg.library.LLM = { __meta__: { nsfw: true }, One: { prompt: "hidden" } };
  ui.hideNSFW = true;
  ui.browse = async (_node, category, name) => {
    assert.equal(category, "A");
    assert.equal(name, "One");
    return null;
  };
  await browseLibraryPrompt(node);
});

test("empty LLM remains visible and the fallback preserves the selection", async () => {
  const node = setup();
  const library = node._pg.library;
  library.LLM = { __meta__: {} };
  ui.browse = async (_node, category, name, options) => {
    assert.equal(category, "LLM");
    assert.equal(name, "");
    assert.equal(options.filterEmptyCategories, false);
    return null;
  };
  await browseLibraryPrompt(node);
  delete library.LLM;
  ui.browse = async (_node, category, name, options) => {
    assert.equal(category, "A");
    assert.equal(name, "One");
    assert.equal(options.filterEmptyCategories, true);
    return null;
  };
  await browseLibraryPrompt(node);
});

test("save defaults to LLM while retaining the original prompt's copy metadata", async () => {
  const node = setup({ text: "edited" });
  node._pg.library.A.One = { prompt: "saved", thumbnail: "thumb", workflow_data: { version: 2 }, negative_prompt: "bad" };
  const refreshed = { ...node._pg.library, LLM: { One: { prompt: "different" } } };
  ui.fetch = async (url) => ({ ok: true, json: async () => url.includes("prompt-generator") ? {} : refreshed });
  ui.save = async (options) => {
    assert.equal(options.currentCategory, "LLM");
    assert.equal(options.currentPrompt, "");
    assert.equal(options.initialName, "One copy");
    assert.equal(options.saveDraft.category, "LLM");
    assert.equal(options.saveDraft.thumbnail, "thumb");
    assert.deepEqual(options.saveDraft.workflow_data, { version: 2 });
    assert.equal(options.saveDraft.negative_prompt, "bad");
    return null;
  };
  await saveLibraryPrompt(node);
  assert.equal(node.properties.pg_prompt_category, "A");
});

test("save keeps selected category and name when LLM is absent or already selected", async () => {
  const node = setup();
  ui.save = async (options) => {
    assert.equal(options.currentCategory, node.properties.pg_prompt_category);
    assert.equal(options.currentPrompt, "One");
    return null;
  };
  await saveLibraryPrompt(node);
  node._pg.library.LLM = { One: { prompt: "saved" } };
  node.properties.pg_prompt_category = "LLM";
  await saveLibraryPrompt(node);
});
