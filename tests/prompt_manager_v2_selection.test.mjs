import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

const hooks = `
const stubs = {
  "../../scripts/app.js": 'export const app = globalThis.__pmV2.app;',
  "../../scripts/api.js": 'export const api = { fetchApi: (...args) => globalThis.__pmV2.fetch(...args) };',
  "./fbui/card.js": 'export const mountCard = () => {};',
  "./fbui/comfy.js": 'export const notifyChange = () => {};',
  "./fbui/controls.js": 'export const button = (...args) => globalThis.__pmV2.button(...args), helpBadge = () => {}, ICONS = {}, segmented = () => {}, toggleSwitch = () => {};',
  "./fbui/dom.js": 'export const chainCallback = () => {}, el = (...args) => globalThis.__pmV2.el(...args), keepKeyInField = () => {};',
  "./fbui/modal.js": 'export const openModal = (...args) => globalThis.__pmV2.modal(...args), openMenu = (...args) => globalThis.__pmV2.menu(...args);',
  "./fbui/theme.js": 'export const FONT = "", ROW_HEIGHT = 24, T = {brand: "#4299e1"};',
  "./fbui/widgets.js": 'export const comboValues = () => {}, findWidget = (node, name) => node.widgets.find((widget) => widget.name === name), hideInputsInDef = () => {}, hideWidget = () => {};',
  "./prompt_manager_advanced.js": 'export const DEFAULT_THUMBNAIL = "", getLoraManagerPreviewTooltip = () => {}, PMA_THEME = {};',
  "./prompt_browser.js": 'export const getHideNSFW = () => false, hasComposeLikePayload = () => false, hasLayoutPayload = () => false, hasRecipeLikePayload = () => false, openPromptBrowserForSave = (...args) => globalThis.__pmV2.save(...args), setHideNSFW = () => {}, showThumbnailBrowser = (...args) => globalThis.__pmV2.browse(...args);',
  "./prompt_store_adapters.js": 'export const buildSavePromptRequestBodyForEndpoint = (endpoint, payload) => payload, isHiddenPromptEntryKey = () => false, PROMPT_ADVANCED_ENDPOINT_PREFIX = "/prompt-manager-advanced";',
};
export async function resolve(specifier, context, next) {
  if ((context.parentURL?.endsWith("/js/prompt_manager_v2.js") || context.parentURL?.endsWith("/js/prompt_unsaved.js")) && stubs[specifier]) {
    return { url: "data:text/javascript," + encodeURIComponent(stubs[specifier]), shortCircuit: true };
  }
  return next(specifier, context);
}
export async function load(url, context, next) {
  const result = await next(url, context);
  if (url.endsWith("/js/prompt_manager_v2.js")) {
    return { ...result, format: "module", source: result.source.toString() + "\\nexport { browse, step, newPrompt, savePrompt, isDirty, promptBar, textPanel };" };
  }
  return result;
}`;
register(`data:text/javascript,${encodeURIComponent(hooks)}`);

const ui = globalThis.__pmV2 = {
  app: { registerExtension() {}, ui: { settings: { getSettingValue: () => ui.warn } } },
};
const { browse, step, newPrompt, savePrompt, isDirty, promptBar, textPanel } = await import("../js/prompt_manager_v2.js");
const { buildSavePromptRequestBodyForEndpoint } = await import("../js/prompt_store_adapters.js");

function element(tag, cls, text) {
  const classes = new Set();
  const handlers = {};
  return {
    tag, cls, textContent: text, style: {}, children: [], handlers, attributes: {},
    classList: {
      add: (name) => classes.add(name),
      toggle: (name, enabled) => enabled ? classes.add(name) : classes.delete(name),
      contains: (name) => classes.has(name),
    },
    append(...children) { this.children.push(...children); },
    setAttribute(name, value) { this.attributes[name] = value; },
    focus() { ui.focused = this; },
    addEventListener(name, handler) { handlers[name] = handler; },
    fire(name, event = {}) { return handlers[name]?.(event); },
  };
}
ui.el = element;
ui.button = (label, options = {}) => {
  const result = element("button");
  result.label = label;
  Object.assign(result, options);
  if (options.onClick) result.addEventListener("click", options.onClick);
  return result;
};
globalThis.document = { getElementById: () => ({}), body: { append() {} } };

function setup({ text = "saved", state = "{}", picked = { category: "A", prompt: "One" }, choice = "Cancel", warn = true } = {}) {
  ui.warn = warn;
  ui.modalCalls = 0;
  ui.focused = null;
  ui.modal = ({ footer, onClose, closeOnBackdrop }) => {
    ui.modalCalls++;
    assert.equal(closeOnBackdrop, false);
    const dialog = { close: onClose };
    queueMicrotask(() => footer.find((item) => item.label === choice).onClick());
    return dialog;
  };
  ui.browse = async () => picked;
  ui.save = async () => null;
  ui.fetch = async () => ({ ok: true, json: async () => ({ results: {} }) });
  const node = {
    widgets: Object.entries({ category: "A", name: "One", text, state, lora_mode: "Prompt LoRAs Only" })
      .map(([name, value]) => ({ name, value })),
    prompts: { A: { One: { prompt: "saved" }, Two: { prompt: "other" } }, B: { One: { prompt: "second category" } } },
    _pm: { card: { refresh() {}, refreshByHand() {} }, available: new Map(), run: { key: "last run" } },
  };
  const value = (name) => node.widgets.find((widget) => widget.name === name).value;
  return { node, value };
}

test("dirty detection includes text, LoRA order and trigger word edits", () => {
  assert.equal(isDirty(setup().node), false);
  assert.equal(isDirty(setup({ text: "saved " }).node), true);
  assert.equal(isDirty(setup({ state: '{"order":{"a":["lora"]}}' }).node), true);
  assert.equal(isDirty(setup({ state: '{"trigger_words":{"word":{"active":false}}}' }).node), true);
});

test("selector always browses; save icon highlights edits and always saves", async () => {
  const { node } = setup({ choice: "Discard and Switch" });
  const bar = promptBar(node);
  const panel = textPanel(node);
  const [name, save] = bar.element.children;
  assert.equal(bar.element.children.length, 5);
  node.properties = {};
  let browses = 0;
  let saves = 0;
  ui.browse = async () => { browses++; return null; };
  ui.save = async () => { saves++; return null; };
  bar.sync();
  assert.equal(name.children[0].textContent, "A : One");
  assert.equal(name.title, "Click to browse Prompt Manager");
  assert.equal(save.classList.contains("dirty"), false);
  assert.equal(save.attributes["aria-label"], "Save current prompt");
  await name.fire("click");
  assert.equal(browses, 1);
  await save.fire("click");
  assert.equal(saves, 1);
  panel.element.value = "edited";
  panel.element.fire("input");
  assert.equal(save.classList.contains("dirty"), true);
  assert.match(save.title, /Unsaved changes/);
  await name.fire("click");
  assert.equal(browses, 2);
  assert.equal(saves, 1);
  await save.fire("click");
  assert.equal(saves, 2);
  panel.element.value = "saved";
  panel.element.fire("input");
  assert.equal(save.classList.contains("dirty"), false);
});

test("cleared selector shows the placeholder instead of its retained category", async () => {
  const { node } = setup();
  await newPrompt(node);
  const bar = promptBar(node);
  bar.sync();
  assert.equal(bar.element.children[0].children[0].textContent, "Select a prompt");
});

test("selector context menu only offers undo for LoRA and trigger word edits", () => {
  const { node, value } = setup({ state: '{"trigger_words":{"word":{"active":false}}}' });
  let menu;
  ui.menu = (_x, _y, items) => { menu = items; };
  const bar = promptBar(node);
  const name = bar.element.children[0];
  name.fire("contextmenu", { preventDefault() {}, stopPropagation() {}, clientX: 1, clientY: 2 });
  assert.deepEqual(menu.map((item) => item.label), ["Undo LoRA and trigger word edits"]);
  assert.equal(menu[0].disabled, false);
  menu[0].action();
  assert.equal(value("state"), "{}");
});

test("the manager request adapter retains the v2 save flag and metadata", () => {
  const body = buildSavePromptRequestBodyForEndpoint("/prompt-manager-advanced", {
    category: "A", name: "One", text: "edited", prompt_manager_v2: true,
    nsfw: true, negative_prompt: "bad", workflow_data: { version: 2 },
  });
  assert.equal(body.prompt_manager_v2, true);
  assert.equal(body.nsfw, true);
  assert.equal(body.negative_prompt, "bad");
  assert.deepEqual(body.workflow_data, { version: 2 });
});

test("reselecting unchanged text retains LoRA and trigger edits after warning", async () => {
  const { node, value } = setup({ state: '{"trigger_words":{"word":{"active":false}}}', choice: "Discard and Switch" });
  await browse(node);
  assert.equal(ui.modalCalls, 1);
  assert.notEqual(value("state"), "{}");
  assert.equal(node._pm.run.key, "last run");
});

test("cancel, discard, and disabled warnings preserve or discard changes appropriately", async () => {
  const cancelled = setup({ text: "edited", picked: { category: "B", prompt: "One" } });
  let browserOpened = false;
  ui.browse = async () => { browserOpened = true; return { category: "B", prompt: "One" }; };
  await browse(cancelled.node);
  assert.equal(ui.modalCalls, 1);
  assert.equal(browserOpened, false);
  assert.equal(cancelled.value("text"), "edited");
  assert.equal(cancelled.value("category"), "A");
  await step(cancelled.node, 1);
  assert.equal(ui.modalCalls, 2);

  const discarded = setup({ state: '{"loras":{"a":{"test":{"active":false}}}}', choice: "Discard and Switch" });
  await newPrompt(discarded.node);
  assert.equal(discarded.value("name"), "");
  assert.equal(discarded.value("state"), "{}");
  assert.equal(ui.focused.label, "Discard and Switch");
  assert.equal(ui.focused.primary, true);

  const noWarning = setup({ text: "edited", warn: false });
  await step(noWarning.node, 1);
  assert.equal(ui.modalCalls, 0);
  assert.equal(noWarning.value("name"), "Two");
});

test("cancelled save stops browser, successful save opens it with the saved selection", async () => {
  const { node, value } = setup({ text: "edited", choice: "Save", picked: { category: "A", prompt: "Two" } });
  let browserOpened = false;
  ui.browse = async (_node, category, name) => {
    browserOpened = true;
    assert.equal(category, "A");
    assert.equal(name, "Saved copy");
    return { category: "A", prompt: "Two" };
  };
  await browse(node);
  assert.equal(browserOpened, false);
  assert.equal(value("name"), "One");
  assert.equal(value("text"), "edited");

  ui.save = async () => {
    node.widgets.find((widget) => widget.name === "name").value = "Saved copy";
    return { success: true };
  };
  await browse(node);
  assert.equal(browserOpened, true);
  assert.equal(value("name"), "Two");
  assert.equal(value("text"), "other");
});

test("discard confirmation precedes browser and cancelling the browser keeps the draft", async () => {
  const { node, value } = setup({ text: "edited", state: '{"trigger_words":{"word":{"active":false}}}', choice: "Discard and Switch" });
  ui.browse = async () => {
    assert.equal(ui.modalCalls, 1);
    assert.equal(value("text"), "edited");
    return null;
  };
  await browse(node);
  assert.equal(value("text"), "edited");
  assert.notEqual(value("state"), "{}");
});

test("save defaults to a copy and carries the current draft and metadata to the request", async () => {
  const { node, value } = setup({ text: "edited", state: '{"loras":{"a":{"model":{"strength":0.5}}},"trigger_words":{"word":{"active":false}}}' });
  node.prompts.A.One = {
    prompt: "saved", thumbnail: "thumb", workflow_data: { recipe: true }, negative_prompt: "bad",
    nsfw: true, loras_a: [{ name: "model", strength: 1 }], trigger_words: ["word"],
  };
  let request;
  ui.fetch = async (_url, options) => {
    request = JSON.parse(options.body);
    return { ok: true, json: async () => ({ success: true, prompts: { A: { "One copy": { prompt: "edited" } } } }) };
  };
  ui.save = async (options) => {
    assert.equal(options.initialName, "One copy");
    assert.equal(options.saveDraft.loras_a[0].strength, 0.5);
    assert.equal(options.saveDraft.loras_a[0].clip_strength, 0.5);
    assert.equal(options.saveDraft.trigger_words[0].active, false);
    assert.equal(options.saveDraft.nsfw, true);
    return options.onSave({ ...options.saveDraft, category: "A", name: "One copy", overwrite: false });
  };
  const result = await savePrompt(node);
  assert.equal(result.success, true);
  assert.equal(request.name, "One copy");
  assert.deepEqual(request.workflow_data, { recipe: true });
  assert.equal(request.negative_prompt, "bad");
  assert.equal(request.nsfw, true);
  assert.equal(value("name"), "One copy");
  assert.equal(value("state"), "{}");
});

test("freshly reloaded changed entries and same-text different prompts honor the prior warning", async () => {
  const reloaded = setup({ text: "saved ", choice: "Discard and Switch" });
  ui.browse = async (node) => {
    node.prompts.A.One.prompt = "updated";
    return { category: "A", prompt: "One" };
  };
  await browse(reloaded.node);
  assert.equal(ui.modalCalls, 1);
  assert.equal(reloaded.value("text"), "updated");

  const sameText = setup({ text: "other", picked: { category: "A", prompt: "Two" } });
  let opened = false;
  ui.browse = async () => { opened = true; return { category: "A", prompt: "Two" }; };
  await browse(sameText.node);
  assert.equal(ui.modalCalls, 1);
  assert.equal(opened, false);
  assert.equal(sameText.value("name"), "One");
});
