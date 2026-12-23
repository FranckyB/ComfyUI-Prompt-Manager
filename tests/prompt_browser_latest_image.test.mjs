import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

const hooks = `
export async function resolve(specifier, context, next) {
  if (/\\/scripts\\/api\\.js$/.test(specifier)) {
    return { url: "data:text/javascript,export const api = globalThis.__latestImageTest.api;", shortCircuit: true };
  }
  if (/\\/scripts\\/app\\.js$/.test(specifier)) {
    return { url: "data:text/javascript,export const app = { registerExtension() {} };", shortCircuit: true };
  }
  if (context.parentURL?.endsWith("/js/prompt_browser_edit.js") && specifier === "./fbui/controls.js") {
    return { url: "data:text/javascript,export const button = (...args) => globalThis.__latestImageTest.button(...args); export const ICONS = { load: 'load' };", shortCircuit: true };
  }
  return next(specifier, context);
}`;
register(`data:text/javascript,${encodeURIComponent(hooks)}`);

class Element {
  constructor(tag) {
    this.tagName = tag;
    this.style = {};
    this.children = [];
    this.classList = { add() {}, remove() {}, toggle() {} };
    this.listeners = {};
    this.dataset = {};
    this.value = "";
    this.textContent = "";
    this.attributes = {};
  }
  appendChild(child) { child.parentNode = this; this.children.push(child); return child; }
  append(...children) { children.forEach((child) => this.appendChild(child)); }
  prepend(child) { child.parentNode = this; this.children.unshift(child); }
  addEventListener(name, callback) { this.listeners[name] = callback; }
  setAttribute(name, value) { this.attributes[name] = value; }
  focus() {}
  get isConnected() { return this === document.body || Boolean(this.parentNode?.isConnected); }
}

globalThis.document = {
  createElement: (tag) => {
    const element = new Element(tag);
    if (tag === "canvas") {
      element.getContext = () => ({ drawImage() {} });
      element.toDataURL = () => "data:image/jpeg;base64,thumbnail";
    }
    return element;
  },
  body: new Element("body"),
};
globalThis.FileReader = class {
  readAsDataURL() { this.onload({ target: { result: "data:image/png;base64,image" } }); }
};
globalThis.Image = class {
  width = 400;
  height = 300;
  set src(value) { this.onload(); }
};
const testEnv = globalThis.__latestImageTest = {
  listeners: {},
  api: {
    addEventListener(name, handler) { testEnv.listeners[name] = handler; },
    fetchApi(...args) { return testEnv.fetch(...args); },
  },
  button(text, { onClick }) {
    const element = new Element("button");
    element.textContent = text;
    element.click = onClick;
    return element;
  },
};

const { createPromptBrowserEditPanel } = await import("../js/prompt_browser_edit.js");
const { getLatestSavedImage } = await import("../js/prompt_latest_image.js");

function find(element, predicate) {
  if (predicate(element)) return element;
  for (const child of element.children) {
    const match = find(child, predicate);
    if (match) return match;
  }
  return null;
}

async function setup(options = {}) {
  const state = { messages: [], saves: [], fetches: [], changes: 0 };
  testEnv.fetch = async (url) => {
    state.fetches.push(url);
    return { ok: true, blob: async () => new Blob(["image"], { type: "image/png" }) };
  };
  const panel = createPromptBrowserEditPanel({
    node: { prompts: { Test: {} } },
    endpointPrefix: "/prompt-manager-advanced",
    showInfo: async (...args) => state.messages.push(args),
    showConfirm: async () => true,
    savePrompt: async (payload) => { state.saves.push(payload); return { success: false }; },
    ...options,
    onChange: () => state.changes++,
  });
  document.body.appendChild(panel.element);
  await panel.loadDraft({ category: "Test", name: "Draft", text: "hello" });
  state.panel = panel;
  state.useImage = find(panel.element, (element) => element.attributes["aria-label"] === "Use latest saved image from Save Image+");
  state.save = find(panel.element, (element) => element.tagName === "button" && element.textContent === "Save");
  return state;
}

function output(node, images) {
  testEnv.listeners.executed({ detail: { node, output: { saved_images: images, compare_images: [], compare_paired: [false] } } });
}

test("no saved image is explained and never affects saving", async () => {
  const state = await setup();
  await state.useImage.click();
  assert.equal(state.messages.at(-1)[0], "No Saved Image");
  await state.save.click();
  assert.equal(state.saves.at(-1).thumbnail, null);
  assert.deepEqual(state.fetches, []);
});

test("tracks the last saved output and uses a preview for unsupported formats", async () => {
  testEnv.listeners.executed({ detail: { node: 1, output: { images: [{ filename: "unrelated.png", type: "output" }] } } });
  assert.equal(getLatestSavedImage(), null);
  output("42", [
    { filename: "first.png", type: "output" },
    { filename: "last.exr", subfolder: "foo & bar", type: "output", preview: { filename: "preview.png", type: "temp", subfolder: "" } },
  ]);
  output("43", [{ filename: "temporary.png", type: "temp" }]);
  const state = await setup();
  assert.equal(state.useImage.parentNode.tagName, "div");
  assert.ok(state.useImage.parentNode.children.some((element) => element.tagName === "img"));
  assert.equal(state.useImage.style.position, "absolute");
  assert.equal(state.useImage.style.left, "8px");
  await state.save.click();
  assert.equal(state.fetches.length, 0);
  await state.useImage.click();
  const thumbnail = state.panel.getCurrentPromptDraft().thumbnail;
  assert.equal(thumbnail, "data:image/jpeg;base64,thumbnail");
  assert.ok(find(state.panel.element, (el) => el.tagName === "img" && el.src === thumbnail));
  assert.equal(find(state.panel.element, (el) => el.textContent.includes("Save Image+ #42:")), null);
  const url = new URL(state.fetches[0], "http://example.test");
  assert.equal(url.searchParams.get("filename"), "preview.png");
  assert.equal(url.searchParams.get("type"), "temp");
  await state.save.click();
  assert.equal(state.saves.at(-1).thumbnail, thumbnail);
  assert.equal(state.changes, 1);
});

test("later outputs replace the reference and unavailable images preserve the draft", async () => {
  output("7", [{ filename: "new.png", type: "output", subfolder: "out" }]);
  const state = await setup();
  await state.useImage.click();
  assert.match(state.fetches[0], /filename=new.png/);
  testEnv.fetch = async () => ({ ok: false, status: 404 });
  await state.useImage.click();
  assert.match(state.messages.at(-1)[1], /404/);
  assert.equal(state.panel.getCurrentPromptDraft().thumbnail, "data:image/jpeg;base64,thumbnail");
  await state.save.click();
  assert.equal(state.saves.at(-1).thumbnail, "data:image/jpeg;base64,thumbnail");
});

test("a delayed fetch cannot overwrite another draft or a save", async () => {
  const state = await setup();
  let release;
  testEnv.fetch = () => new Promise((resolve) => { release = resolve; });
  const useImage = state.useImage.click();
  await state.panel.loadDraft({ category: "Test", name: "Other", text: "other" });
  release({ ok: true, blob: async () => new Blob(["image"], { type: "image/png" }) });
  await useImage;
  assert.equal(state.panel.getCurrentPromptDraft().thumbnail, null);
  assert.equal(state.messages.at(-1)[0], "Thumbnail Not Applied");

  const secondUse = state.useImage.click();
  await state.save.click();
  release({ ok: true, blob: async () => new Blob(["image"], { type: "image/png" }) });
  await secondUse;
  assert.equal(state.panel.getCurrentPromptDraft().thumbnail, null);
});

test("generation prevents a pending image from replacing its thumbnail", async () => {
  let finishGeneration;
  const state = await setup({ generateThumbnail: () => new Promise((resolve) => { finishGeneration = resolve; }) });
  let release;
  testEnv.fetch = () => new Promise((resolve) => { release = resolve; });
  const useImage = state.useImage.click();
  const generate = find(state.panel.element, (el) => el.textContent === "Generate Thumbnail");
  const generation = generate.click();
  release({ ok: true, blob: async () => new Blob(["image"], { type: "image/png" }) });
  await useImage;
  assert.equal(state.useImage.disabled, true);
  finishGeneration("data:image/jpeg;base64,generated");
  await generation;
  assert.equal(state.useImage.disabled, false);
  assert.equal(state.panel.getCurrentPromptDraft().thumbnail, "data:image/jpeg;base64,generated");
});

test("closing the panel while an image loads leaves the draft unchanged", async () => {
  const state = await setup();
  let release;
  testEnv.fetch = () => new Promise((resolve) => { release = resolve; });
  const useImage = state.useImage.click();
  state.panel.element.parentNode = null;
  release({ ok: true, blob: async () => new Blob(["image"], { type: "image/png" }) });
  await useImage;
  assert.equal(state.panel.getCurrentPromptDraft().thumbnail, null);
  assert.equal(state.messages.length, 0);
});
