import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

const hooks = `
export async function resolve(specifier, context, next) {
  if (/\\/scripts\\/api\\.js$/.test(specifier)) {
    return { url: "data:text/javascript,export const api = globalThis.__thumbnailPickerTest.api;", shortCircuit: true };
  }
  if (/\\/scripts\\/app\\.js$/.test(specifier)) {
    return { url: "data:text/javascript,export const app = { registerExtension() {} };", shortCircuit: true };
  }
  if (context.parentURL?.endsWith("/js/prompt_browser_edit.js") && specifier === "./fbui/controls.js") {
    return { url: "data:text/javascript,export const button = (...args) => globalThis.__thumbnailPickerTest.button(...args); export const ICONS = { save: 'save' };", shortCircuit: true };
  }
  if (context.parentURL?.endsWith("/js/prompt_browser_edit.js") && specifier === "./file_browser.js") {
    return { url: "data:text/javascript,export function createFileBrowserModal(...args) { return globalThis.__thumbnailPickerTest.openBrowser(...args); }", shortCircuit: true };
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
const testEnv = globalThis.__thumbnailPickerTest = {
  api: {
    fetchApi(...args) { return testEnv.fetch(...args); },
  },
  button(text, { icon, title, onClick }) {
    const element = new Element("button");
    element.textContent = text;
    element.icon = icon;
    element.title = title || "";
    element.click = onClick;
    return element;
  },
  openBrowser(...args) {
    testEnv.browserCalls.push(args);
    testEnv.pickFile = args[1];
    testEnv.sourceFolder = args[2];
    testEnv.browserOptions = args[3];
  },
  browserCalls: [],
};

const { createPromptBrowserEditPanel } = await import("../js/prompt_browser_edit.js");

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
  testEnv.browserCalls = [];
  testEnv.pickFile = null;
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
  state.pickImage = find(panel.element, (element) => element.attributes["aria-label"] === "Choose an image from the output folder");
  state.save = find(panel.element, (element) => element.tagName === "button" && element.textContent === "Save");
  return state;
}

test("the floppy disk button opens the file browser on the output folder", async () => {
  const state = await setup();
  assert.equal(state.pickImage.parentNode.tagName, "div");
  assert.ok(state.pickImage.parentNode.children.some((element) => element.tagName === "img"));
  assert.equal(state.pickImage.style.position, "absolute");
  assert.equal(state.pickImage.style.left, "8px");
  assert.equal(state.pickImage.icon, "save");
  await state.pickImage.click();
  assert.equal(testEnv.browserCalls.length, 1);
  assert.equal(testEnv.sourceFolder, "output");
  assert.deepEqual(testEnv.browserOptions.allowedTypes, ["image"]);
  await state.save.click();
  assert.equal(state.saves.at(-1).thumbnail, null);
  assert.deepEqual(state.fetches, []);
});

test("the selected image becomes the pending thumbnail", async () => {
  const state = await setup();
  await state.pickImage.click();
  await testEnv.pickFile("/mnt/output/picked.png");
  const thumbnail = state.panel.getCurrentPromptDraft().thumbnail;
  assert.equal(thumbnail, "data:image/jpeg;base64,thumbnail");
  assert.ok(find(state.panel.element, (el) => el.tagName === "img" && el.src === thumbnail));
  const url = new URL(state.fetches[0], "http://example.test");
  assert.equal(url.pathname, "/prompt-extractor/path-browser/file");
  assert.equal(url.searchParams.get("path"), "/mnt/output/picked.png");
  await state.save.click();
  assert.equal(state.saves.at(-1).thumbnail, thumbnail);
  assert.equal(state.changes, 1);
});

test("an unavailable image preserves the draft", async () => {
  const state = await setup();
  await state.pickImage.click();
  await testEnv.pickFile("/mnt/output/first.png");
  assert.match(state.fetches[0], /first\.png/);
  testEnv.fetch = async () => ({ ok: false, status: 404 });
  await testEnv.pickFile("/mnt/output/missing.png");
  assert.match(state.messages.at(-1)[1], /404/);
  assert.equal(state.panel.getCurrentPromptDraft().thumbnail, "data:image/jpeg;base64,thumbnail");
  await state.save.click();
  assert.equal(state.saves.at(-1).thumbnail, "data:image/jpeg;base64,thumbnail");
});

test("a delayed fetch cannot overwrite another draft or a save", async () => {
  const state = await setup();
  let release;
  testEnv.fetch = () => new Promise((resolve) => { release = resolve; });
  await state.pickImage.click();
  const useImage = testEnv.pickFile("/mnt/output/picked.png");
  await state.panel.loadDraft({ category: "Test", name: "Other", text: "other" });
  release({ ok: true, blob: async () => new Blob(["image"], { type: "image/png" }) });
  await useImage;
  assert.equal(state.panel.getCurrentPromptDraft().thumbnail, null);
  assert.equal(state.messages.at(-1)[0], "Thumbnail Not Applied");

  await state.pickImage.click();
  const secondUse = testEnv.pickFile("/mnt/output/picked.png");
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
  await state.pickImage.click();
  const useImage = testEnv.pickFile("/mnt/output/picked.png");
  const generate = find(state.panel.element, (el) => el.textContent === "Generate Thumbnail");
  const generation = generate.click();
  release({ ok: true, blob: async () => new Blob(["image"], { type: "image/png" }) });
  await useImage;
  assert.equal(state.pickImage.disabled, true);
  finishGeneration("data:image/jpeg;base64,generated");
  await generation;
  assert.equal(state.pickImage.disabled, false);
  assert.equal(state.panel.getCurrentPromptDraft().thumbnail, "data:image/jpeg;base64,generated");
});

test("closing the panel while an image loads leaves the draft unchanged", async () => {
  const state = await setup();
  let release;
  testEnv.fetch = () => new Promise((resolve) => { release = resolve; });
  await state.pickImage.click();
  const useImage = testEnv.pickFile("/mnt/output/picked.png");
  state.panel.element.parentNode = null;
  release({ ok: true, blob: async () => new Blob(["image"], { type: "image/png" }) });
  await useImage;
  assert.equal(state.panel.getCurrentPromptDraft().thumbnail, null);
  assert.equal(state.messages.length, 0);
});
