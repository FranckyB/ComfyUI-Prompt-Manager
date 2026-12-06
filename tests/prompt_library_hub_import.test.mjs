import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

const hooks = `
const stubs = {
  "../../scripts/app.js": 'export const app = {registerExtension(){}};',
  "../../scripts/api.js": 'export const api = {fetchApi: (...args) => globalThis.__hub.fetch(...args)};',
  "./ui_palette.js": 'export const PM_UI_PALETTE = {};',
  "./prompt_manager_advanced.js": 'export const showInfo = (...args) => globalThis.__hub.info(...args), showConfirm = (...args) => globalThis.__hub.confirm(...args);',
  "./prompt_browser.js": 'export const showThumbnailBrowser = () => {}, getPromptNamesForCategory = () => [];',
  "./prompt_composer.js": 'export const exportComposerJsonLibrary = () => {}, mergeComposerJsonLibrary = () => {}, openComposerJsonLibrary = () => {}, showComposerImportModeDialog = (...args) => globalThis.__hub.duplicates(...args), triggerBrowserDownload = () => {};',
  "./prompt_composer_common.js": 'export const loadComposerPrompts = () => {};',
};
export async function resolve(specifier, context, next) {
  if (context.parentURL?.endsWith("/js/prompt_library_hub.js") && stubs[specifier])
    return {url:"data:text/javascript," + encodeURIComponent(stubs[specifier]), shortCircuit:true};
  return next(specifier, context);
}
export async function load(url, context, next) {
  const result = await next(url, context);
  if (url.endsWith("/js/prompt_library_hub.js"))
    return {...result, format:"module", source:result.source.toString() + "\\nexport { importLibrary, hosts };"};
  return result;
}`;
register(`data:text/javascript,${encodeURIComponent(hooks)}`);

const ui = globalThis.__hub = {};
const { importLibrary, hosts } = await import("../js/prompt_library_hub.js");
const library = { store: "manager", title: "Saved Prompts" };

function setup({ action, confirm = true, duplicateMode = "skip_existing", data = { A: { One: { prompt: "new" } } } } = {}) {
  ui.requests = [];
  ui.confirmations = [];
  ui.infos = [];
  ui.fileOpened = false;
  ui.duplicateCount = null;
  ui.info = async (...args) => ui.infos.push(args);
  ui.confirm = async (...args) => { ui.confirmations.push(args); return confirm; };
  ui.duplicates = async ({ duplicatePromptCount }) => { ui.duplicateCount = duplicatePromptCount; return duplicateMode; };
  ui.fetch = async (url, options) => {
    ui.requests.push({ url, body: JSON.parse(options.body) });
    return { ok: true, json: async () => ({ success: true, imported_prompts: 1 }) };
  };
  hosts.manager.prompts = { A: { One: { prompt: "existing" } } };
  function element(tag) {
    return {
      tag, style: {}, children: [], classList: { add() {}, toggle() {} },
      append(...children) { this.children.push(...children); },
      appendChild(child) { this.children.push(child); return child; },
      remove() {},
      click() {
        if (tag === "input") {
          ui.fileOpened = true;
          this.files = [{ name: "import.json", text: async () => JSON.stringify(data) }];
          this.onchange();
        }
      },
    };
  }
  globalThis.document = {
    createElement: element,
    body: { appendChild(overlay) {
      const dialog = overlay.children[0];
      ui.heading = dialog.children[0].children[0].textContent;
      ui.choices = dialog.children[1].children.map((option) => ({
        label: option.children[0].textContent,
        description: option.children[1].textContent,
      }));
      queueMicrotask(() => {
        if (action === "cancel") dialog.children[2].children[0].onclick();
        else dialog.children[1].children.find((option) => option.children[0].textContent === action).onclick();
      });
    } },
  };
}

test("saved prompts offers the same three import choices and cancel does nothing", async () => {
  setup({ action: "cancel" });
  await importLibrary(library);
  assert.equal(ui.heading, "Import Saved Prompts");
  assert.deepEqual(ui.choices.map((choice) => choice.label), ["Merge a file", "Replace with a file", "Restore built-in defaults"]);
  assert.match(ui.choices[1].description, /recipes.*Composer setups.*layouts/);
  assert.equal(ui.fileOpened, false);
  assert.equal(ui.requests.length, 0);
});

test("merge asks how to handle duplicates and sends selected mode", async () => {
  setup({ action: "Merge a file", duplicateMode: "replace_existing" });
  await importLibrary(library);
  assert.equal(ui.duplicateCount, 1);
  assert.equal(ui.requests[0].url, "/prompt-manager/import-prompts");
  assert.equal(ui.requests[0].body.mode, "replace_existing");
});

test("replace warns about all shared kinds and respects cancellation", async () => {
  setup({ action: "Replace with a file", confirm: false });
  await importLibrary(library);
  assert.match(ui.confirmations[0][1], /recipes.*Composer setups.*layouts/);
  assert.equal(ui.requests.length, 0);
  setup({ action: "Replace with a file" });
  await importLibrary(library);
  assert.equal(ui.requests[0].body.mode, "replace");
});

test("restore defaults requires confirmation and uses manager endpoint", async () => {
  setup({ action: "Restore built-in defaults", confirm: false });
  await importLibrary(library);
  assert.equal(ui.requests.length, 0);
  setup({ action: "Restore built-in defaults" });
  await importLibrary(library);
  assert.equal(ui.fileOpened, false);
  assert.equal(ui.requests[0].url, "/prompt-manager/reimport-default-prompts");
});
