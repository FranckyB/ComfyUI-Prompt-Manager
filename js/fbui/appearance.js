// Solid node colours for every node of the pack that installs this, the one
// thing that makes the packs read as one family on the canvas. Nodes without
// any JS of their own get the colours too.
//
// A node follows the setting while it carries no colours or exactly one
// scheme's pair; a colour picked in ComfyUI's own colour menu is the user's
// and wins.
import { app } from "../../../scripts/app.js";
import { chainCallback } from "./dom.js";
import { BASE_T, themeNodeElement } from "./theme.js";
import { toast } from "./comfy.js";

export const NODE_COLOR_SCHEMES = [
  { name: "Midnight Harbor", colors: { title: "#1b3350", body: "#161b22" }, tokens: {} },
  { name: "Porcelain", colors: { title: "#e4e9ef", body: "#f5f7fa" }, titleInk: "#202d3b", tokens: {
    brand: "#246aa3", onBrand: "#ffffff", brandSoft: "#e0eef9", brandSoftHover: "#c8e1f4", brandInk: "#205d8e",
    lit: "#d8eafa", litInk: "#173e61", card: "#ffffff", fill: "#e9edf2", fillHover: "#dbe2ea",
    rule: "#d6dee6", switchOff: "#7a8998", ink: "#1c2936", inkSoft: "#263645", inkHover: "#101c28",
    label: "#536575", faint: "#647789", danger: "#b43731", dangerInk: "#842b27", dangerSoft: "#fbe3e1",
    warn: "#a15c0b", warnInk: "#7a480d", warnSoft: "#fff0d6", panel: "#f8fafc", plate: "#edf2f6",
    plateEdge: "#cbd5df", action: "#e7edf3", actionEdge: "#bbc9d5",
  } },
  { name: "Quiet Graphite", colors: { title: "#383c41", body: "#292d31" }, tokens: {
    brand: "#a6b6c4", onBrand: "#151a1e", brandSoft: "rgba(166,182,196,.16)", brandSoftHover: "rgba(166,182,196,.28)",
    brandInk: "#d1dce5", lit: "#46535d", litInk: "#f4f8fa", card: "#202327", fill: "#383e44", fillHover: "#484f56",
    rule: "#41474d", switchOff: "#79828a", panel: "#292e33", plate: "#30363b", plateEdge: "#515b64", action: "#343a40", actionEdge: "#58616a",
  } },
  { name: "Ember Workshop", colors: { title: "#483b34", body: "#282724" }, tokens: {
    brand: "#ef9b4c", onBrand: "#291606", brandSoft: "rgba(239,155,76,.16)", brandSoftHover: "rgba(239,155,76,.28)",
    brandInk: "#ffc78e", lit: "#59402d", litInk: "#fff0de", card: "#201f1d", fill: "#3b3935", fillHover: "#4a4640",
    rule: "#47423c", switchOff: "#817a70", ink: "#fff8f1", inkSoft: "#ede5db", label: "#c5b9ab", faint: "#ab9f92",
    panel: "#2b2926", plate: "#34312d", plateEdge: "#5b5148", action: "#39332e", actionEdge: "#695b4d",
  } },
  { name: "Twilight Garden", colors: { title: "#263d3d", body: "#192827" }, tokens: {
    brand: "#73c7ad", onBrand: "#10251e", brandSoft: "rgba(115,199,173,.16)", brandSoftHover: "rgba(115,199,173,.28)",
    brandInk: "#a9e3ce", lit: "#30564c", litInk: "#e1fff3", card: "#172320", fill: "#30423d", fillHover: "#3d554e",
    rule: "#344b43", switchOff: "#69877b", ink: "#f1fff8", inkSoft: "#dceee5", label: "#adc6b9", faint: "#91aa9d",
    panel: "#21312c", plate: "#293d35", plateEdge: "#476357", action: "#293a33", actionEdge: "#4c675a",
  } },
  { name: "Theme default", colors: null, tokens: {
    card: "var(--comfy-menu-bg, #101317)", fill: "var(--comfy-input-bg, #2b3036)",
    fillHover: "var(--comfy-menu-secondary-bg, #363c43)", panel: "var(--comfy-menu-bg, #171b20)",
    plate: "var(--comfy-menu-secondary-bg, #1d232b)", plateEdge: "var(--border-color, #323a45)",
    rule: "var(--border-color, #2a2f35)", action: "var(--comfy-menu-secondary-bg, #222222)",
    actionEdge: "var(--border-color, #444444)", ink: "var(--input-text, #f5f7f9)",
    inkSoft: "var(--fg-color, #dfe3e7)", inkHover: "var(--input-text, #ffffff)",
    label: "var(--descrip-text, #b2b9c0)", faint: "var(--descrip-text, #959ca4)",
    brandInk: "var(--input-text, #8cc4f2)", lit: "var(--comfy-input-bg, #1e3950)",
    litInk: "var(--input-text, #dbeafe)",
  } },
  // Retain old choices and their exact node colours for existing settings.
  { name: "Graphite", colors: { title: "#242424", body: "#2f2f2f" }, tokens: {} },
  { name: "Slate", colors: { title: "#1f2c38", body: "#2a3b4a" }, tokens: {} },
  { name: "Teal", colors: { title: "#14332f", body: "#1c453f" }, tokens: {} },
  { name: "Plum", colors: { title: "#2e1f38", body: "#3d2a4a" }, tokens: {} },
  { name: "Rust", colors: { title: "#3a2317", body: "#4c2f20" }, tokens: {} },
];
NODE_COLOR_SCHEMES.find((scheme) => scheme.name === "Graphite").tokens = NODE_COLOR_SCHEMES[2].tokens;
NODE_COLOR_SCHEMES.find((scheme) => scheme.name === "Teal").tokens = NODE_COLOR_SCHEMES[4].tokens;
NODE_COLOR_SCHEMES.find((scheme) => scheme.name === "Rust").tokens = NODE_COLOR_SCHEMES[3].tokens;
NODE_COLOR_SCHEMES.find((scheme) => scheme.name === "Plum").tokens = {
  ...NODE_COLOR_SCHEMES[2].tokens, brand: "#c5a1df", brandSoft: "rgba(197,161,223,.16)",
  brandSoftHover: "rgba(197,161,223,.28)", brandInk: "#e1c4f4", lit: "#4c3859",
  litInk: "#f8ecff", card: "#241d28", fill: "#3b3241", fillHover: "#4c3f54",
  panel: "#302635", plate: "#392e3e", plateEdge: "#5c4c64",
};
const NAMES = NODE_COLOR_SCHEMES.map((scheme) => scheme.name);
const norm = (value) => (typeof value === "string" ? value.trim().toLowerCase() : "");
export const resolveScheme = (name) => NODE_COLOR_SCHEMES.find((scheme) => scheme.name === (name === "FB Blue" ? "Midnight Harbor" : name)) ?? NODE_COLOR_SCHEMES[0];
export const APPEARANCE_SETTING = "FBUI.Appearance.NodeColor";
const LEGACY_SETTINGS = ["FBnodes.Appearance.NodeColor", "PromptManager.Appearance.NodeColor", "H3RefModPicker.Appearance.NodeColor"];
const SHARED = Symbol.for("fbui.appearance");
const SCHEME_TITLES = new Map(NODE_COLOR_SCHEMES.filter((scheme) => scheme.colors).map((scheme) => [scheme.colors.title, scheme.titleInk ?? "#ffffff"]));
const TITLE_CSS = [...SCHEME_TITLES].map(([color, ink]) => {
  const rgb = color.slice(1).match(/../g).map((part) => parseInt(part, 16)).join(", ");
  // Nodes 2.0 paints the title with the global Comfy theme's ink, even when
  // its background is overridden. Match the actual color, including after a
  // manual color change or collapse, rather than assuming the pack setting.
  return `:root .lg-node [data-part="node-frame"]:is([style*="background-color: rgb(${rgb})"],[style*="background-color: ${color}"]) .lg-node-header [data-part="node-title"]{color:${ink}}`;
}).join("\n");

// The classic renderer's global title ink may not contrast with our schemes.
// Marked on the node by nodeCreated (never saved).
const MARK = Symbol.for("fbui.packNode");

function followsSetting(node) {
  const color = norm(node.color);
  const bgcolor = norm(node.bgcolor);
  if (!color && !bgcolor) return true;
  return NODE_COLOR_SCHEMES.some((scheme) => scheme.colors && color === scheme.colors.title && bgcolor === scheme.colors.body);
}

function apply(node, colors) {
  // Assigning undefined (never `delete`) keeps Nodes 2.0 reactive.
  node.color = colors ? colors.title : undefined;
  node.bgcolor = colors ? colors.body : undefined;
}

function allNodes(graph, seen = new Set()) {
  if (!graph || seen.has(graph)) return [];
  seen.add(graph);
  const out = [];
  for (const node of graph._nodes ?? graph.nodes ?? []) {
    out.push(node);
    if (node.subgraph) out.push(...allNodes(node.subgraph, seen));
  }
  return out;
}

// Wrapping drawTitleText is the one place a prototype is patched directly: a
// draw method must return through the original. Shared by every pack.
function installTitleInk() {
  const proto = globalThis.LiteGraph?.LGraphNode?.prototype;
  if (typeof proto?.drawTitleText !== "function" || proto.drawTitleText[MARK]) return;
  const original = proto.drawTitleText;
  function drawTitleText(ctx, options, ...rest) {
    if (options && this?.[MARK] && SCHEME_TITLES.has(norm(this.color))) options = { ...options, default_title_color: SCHEME_TITLES.get(norm(this.color)) };
    return original.call(this, ctx, options, ...rest);
  }
  drawTitleText[MARK] = true;
  proto.drawTitleText = drawTitleText;
}

// installAppearance({ settingsPrefix: "FBnodes" }) from
// the pack's fbui_setup.js. The pack is found from this file's own URL
// (/extensions/<folder>/fbui/...), which matches the nodes' python_module
// whatever the install folder is called.
export function installAppearance({ settingsPrefix }) {
  const folder = decodeURIComponent(new URL(import.meta.url).pathname.split("/extensions/")[1]?.split("/")[0] ?? "");
  const module = `custom_nodes.${folder}`;
  const ours = (node) => node?.constructor?.nodeData?.python_module === module;
  const shared = app[SHARED] ??= { active: NAMES[0], listeners: new Set(), registered: false, initialization: null };
  const registerSetting = !shared.registered;
  shared.registered = true;
  const pack = encodeURIComponent(folder);

  function applyTokens(active) {
    const id = `fbui-appearance-${pack}`;
    let style = document.getElementById(id);
    if (!style) {
      style = document.createElement("style");
      style.id = id;
      document.head.append(style);
    }
    const tokens = { ...BASE_T, ...resolveScheme(active).tokens };
    const swatch = resolveScheme(active).colors?.body ?? "var(--bg-color, #2b3036)";
    // The Nodes 2.0 toolbar snapshots swatch colours when it mounts.
    style.textContent = `[data-fbui-pack="${pack}"]{${Object.entries(tokens).map(([key, value]) => `--fbui-${key}:${value};`).join("")}}\n${TITLE_CSS}\n[data-testid="fbBlue"]{color:${swatch}!important}`;
  }

  function updateSwatch(active) {
    const palette = app.canvas?.constructor?.node_colors;
    if (!palette) return;
    const colors = resolveScheme(active).colors;
    const swatch = palette.fbBlue ??= {};
    Object.assign(swatch, { color: colors?.title, bgcolor: colors?.body, groupcolor: colors?.title });
  }

  function setActive(value) {
    shared.active = resolveScheme(value).name;
    for (const listener of shared.listeners) listener(shared.active);
    updateSwatch(shared.active);
    app.graph?.setDirtyCanvas?.(true, true);
  }

  shared.listeners.add((active) => {
    applyTokens(active);
    for (const node of allNodes(app.graph)) if (ours(node) && followsSetting(node)) apply(node, resolveScheme(active).colors);
  });

  async function initialize() {
    const settings = app.extensionManager.setting;
    const stored = settings.get(APPEARANCE_SETTING);
    const legacy = LEGACY_SETTINGS.map((id) => settings.get(id)).find((value) => value === "FB Blue" || NAMES.includes(value));
    const active = resolveScheme(stored ?? legacy).name;
    setActive(active);
    if (stored === active) return;
    try {
      const result = await settings.set(APPEARANCE_SETTING, active);
      if (result?.status && !["saved", "unchanged"].includes(result.status)) {
        throw new Error(result.statusText || result.status);
      }
    } catch (error) {
      toast(`Could not save the shared appearance: ${String(error?.message ?? error)}`, {
        severity: "error", summary: "FB Suite Appearance",
      });
    }
  }

  app.registerExtension({
    name: `${settingsPrefix}.Appearance`,
    settings: registerSetting ? [
      {
        id: APPEARANCE_SETTING,
        category: ["FBnodes", "Appearance", "Node appearance"],
        name: "Node appearance",
        type: "combo",
        defaultValue: null,
        options: NAMES,
        tooltip: "Shared palette for FBnodes, Prompt Manager and H3 RefMod Picker. Manually coloured nodes keep their outer colours.",
        onChange(value) {
          if (value != null) setActive(value);
        },
      },
    ] : [],
    async setup() {
      shared.initialization ??= initialize();
      await shared.initialization;
      applyTokens(shared.active);
      updateSwatch(shared.active);
      installTitleInk();
    },
    nodeCreated(node) {
      if (!ours(node)) return;
      node[MARK] = true;
      if (followsSetting(node)) apply(node, resolveScheme(shared.active).colors);
      if (typeof node.addDOMWidget === "function") {
        chainCallback(node, "addDOMWidget", function (_name, _type, element) {
          themeNodeElement(this, element);
        });
      }
      // Native text boxes wear the kit's text-area colour: Classic draws the
      // widget's own textarea, Nodes 2.0 one carrying the widget's options.
      for (const widget of node.widgets ?? []) {
        themeNodeElement(node, widget.element);
        if (widget.element?.tagName !== "TEXTAREA") continue;
        widget.element.classList.add("fbui-native-text");
        widget.options = { ...widget.options, "data-fbui-text": "true", "data-fbui-pack": pack };
      }
      // Saved colours arrive after construction: a workflow saved before the
      // pack had colours, or with another scheme, follows the setting now.
      chainCallback(node, "onConfigure", function () {
        if (followsSetting(this)) apply(this, resolveScheme(shared.active).colors);
      });
    },
  });
}
