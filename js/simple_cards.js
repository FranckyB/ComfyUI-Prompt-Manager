/**
 * Card faces for the Prompt Manager nodes whose face is only their own
 * settings. Each lists its rows; the stock widgets stay hidden and hold the
 * values.
 */

import { app } from "../../scripts/app.js";
import { mountCard } from "./fbui/card.js";
import { chainCallback } from "./fbui/dom.js";
import { hideInputsInDef } from "./fbui/widgets.js";

const linked = (node, name) => node.inputs?.find((input) => input.name === name)?.link != null;

const SLOT_LABELS = { model_a: "A", model_b: "B", model_c: "C", model_d: "D" };
const SLOT_TITLE = "Which model slot of the recipe to use";

const CARDS = {
    BboxConverter: {
        width: 260,
        rows: [
            { pair: ["width", "height"], label: "Size", sep: "×" },
            // Which input to convert only matters when both are connected.
            { widget: "use_bboxes", label: "Convert", offText: "layout JSON", onText: "bboxes", title: "Both inputs are connected: which one to convert", when: (_values, node) => linked(node, "layout_json") && linked(node, "bboxes") },
        ],
    },
    RecipeRelay: {
        width: 220,
        rows: [{ widget: "model_slot", label: "Model", kind: "segment", labels: SLOT_LABELS, title: SLOT_TITLE }],
    },
    RecipeRenderer: {
        width: 320,
        rows: [
            { widget: "model_slot", label: "Model", kind: "segment", labels: SLOT_LABELS, title: SLOT_TITLE },
            { widget: "clear_cache_after_render", label: "Clear cache" },
        ],
    },
};

app.registerExtension({
    name: "PromptManager.SimpleCards",
    beforeRegisterNodeDef(nodeType, nodeData) {
        const card = CARDS[nodeData.name];
        if (!card) return;
        hideInputsInDef(nodeData, card.rows.flatMap((row) => row.pair ?? [row.widget]));
        chainCallback(nodeType.prototype, "onNodeCreated", function () {
            mountCard(this, { minWidth: card.width, rows: card.rows });
            this.setSize([card.width, this.size[1]]);
        });
    },
});
