import { app } from "../../scripts/app.js";
import { button } from "./fbui/controls.js";
import { el } from "./fbui/dom.js";
import { openModal } from "./fbui/modal.js";

export async function mayLeavePrompt(dirty, save) {
    if (!dirty || app.ui.settings.getSettingValue("PromptManager.WarnUnsavedChanges") === false) return true;
    const choice = await new Promise((resolve) => {
        let answer = "cancel";
        const discard = button("Discard and Switch", { primary: true, onClick: () => { answer = "discard"; dialog.close(); } });
        const dialog = openModal({
            title: "Unsaved changes",
            body: el("div", "", "Save your prompt and its edits before leaving?"),
            footer: [
                button("Cancel", { onClick: () => dialog.close() }),
                button("Save", { onClick: () => { answer = "save"; dialog.close(); } }),
                discard,
            ],
            closeOnBackdrop: false,
            onClose: () => resolve(answer),
        });
        discard.focus();
    });
    if (choice === "discard") return true;
    if (choice === "save") return (await save())?.success === true;
    return false;
}
