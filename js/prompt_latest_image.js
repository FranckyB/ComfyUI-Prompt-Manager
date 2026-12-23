import { api } from "../../scripts/api.js";

let latestImage = null;

api.addEventListener("executed", (event) => {
    const { node, output } = event.detail || {};
    // Save Image+ emits this pair of fields for its saved and comparison images.
    if (!Array.isArray(output?.saved_images) || !Array.isArray(output?.compare_paired)) return;
    const images = output.saved_images.flat(Infinity);
    const image = images.reverse().find((item) => item?.type === "output" && typeof item.filename === "string" && item.filename);
    if (!image) return;
    const preview = image.preview?.filename ? image.preview : image;
    latestImage = {
        filename: image.filename,
        subfolder: image.subfolder || "",
        node: String(node ?? "?"),
        time: Date.now(),
        preview: {
            filename: preview.filename,
            type: preview.type || "output",
            subfolder: preview.subfolder || "",
        },
    };
});

export function getLatestSavedImage() {
    return latestImage;
}

export async function fetchSavedImage(image) {
    const params = new URLSearchParams(image.preview);
    const response = await api.fetchApi(`/view?${params}`);
    if (!response.ok) throw new Error(`Image request failed (HTTP ${response.status}).`);
    const blob = await response.blob();
    if (!blob.type.startsWith("image/")) throw new Error("The saved image preview is not a supported image.");
    return blob;
}
