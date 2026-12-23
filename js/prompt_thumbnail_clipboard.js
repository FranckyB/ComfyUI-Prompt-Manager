export async function readClipboardImageFile() {
    if (typeof navigator.clipboard?.read !== "function") {
        throw new Error("Clipboard image access is unavailable in this browser or context.");
    }
    const items = await navigator.clipboard.read();
    for (const item of items) {
        for (const type of item.types) {
            if (!type.startsWith("image/")) continue;
            const blob = await item.getType(type);
            return new File([blob], "clipboard-image", { type: blob.type || type });
        }
    }
    return null;
}

export function resizeImageToThumbnail(file, minSize = 200) {
    return new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = (event) => {
            const img = new Image();
            img.onload = () => {
                try {
                    let width = img.width;
                    let height = img.height;
                    const minDim = Math.min(width, height);
                    if (minDim > minSize) {
                        const scale = minSize / minDim;
                        width = Math.round(width * scale);
                        height = Math.round(height * scale);
                    }
                    const canvas = document.createElement("canvas");
                    canvas.width = width;
                    canvas.height = height;
                    const ctx = canvas.getContext("2d");
                    if (!ctx) throw new Error("Canvas context unavailable");
                    ctx.drawImage(img, 0, 0, width, height);
                    resolve(canvas.toDataURL("image/jpeg", 0.85));
                } catch (error) {
                    reject(error);
                }
            };
            img.onerror = () => reject(new Error("Could not decode the image."));
            img.src = event.target.result;
        };
        reader.onerror = () => reject(reader.error || new Error("Could not read the image."));
        reader.readAsDataURL(file);
    });
}
