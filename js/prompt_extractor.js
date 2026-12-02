/**
 * Prompt Extractor and Workflow Extractor: a card in the suite's look, as
 * Load Image+ (Source row with ‹ › and Browse, the preview, a frame picker
 * for videos, the picture's size). The file's metadata is read here and
 * handed to Python, which extracts from it at run time.
 */

import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { createFileBrowserModal } from "./file_browser.js";
import { mediaFileUrl, getMediaRoots, classifySelection } from "./path_browser.js";
import { mountCard } from "./fbui/card.js";
import { notifyChange } from "./fbui/comfy.js";
import { button, helpBadge, ICONS, rail } from "./fbui/controls.js";
import { chainCallback, el } from "./fbui/dom.js";
import { makeScrub } from "./fbui/scrub.js";
import { CAPTION_HEIGHT, ROW_HEIGHT } from "./fbui/theme.js";
import { comboValues, findWidget, hideInputsInDef, hideWidget } from "./fbui/widgets.js";

// Track videos that the browser cannot decode (H265/yuv444) - skip browser attempts on scrub
const _nonBrowserDecodableVideos = new Set();

function isAbsolutePath(value) {
    if (!value) return false;
    return /^([a-zA-Z]:[\\/]|\\\\|\/)/.test(value);
}

function buildPreviewUrl(filename, viewType) {
    if (isAbsolutePath(filename)) {
        return mediaFileUrl(filename);
    }

    let actualFilename = filename;
    let subfolder = "";
    if (filename.includes('/')) {
        const lastSlash = filename.lastIndexOf('/');
        subfolder = filename.substring(0, lastSlash);
        actualFilename = filename.substring(lastSlash + 1);
    }

    let url = `/view?filename=${encodeURIComponent(actualFilename)}&type=${viewType || 'input'}`;
    if (subfolder) {
        url += `&subfolder=${encodeURIComponent(subfolder)}`;
    }
    return url;
}

function resolveMediaSource(filename, sourceFolder) {
    return isAbsolutePath(filename) ? "absolute" : (sourceFolder || "input");
}

function basenameForDisplay(value) {
    const s = String(value || "");
    const normalized = s.replace(/\\/g, "/");
    const i = normalized.lastIndexOf("/");
    return i >= 0 ? normalized.substring(i + 1) : normalized;
}

function stripAnnotation(filename) {
    if (!filename) return filename;
    const match = filename.match(/^(.+)\s+\[(input|output|temp)\]$/);
    return match ? match[1] : filename;
}

/**
 * Extract metadata from PNG file
 * Reads tEXt/iTXt chunks for prompt and workflow (ComfyUI native approach)
 */
async function getPNGMetadata(file) {
    return new Promise((resolve) => {
        const reader = new FileReader();
        reader.onload = (event) => {
            const pngData = new Uint8Array(event.target.result);
            const dataView = new DataView(pngData.buffer);
            const decoder = new TextDecoder();

            // Verify PNG signature
            if (dataView.getUint32(0) !== 0x89504E47 || dataView.getUint32(4) !== 0x0D0A1A0A) {
                resolve(null);
                return;
            }

            let prompt = null;
            let workflow = null;
            let parameters = null; // A1111/Forge parameters that ComfyUI can convert to workflow
            let offset = 8; // Skip PNG signature

            // Parse PNG chunks
            while (offset < pngData.length - 12) {
                const chunkLength = dataView.getUint32(offset);
                const chunkType = String.fromCharCode(
                    pngData[offset + 4],
                    pngData[offset + 5],
                    pngData[offset + 6],
                    pngData[offset + 7]
                );

                // Check for tEXt or iTXt chunks
                if (chunkType === 'tEXt' || chunkType === 'iTXt') {
                    const chunkData = pngData.slice(offset + 8, offset + 8 + chunkLength);

                    // Find null terminator for keyword
                    let keywordEnd = 0;
                    while (keywordEnd < chunkData.length && chunkData[keywordEnd] !== 0) {
                        keywordEnd++;
                    }

                    const keyword = decoder.decode(chunkData.slice(0, keywordEnd));
                    let text = '';

                    if (chunkType === 'tEXt') {
                        text = decoder.decode(chunkData.slice(keywordEnd + 1));
                    } else if (chunkType === 'iTXt') {
                        // iTXt format: keyword\0compression\0language\0translated\0text
                        const compression = chunkData[keywordEnd + 1];
                        let textStart = keywordEnd + 2;
                        // Skip language and translated keyword (find two more nulls)
                        let nullCount = 0;
                        while (textStart < chunkData.length && nullCount < 2) {
                            if (chunkData[textStart] === 0) nullCount++;
                            textStart++;
                        }
                        text = decoder.decode(chunkData.slice(textStart));
                    }

                    // Check for ComfyUI metadata or A1111 parameters
                    if (keyword === 'prompt') {
                        try {
                            prompt = JSON.parse(text);
                        } catch (e) {
                            console.error('[PromptExtractor] Failed to parse prompt metadata:', e);
                        }
                    } else if (keyword === 'workflow') {
                        try {
                            workflow = JSON.parse(text);
                        } catch (e) {
                            console.error('[PromptExtractor] Failed to parse workflow metadata:', e);
                        }
                    } else if (keyword === 'parameters') {
                        // A1111/Forge generation parameters (ComfyUI can load workflow from this)
                        parameters = text;
                    }
                }

                // Move to next chunk (length + type + data + CRC)
                offset += 12 + chunkLength;

                // Stop if we found metadata or reached IEND
                if ((prompt && workflow) || parameters || chunkType === 'IEND') {
                    break;
                }
            }

            // Return metadata if found (including A1111 parameters)
            if (prompt || workflow || parameters) {
                const metadata = { prompt, workflow, parameters };
                
                // If we have A1111 parameters, parse them for easier access
                if (parameters && !workflow) {
                    metadata.parsed_parameters = parseA1111Parameters(parameters);
                }
                
                resolve(metadata);
            } else {
                resolve(null);
            }
        };
        reader.readAsArrayBuffer(file);
    });
}

/**
 * Parse A1111/Forge parameters format
 * Extracts prompt, negative, and LoRAs
 */
function parseA1111Parameters(parametersText) {
    if (!parametersText) return null;

    const result = {
        prompt: '',
        negative_prompt: '',
        loras: []
    };

    // Split by "Negative prompt:" to separate positive and negative
    const parts = parametersText.split(/Negative prompt:\s*/i);
    let positivePrompt = parts[0].trim();
    let remainder = parts[1] || '';

    // Extract LoRAs from positive prompt using pattern: <lora:name:strength> or <lora:name:model_strength:clip_strength>
    const loraRegex = /<lora:([^:>]+):([^:>]+)(?::([^:>]+))?>/gi;
    let loraMatch;
    const loras = [];
    
    while ((loraMatch = loraRegex.exec(positivePrompt)) !== null) {
        const loraName = loraMatch[1].trim();
        const strength1 = parseFloat(loraMatch[2]);
        const strength2 = loraMatch[3] ? parseFloat(loraMatch[3]) : strength1;
        
        loras.push({
            name: loraName,
            model_strength: strength1,
            clip_strength: strength2
        });
    }

    // Remove LoRA tags from prompt
    positivePrompt = positivePrompt.replace(loraRegex, '').trim();
    result.prompt = positivePrompt;
    result.loras = loras;

    // Extract negative prompt (before any "Steps:" line if present)
    const settingsMatch = remainder.match(/^(.*?)[\r\n]+Steps:/s);
    if (settingsMatch) {
        result.negative_prompt = settingsMatch[1].trim();
    } else {
        result.negative_prompt = remainder.trim();
    }

    // Extract model name from settings line (e.g. "Model: modelName")
    const modelMatch = parametersText.match(/\bModel:\s*([^,\n]+)/);
    if (modelMatch) {
        result.model = modelMatch[1].trim();
    }

    return result;
}

function _isLoraAvailableForSort(lora) {
    if (!lora) return true;
    if (lora.available === false) return false;
    if (lora.found === false) return false;
    return true;
}

function _sortLorasMissingLast(loras) {
    const src = Array.isArray(loras) ? [...loras] : [];
    return src.sort((a, b) => {
        const aAvailable = _isLoraAvailableForSort(a);
        const bAvailable = _isLoraAvailableForSort(b);
        if (aAvailable !== bAvailable) return aAvailable ? -1 : 1;
        return String(a?.name || "").localeCompare(String(b?.name || ""));
    });
}

function _normalizeExtractedLoraOrder(extracted) {
    if (!extracted || typeof extracted !== "object") return extracted;
    const normalized = { ...extracted };
    if (Array.isArray(normalized.loras)) {
        normalized.loras = _sortLorasMissingLast(normalized.loras);
    }
    if (Array.isArray(normalized.loras_a)) {
        normalized.loras_a = _sortLorasMissingLast(normalized.loras_a);
    }
    if (Array.isArray(normalized.loras_b)) {
        normalized.loras_b = _sortLorasMissingLast(normalized.loras_b);
    }
    return normalized;
}

function _extractorParseJsonObjectSafe(rawValue, fallback = null) {
    if (rawValue && typeof rawValue === "object") return rawValue;
    if (typeof rawValue !== "string") return fallback;
    const trimmed = rawValue.trim();
    if (!trimmed) return fallback;
    try {
        const parsed = JSON.parse(trimmed);
        return parsed && typeof parsed === "object" ? parsed : fallback;
    } catch {
        return fallback;
    }
}

function _extractorModelNameForSummary(pathLike) {
    const raw = String(pathLike || "").trim();
    if (!raw) return "";
    const parts = raw.replace(/\\/g, "/").split("/");
    const base = parts[parts.length - 1] || raw;
    return base.replace(/\.(safetensors|ckpt|pt|pth|bin|gguf|sft)$/i, "");
}

function _extractorNormalizeSummaryLoras(list) {
    if (!Array.isArray(list)) return [];
    return list
        .map((item) => {
            if (!item || typeof item !== "object") return null;
            const name = String(item.name || "").trim();
            if (!name) return null;
            const strengthRaw = Number(item.model_strength ?? item.strength ?? 1.0);
            const strength = Number.isFinite(strengthRaw) ? strengthRaw : 1.0;
            const available = item.available !== false && item.found !== false;
            return {
                name,
                strength,
                active: item.active !== false,
                available,
                found: item.found !== false,
            };
        })
        .filter(Boolean)
        .sort((a, b) => String(a.name).localeCompare(String(b.name)));
}

function _extractorSummarizeWorkflowDataDiscovery(rawWorkflowData) {
    const empty = {
        modelCount: 0,
        modelDetails: [],
        source: "RecipeExtractor",
    };

    const wf = _extractorParseJsonObjectSafe(rawWorkflowData, null);
    if (!wf || typeof wf !== "object") return empty;

    const slotOrder = ["model_a", "model_b", "model_c", "model_d"];
    const modelDetails = [];
    const models = (wf.models && typeof wf.models === "object") ? wf.models : null;

    if (models) {
        for (const slot of slotOrder) {
            const block = models[slot];
            if (!block || typeof block !== "object") continue;
            const modelName = String(block.model || "").trim();
            const loras = _extractorNormalizeSummaryLoras(block.loras);
            if (!modelName && loras.length === 0) continue;
            modelDetails.push({
                slotLabel: String(slot).replace("model_", "").toUpperCase(),
                modelDisplay: _extractorModelNameForSummary(modelName),
                family: String(block.family || "").trim(),
                loras,
            });
        }
    } else {
        const modelA = String(wf.model_a || "").trim();
        const modelB = String(wf.model_b || "").trim();
        const lorasA = _extractorNormalizeSummaryLoras(wf.loras_a);
        const lorasB = _extractorNormalizeSummaryLoras(wf.loras_b);

        if (modelA || lorasA.length > 0) {
            modelDetails.push({
                slotLabel: "A",
                modelDisplay: _extractorModelNameForSummary(modelA),
                family: "",
                loras: lorasA,
            });
        }
        if (modelB || lorasB.length > 0) {
            modelDetails.push({
                slotLabel: "B",
                modelDisplay: _extractorModelNameForSummary(modelB),
                family: "",
                loras: lorasB,
            });
        }
    }

    return {
        modelCount: modelDetails.length,
        modelDetails,
        source: String(wf._source || "RecipeExtractor"),
    };
}

function _createExtractorSummaryLoraTag(lora) {
    const tag = document.createElement("div");
    const isAvailable = lora?.available !== false && lora?.found !== false;
    const strength = Number(lora?.strength ?? 1.0);

    tag.style.cssText = `
        display:inline-flex;
        align-items:center;
        gap:6px;
        width:200px;
        height:24px;
        padding:4px 10px;
        box-sizing:border-box;
        border-radius:6px;
        border:1px solid ${isAvailable ? "rgba(71,145,220,0.85)" : "rgba(220,53,69,0.9)"};
        background:${isAvailable ? "rgba(61,134,210,0.9)" : "rgba(220,53,69,0.9)"};
        color:#fff;
        flex-shrink:0;
        font-size:14px;
    `;

    const nameSpan = document.createElement("span");
    nameSpan.textContent = String(lora?.name || "");
    nameSpan.style.cssText = "flex-grow:1; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;";
    tag.appendChild(nameSpan);

    const strengthBadge = document.createElement("span");
    strengthBadge.textContent = Number.isFinite(strength) ? strength.toFixed(2) : "1.00";
    strengthBadge.style.cssText = "font-size:12px; font-weight:600; padding:1px 6px; border-radius:999px; background:rgba(255,255,255,0.15);";
    tag.appendChild(strengthBadge);

    return tag;
}

function _showExtractorWorkflowSummaryDialog(summary) {
    return new Promise((resolve) => {
        const overlay = document.createElement("div");
        overlay.style.cssText = "position:fixed; inset:0; background:rgba(0,0,0,0.7); z-index:9999;";

        const dialog = document.createElement("div");
        dialog.style.cssText = "position:fixed; top:50%; left:50%; transform:translate(-50%, -50%); width:min(452px, 92vw); max-height:78vh; overflow:auto; background:#232930; border:1px solid #3c4b59; border-radius:10px; padding:12px; z-index:10000; box-shadow:0 8px 28px rgba(0,0,0,0.55);";

        const title = document.createElement("div");
        title.textContent = "Summary";
        title.style.cssText = "margin-bottom:8px; font-size:17px; font-weight:700; color:#e7eef6;";
        dialog.appendChild(title);

        const meta = document.createElement("div");
        meta.style.cssText = "margin-bottom:12px; color:#9eb2c6; font-size:14px; padding-bottom:10px; border-bottom:1px solid rgba(115,144,170,0.35);";
        meta.innerHTML = `<b style=\"color:#c5d8ea;\">Models found:</b> ${summary.modelCount}`;
        dialog.appendChild(meta);

        const modelsSection = document.createElement("div");
        modelsSection.style.cssText = "margin-bottom:14px;";
        modelsSection.innerHTML = `<div style=\"color:#8fb8dc; font-weight:700; margin-bottom:6px;\">Models</div>`;
        const modelsList = document.createElement("div");
        modelsList.style.cssText = "display:flex; flex-direction:column; gap:6px;";
        if (!summary.modelDetails.length) {
            const none = document.createElement("div");
            none.textContent = "No models found.";
            none.style.cssText = "color:#9aa8b7; font-size:14px;";
            modelsList.appendChild(none);
        } else {
            for (const item of summary.modelDetails) {
                const row = document.createElement("div");
                const familyText = item.family ? ` (${item.family})` : "";
                row.textContent = `${item.slotLabel}: ${item.modelDisplay || "(none)"}${familyText}`;
                row.style.cssText = "color:#d9e6f3; font-size:15px; background:rgba(37,48,60,0.55); border:1px solid rgba(96,124,150,0.35); border-radius:6px; padding:6px 8px;";
                modelsList.appendChild(row);
            }
        }
        modelsSection.appendChild(modelsList);
        dialog.appendChild(modelsSection);

        const loraDivider = document.createElement("div");
        loraDivider.style.cssText = "height:1px; background:rgba(115,144,170,0.35); margin:2px 0 12px 0;";
        dialog.appendChild(loraDivider);

        const loraSection = document.createElement("div");
        loraSection.innerHTML = `<div style=\"color:#8fb8dc; font-weight:700; margin-bottom:8px;\">LoRAs</div>`;
        if (!summary.modelDetails.some((m) => Array.isArray(m.loras) && m.loras.length > 0)) {
            const none = document.createElement("div");
            none.textContent = "No LoRAs found.";
            none.style.cssText = "color:#9aa8b7; font-size:14px; margin-bottom:8px;";
            loraSection.appendChild(none);
        } else {
            for (const item of summary.modelDetails) {
                if (!Array.isArray(item.loras) || item.loras.length === 0) continue;
                const stackCard = document.createElement("div");
                stackCard.style.cssText = "background:rgba(30,40,52,0.55); border:1px solid rgba(96,124,150,0.35); border-radius:8px; padding:6px; margin-bottom:6px;";

                const stackTitle = document.createElement("div");
                stackTitle.textContent = `Stack ${item.slotLabel}:`;
                stackTitle.style.cssText = "color:#c5d8ea; font-size:14px; margin:0 0 6px 0;";
                stackCard.appendChild(stackTitle);

                const stackTags = document.createElement("div");
                stackTags.style.cssText = "display:grid; grid-template-columns: 200px 200px; justify-content:start; gap:2px;";
                for (const lora of item.loras) {
                    stackTags.appendChild(_createExtractorSummaryLoraTag(lora));
                }
                stackCard.appendChild(stackTags);
                loraSection.appendChild(stackCard);
            }
        }
        dialog.appendChild(loraSection);

        const actions = document.createElement("div");
        actions.style.cssText = "display:flex; justify-content:flex-end; margin-top:14px;";
        const okBtn = document.createElement("button");
        okBtn.textContent = "OK";
        okBtn.style.cssText = "padding:8px 16px; background:#2f7dbf; color:#fff; border:none; border-radius:6px; cursor:pointer;";
        actions.appendChild(okBtn);
        dialog.appendChild(actions);

        const cleanup = () => {
            if (overlay.parentNode) document.body.removeChild(overlay);
            if (dialog.parentNode) document.body.removeChild(dialog);
        };

        okBtn.onclick = () => { cleanup(); resolve(true); };
        overlay.onclick = () => { cleanup(); resolve(true); };

        document.body.appendChild(overlay);
        document.body.appendChild(dialog);
        okBtn.focus();
    });
}

async function showExtractorWorkflowDiscoverySummary(node) {
    const rawCached = node?.properties?.pe_extracted_data;
    let workflowData = _extractorParseJsonObjectSafe(rawCached, null);

    if (!workflowData) {
        const imageWidget = node?.widgets?.find((w) => w.name === "image");
        const filename = String(imageWidget?.value || "").trim();
        const sourceFolder = resolveMediaSource(filename, node?._sourceFolder || "input");
        if (filename && filename !== "(none)") {
            try {
                const previewResp = await fetch(`/prompt-extractor/extract-preview?filename=${encodeURIComponent(filename)}&source=${encodeURIComponent(sourceFolder)}`);
                if (previewResp.ok) {
                    const previewData = await previewResp.json();
                    if (previewData?.extracted && typeof previewData.extracted === "object") {
                        workflowData = _normalizeExtractedLoraOrder(previewData.extracted);
                        node.properties = node.properties || {};
                        node.properties.pe_extracted_data = JSON.stringify(workflowData);
                    }
                }
            } catch (error) {
                console.warn('[PromptExtractor] Could not refresh extracted preview data:', error);
            }
        }
    }

    if (!workflowData || typeof workflowData !== "object") {
        await _showExtractorWorkflowSummaryDialog({ modelCount: 0, modelDetails: [], source: "RecipeExtractor" });
        return;
    }

    const summary = _extractorSummarizeWorkflowDataDiscovery(workflowData);
    await _showExtractorWorkflowSummaryDialog(summary);
}

/**
 * Extract metadata from JPEG/WebP file
 * Reads EXIF UserComment field (0x9286) for workflow metadata
 */
async function getJPEGMetadata(file) {
    return new Promise((resolve) => {
        const reader = new FileReader();
        reader.onload = (event) => {
            const imageData = new Uint8Array(event.target.result);
            const dataView = new DataView(imageData.buffer);
            const decoder = new TextDecoder();

            // Check for JPEG signature (0xFFD8)
            if (dataView.getUint16(0) !== 0xFFD8) {
                resolve(null);
                return;
            }

            // Search for APP1 marker (EXIF) - 0xFFE1
            let offset = 2;
            while (offset < imageData.length - 4) {
                const marker = dataView.getUint16(offset);
                const segmentLength = dataView.getUint16(offset + 2);

                if (marker === 0xFFE1) {
                    // Check for EXIF header
                    const exifHeader = String.fromCharCode(...imageData.slice(offset + 4, offset + 10));
                    if (exifHeader === 'Exif\x00\x00') {
                        // Parse TIFF header
                        const tiffOffset = offset + 10;
                        const byteOrder = dataView.getUint16(tiffOffset);
                        const littleEndian = byteOrder === 0x4949;

                        // Get IFD0 offset
                        const ifd0Offset = tiffOffset + dataView.getUint32(tiffOffset + 4, littleEndian);

                        // Search for UserComment tag (0x9286)
                        const metadata = parseIFD(imageData, ifd0Offset, tiffOffset, littleEndian, decoder);
                        if (metadata) {
                            resolve(metadata);
                            return;
                        }
                    }
                }

                // Move to next marker
                if (marker >= 0xFF00) {
                    offset += 2 + segmentLength;
                } else {
                    break;
                }
            }

            resolve(null);
        };
        reader.readAsArrayBuffer(file);
    });
}

/**
 * Parse EXIF IFD (Image File Directory) for ComfyUI metadata
 * ComfyUI stores metadata in:
 *   - 0x010e (ImageDescription): "Workflow: {json}" 
 *   - 0x010f (Make): "Prompt: {json}"
 *   - 0x9286 (UserComment): direct JSON (some tools)
 */
function parseIFD(imageData, ifdOffset, tiffOffset, littleEndian, decoder) {
    const dataView = new DataView(imageData.buffer);
    const numEntries = dataView.getUint16(ifdOffset, littleEndian);

    // Collect workflow and prompt from separate EXIF tags
    let workflow = null;
    let prompt = null;

    for (let i = 0; i < numEntries; i++) {
        const entryOffset = ifdOffset + 2 + (i * 12);
        const tag = dataView.getUint16(entryOffset, littleEndian);

        // Tags that store string data: 0x010e (ImageDescription), 0x010f (Make), 0x9286 (UserComment)
        if (tag === 0x010e || tag === 0x010f || tag === 0x9286) {
            const count = dataView.getUint32(entryOffset + 4, littleEndian);
            const valueOffset = dataView.getUint32(entryOffset + 8, littleEndian);

            // Get actual data offset (values > 4 bytes are stored at an offset)
            const dataOffset = count > 4 ? tiffOffset + valueOffset : entryOffset + 8;

            // Read the raw string data
            const rawData = imageData.slice(dataOffset, dataOffset + count);
            let text = decoder.decode(rawData);

            // Remove ASCII/UNICODE prefix and null bytes (for UserComment tag)
            text = text.replace(/^(ASCII|UNICODE)\x00*/, '').replace(/\x00/g, '').trim();

            // ComfyUI format: "Workflow: {json}" or "Prompt: {json}" with prefix
            if (text.startsWith('Workflow:')) {
                const jsonStr = text.substring('Workflow:'.length).trim();
                try { workflow = JSON.parse(jsonStr); } catch (e) {
                    console.error('[PromptExtractor] Failed to parse Workflow from EXIF:', e);
                }
            } else if (text.startsWith('Prompt:')) {
                const jsonStr = text.substring('Prompt:'.length).trim();
                try { prompt = JSON.parse(jsonStr); } catch (e) {
                    console.error('[PromptExtractor] Failed to parse Prompt from EXIF:', e);
                }
            } else {
                // Try parsing as direct JSON (UserComment from some tools)
                try {
                    const json = JSON.parse(text);
                    return json;
                } catch (e) {
                    // Not JSON, skip
                }
            }
        }

        // Check for EXIF SubIFD (tag 0x8769)
        if (tag === 0x8769) {
            const subIfdOffset = tiffOffset + dataView.getUint32(entryOffset + 8, littleEndian);
            const metadata = parseIFD(imageData, subIfdOffset, tiffOffset, littleEndian, decoder);
            if (metadata) return metadata;
        }
    }

    // Return collected workflow/prompt if found
    if (workflow || prompt) {
        return { workflow, prompt };
    }

    return null;
}

/**
 * Extract metadata from WebP file
 * WebP uses RIFF container format with EXIF data stored in an "EXIF" chunk
 */
async function getWebPMetadata(file) {
    return new Promise((resolve) => {
        const reader = new FileReader();
        reader.onload = (event) => {
            const data = new Uint8Array(event.target.result);
            const dataView = new DataView(data.buffer);
            const decoder = new TextDecoder();

            // Verify RIFF + WEBP signature
            if (data.length < 12) { resolve(null); return; }
            const riff = String.fromCharCode(data[0], data[1], data[2], data[3]);
            const webp = String.fromCharCode(data[8], data[9], data[10], data[11]);
            if (riff !== 'RIFF' || webp !== 'WEBP') {
                resolve(null);
                return;
            }

            // Walk RIFF chunks looking for EXIF chunk
            let offset = 12;
            while (offset < data.length - 8) {
                const chunkId = String.fromCharCode(data[offset], data[offset + 1], data[offset + 2], data[offset + 3]);
                const chunkSize = dataView.getUint32(offset + 4, true); // RIFF uses little-endian

                if (chunkId === 'EXIF') {
                    // EXIF chunk data starts after the chunk header (8 bytes)
                    let exifStart = offset + 8;

                    // Some WebP files include "Exif\0\0" prefix before TIFF header, some don't
                    const possibleExif = String.fromCharCode(data[exifStart], data[exifStart + 1], data[exifStart + 2], data[exifStart + 3]);
                    if (possibleExif === 'Exif') {
                        exifStart += 6; // Skip "Exif\0\0"
                    }

                    // Parse TIFF header
                    if (exifStart + 8 <= data.length) {
                        const byteOrder = dataView.getUint16(exifStart);
                        const littleEndian = byteOrder === 0x4949;

                        // Verify TIFF magic number (42)
                        const tiffMagic = dataView.getUint16(exifStart + 2, littleEndian);
                        if (tiffMagic === 42) {
                            const ifd0Offset = exifStart + dataView.getUint32(exifStart + 4, littleEndian);
                            const metadata = parseIFD(data, ifd0Offset, exifStart, littleEndian, decoder);
                            if (metadata) {
                                resolve(metadata);
                                return;
                            }
                        }
                    }
                }

                // Move to next chunk (pad to even size per RIFF spec)
                offset += 8 + chunkSize + (chunkSize % 2);
            }

            resolve(null);
        };
        reader.readAsArrayBuffer(file);
    });
}

/**
 * Extract metadata from JSON file
 */
async function getJSONMetadata(file) {
    return new Promise((resolve) => {
        const reader = new FileReader();
        reader.onload = (event) => {
            try {
                const json = JSON.parse(event.target.result);
                resolve(json);
            } catch (e) {
                console.error('[PromptExtractor] Failed to parse JSON file:', e);
                resolve(null);
            }
        };
        reader.readAsText(file);
    });
}

/**
 * Extract metadata from video file (WebM/MKV/MP4)
 * Reads container metadata directly
 */
async function getVideoMetadata(file) {
    return new Promise((resolve) => {
        const reader = new FileReader();
        reader.onload = (event) => {
            const videoData = new Uint8Array(event.target.result);
            const dataView = new DataView(videoData.buffer);
            const decoder = new TextDecoder();

            // Check for WebM/MKV (EBML/Matroska format) - magic: 0x1A45DFA3
            if (dataView.getUint32(0) === 0x1A45DFA3) {
                // Look for COMMENT tag (0x4487) which contains workflow metadata
                let offset = 4 + 8;
                while (offset < videoData.length - 16) {
                    if (dataView.getUint16(offset) === 0x4487) {
                        const name = String.fromCharCode(...videoData.slice(offset - 7, offset));
                        if (name === "COMMENT") {
                            let vint = dataView.getUint32(offset + 2);
                            let n_octets = Math.clz32(vint) + 1;
                            if (n_octets < 4) {
                                let length = (vint >> (8 * (4 - n_octets))) & ~(1 << (7 * n_octets));
                                const content = decoder.decode(videoData.slice(offset + 2 + n_octets, offset + 2 + n_octets + length));
                                try {
                                    const json = JSON.parse(content);
                                    resolve(json);
                                    return;
                                } catch (e) {
                                    console.error("[PromptExtractor] Failed to parse WebM/MKV metadata:", e);
                                }
                            }
                        }
                    }
                    offset += 1;
                }
            }
            // Check for MP4 (ISO Media format) - ftyp: 0x66747970, isom: 0x69736F6D
            else if (dataView.getUint32(4) === 0x66747970 && dataView.getUint32(8) === 0x69736F6D) {
                // Look for 'cmt' (comment) data tag in MP4
                let offset = videoData.length - 4;
                while (offset > 16) {
                    if (dataView.getUint32(offset) === 0x64617461) { // 'data' tag
                        if (dataView.getUint32(offset - 8) === 0xa9636d74) { // 'cmt' tag
                            let size = dataView.getUint32(offset - 4) - 4 * 4;
                            const content = decoder.decode(videoData.slice(offset + 12, offset + 12 + size));
                            try {
                                const json = JSON.parse(content);
                                resolve(json);
                                return;
                            } catch (e) {
                                console.error("[PromptExtractor] Failed to parse MP4 metadata:", e);
                            }
                        }
                    }
                    offset -= 1;
                }
            }

            resolve(null);
        };
        reader.readAsArrayBuffer(file);
    });
}

/**
 * Request Python to extract video metadata using ffprobe (fallback)
 */
async function extractVideoMetadataWithPython(filename, source = 'input') {
    try {
        console.log(`[PromptExtractor] Requesting Python ffprobe extraction for: ${filename}`);
        const response = await api.fetchApi("/prompt-extractor/extract-video-metadata", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ filename, source })
        });

        if (response.ok) {
            const result = await response.json();
            if (result.success && result.metadata) {
                console.log(`[PromptExtractor] Python extracted video metadata successfully for: ${filename}`);
                console.log(`[PromptExtractor] Metadata:`, result.metadata);
                return result.metadata;
            } else if (result.warning && result.error === 'ffprobe_not_found') {
                console.warn(`[PromptExtractor] WARNING: Video metadata fallback unavailable - ffprobe not found.`);
                console.warn(`[PromptExtractor] Install FFmpeg to enable metadata extraction for all video formats.`);
            } else {
                console.log(`[PromptExtractor] Python extraction returned no metadata for: ${filename}`);
            }
        } else {
            console.error(`[PromptExtractor] Python extraction failed with status: ${response.status}`);
        }
        return null;
    } catch (error) {
        console.error("[PromptExtractor] Error requesting Python video extraction:", error);
        return null;
    }
}

/**
 * Send file metadata to Python backend for caching
 */
async function cacheFileMetadata(filename, metadata) {
    try {
        const response = await api.fetchApi("/prompt-extractor/cache-file-metadata", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ filename, metadata })
        });

        if (response.ok) {
            console.log(`[PromptExtractor] Cached metadata for: ${filename}`);
        } else {
            console.error("[PromptExtractor] Failed to cache metadata:", response.status);
        }
    } catch (error) {
        console.error("[PromptExtractor] Error caching metadata:", error);
    }
}

/**
 * Send video frame to Python backend for caching
 */
async function cacheVideoFrame(filename, frameData, framePosition) {
    try {
        const response = await api.fetchApi("/prompt-extractor/cache-video-frame", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ filename, frame: frameData, frame_position: framePosition })
        });

        if (response.ok) {
            console.log(`[PromptExtractor] Cached video frame at position ${framePosition.toFixed(2)} for: ${filename}`);
        } else {
            console.error("[PromptExtractor] Failed to cache video frame:", response.status);
        }
    } catch (error) {
        console.error("[PromptExtractor] Error caching video frame:", error);
    }
}

/**
 * Create and show image preview modal
 */
function showImagePreviewModal(filename, viewType) {
    const imageUrl = buildPreviewUrl(filename, viewType);

    // Create modal overlay
    const overlay = document.createElement('div');
    overlay.style.cssText = `
        position: fixed;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        background: rgba(0, 0, 0, 0.85);
        z-index: 10000;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
    `;

    // Create header with filename and close button
    const header = document.createElement('div');
    header.style.cssText = `
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        padding: 15px 20px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        background: rgba(0, 0, 0, 0.5);
    `;

    const title = document.createElement('span');
    title.textContent = filename;
    title.style.cssText = `
        color: #fff;
        font-size: 16px;
        font-family: sans-serif;
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
        max-width: calc(100% - 50px);
    `;

    const closeBtn = document.createElement('button');
    closeBtn.textContent = 'X';
    closeBtn.style.cssText = `
        background: rgba(255, 255, 255, 0.1);
        border: none;
        color: #fff;
        font-size: 20px;
        width: 36px;
        height: 36px;
        border-radius: 50%;
        cursor: pointer;
        display: flex;
        align-items: center;
        justify-content: center;
        transition: background 0.2s;
    `;
    closeBtn.onmouseover = () => closeBtn.style.background = 'rgba(255, 255, 255, 0.2)';
    closeBtn.onmouseout = () => closeBtn.style.background = 'rgba(255, 255, 255, 0.1)';
    closeBtn.onclick = () => overlay.remove();

    header.appendChild(title);
    header.appendChild(closeBtn);

    // Create image container
    const imageContainer = document.createElement('div');
    imageContainer.style.cssText = `
        max-width: 90%;
        max-height: 80%;
        display: flex;
        align-items: center;
        justify-content: center;
    `;

    // Create image element
    const img = document.createElement('img');
    img.src = imageUrl;
    img.style.cssText = `
        max-width: 100%;
        max-height: 80vh;
        border-radius: 8px;
        box-shadow: 0 10px 40px rgba(0, 0, 0, 0.5);
    `;

    // Error handling
    img.onerror = () => {
        imageContainer.innerHTML = `
            <div style="color: #ff6666; font-family: sans-serif; text-align: center;">
                <div style="font-size: 48px; margin-bottom: 10px;">??</div>
                <div>Failed to load image</div>
                <div style="font-size: 14px; margin-top: 5px; opacity: 0.7;">${filename}</div>
            </div>
        `;
    };

    imageContainer.appendChild(img);

    // Create keyboard hint
    const hint = document.createElement('div');
    hint.textContent = 'Press ESC or click outside to close';
    hint.style.cssText = `
        position: absolute;
        bottom: 20px;
        color: rgba(255, 255, 255, 0.5);
        font-size: 14px;
        font-family: sans-serif;
    `;

    overlay.appendChild(header);
    overlay.appendChild(imageContainer);
    overlay.appendChild(hint);

    // Close on overlay click (but not image click)
    overlay.onclick = (e) => {
        if (e.target === overlay) {
            overlay.remove();
        }
    };

    // Close on ESC key
    const handleKeydown = (e) => {
        if (e.key === 'Escape') {
            overlay.remove();
            document.removeEventListener('keydown', handleKeydown);
        }
    };
    document.addEventListener('keydown', handleKeydown);

    // Add to document
    document.body.appendChild(overlay);
}

/**
 * Create and show video preview modal
 */
function showVideoPreviewModal(filename, viewType) {
    const videoUrl = buildPreviewUrl(filename, viewType);

    // Create modal overlay
    const overlay = document.createElement('div');
    overlay.style.cssText = `
        position: fixed;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        background: rgba(0, 0, 0, 0.85);
        z-index: 10000;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
    `;

    // Create header with filename and close button
    const header = document.createElement('div');
    header.style.cssText = `
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        padding: 15px 20px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        background: rgba(0, 0, 0, 0.5);
    `;

    const title = document.createElement('span');
    title.textContent = filename;
    title.style.cssText = `
        color: #fff;
        font-size: 16px;
        font-family: sans-serif;
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
        max-width: calc(100% - 50px);
    `;

    const closeBtn = document.createElement('button');
    closeBtn.textContent = 'X';
    closeBtn.style.cssText = `
        background: rgba(255, 255, 255, 0.1);
        border: none;
        color: #fff;
        font-size: 20px;
        width: 36px;
        height: 36px;
        border-radius: 50%;
        cursor: pointer;
        display: flex;
        align-items: center;
        justify-content: center;
        transition: background 0.2s;
    `;
    closeBtn.onmouseover = () => closeBtn.style.background = 'rgba(255, 255, 255, 0.2)';
    closeBtn.onmouseout = () => closeBtn.style.background = 'rgba(255, 255, 255, 0.1)';
    closeBtn.onclick = () => overlay.remove();

    header.appendChild(title);
    header.appendChild(closeBtn);

    // Create video container
    const videoContainer = document.createElement('div');
    videoContainer.style.cssText = `
        max-width: 90%;
        max-height: 80%;
        display: flex;
        align-items: center;
        justify-content: center;
    `;

    // Create video element
    const video = document.createElement('video');
    video.src = videoUrl;
    video.controls = true;
    video.autoplay = true;
    video.loop = true;
    video.style.cssText = `
        max-width: 100%;
        max-height: 80vh;
        border-radius: 8px;
        box-shadow: 0 10px 40px rgba(0, 0, 0, 0.5);
    `;

    // Error handling - browser can't decode (H265/yuv444)
    video.onerror = () => {
        // Fall back to server-extracted frame with overlay
        const frameSource = resolveMediaSource(filename, viewType || 'input');
        const frameUrl = `/prompt-extractor/video-frame?filename=${encodeURIComponent(filename)}&source=${frameSource}&position=0`;
        const fallbackImg = document.createElement('img');
        fallbackImg.style.cssText = `
            max-width: 100%; max-height: 80vh; border-radius: 8px;
            box-shadow: 0 10px 40px rgba(0, 0, 0, 0.5);
        `;
        fallbackImg.onload = () => {
            videoContainer.innerHTML = '';
            videoContainer.style.position = 'relative';
            videoContainer.appendChild(fallbackImg);
            const msgOverlay = document.createElement('div');
            msgOverlay.style.cssText = `
                position: absolute; bottom: 20px; left: 50%; transform: translateX(-50%);
                background: rgba(0, 0, 0, 0.75); color: #ccc; padding: 8px 16px;
                border-radius: 6px; font-family: sans-serif; font-size: 15px;
                pointer-events: none; white-space: nowrap;
            `;
            msgOverlay.textContent = 'H265/yuv444 \u2014 browser playback not supported';
            videoContainer.appendChild(msgOverlay);
        };
        fallbackImg.onerror = () => {
            videoContainer.innerHTML = `
                <div style="color: #aaa; font-family: sans-serif; text-align: center;">
                    <div style="font-size: 48px; margin-bottom: 10px;">\uD83C\uDFAC</div>
                    <div>This video format cannot be played in the browser</div>
                    <div style="font-size: 14px; margin-top: 5px; opacity: 0.7;">H265 or yuv444 encoded</div>
                </div>
            `;
        };
        fallbackImg.src = frameUrl;
    };

    videoContainer.appendChild(video);

    // Create keyboard hint
    const hint = document.createElement('div');
    hint.textContent = 'Press ESC or click outside to close';
    hint.style.cssText = `
        position: absolute;
        bottom: 20px;
        color: rgba(255, 255, 255, 0.5);
        font-size: 14px;
        font-family: sans-serif;
    `;

    overlay.appendChild(header);
    overlay.appendChild(videoContainer);
    overlay.appendChild(hint);

    // Close on overlay click (but not video click)
    overlay.onclick = (e) => {
        if (e.target === overlay) {
            overlay.remove();
        }
    };

    // Close on ESC key
    const handleKeydown = (e) => {
        if (e.key === 'Escape') {
            overlay.remove();
            document.removeEventListener('keydown', handleKeydown);
        }
    };
    document.addEventListener('keydown', handleKeydown);

    // Add to document
    document.body.appendChild(overlay);

    // Focus video for keyboard controls
    video.focus();
}

// ---------------------------------------------------------------- files

const VIDEO_EXTENSIONS = ["mp4", "webm", "mov", "avi", "mkv", "m4v", "wmv"];
const IMAGE_EXTENSIONS = ["png", "jpg", "jpeg", "webp", "gif", "bmp"];
const extensionOf = (filename) => String(filename || "").split(".").pop().toLowerCase();

function isVideoFile(filename) {
    return !!filename && VIDEO_EXTENSIONS.includes(extensionOf(filename));
}

const NODE_TYPES = ["PromptExtractor", "RecipeExtractor"];
const MIN_WIDTH = 320;
const STAGE_MIN_HEIGHT = 200;
const FRAME_PANEL_HEIGHT = ROW_HEIGHT + 6 + ROW_HEIGHT;
const PREVIEW_FRAME_SIZE = 512;

const GUIDE = [
    "Pick an image, video or workflow .json with the Source list, ‹ › (or ←/→ while hovering), Browse, or drop a file on the node.",
    "Info shows what the file's workflow holds; it lights when one was found.",
    "Videos: play, drag the rail or set the frame the node outputs.",
    "With a video connected, the node reads that video instead.",
];

const imageValue = (node) => stripAnnotation(findWidget(node, "image")?.value ?? "(none)");
const sourceFolder = (node) => findWidget(node, "source_folder")?.value || "input";
const videoLinked = (node) => (node.inputs || []).some((input) => input?.name === "video" && input.link != null);
const hasFile = (node) => { const value = imageValue(node); return !!value && value !== "(none)"; };

// ---------------------------------------------------------------- the file list

// The Source list holds the browsed folder's files, else the source folder's.
async function refreshFileList(node, preferred = imageValue(node)) {
    const widget = findWidget(node, "image");
    if (!widget) return;
    let files = null;
    const browsePath = node.properties?._browsePath;
    try {
        if (browsePath) {
            const roots = await getMediaRoots();
            const response = await api.fetchApi(`/prompt-extractor/path-browser/list?path=${encodeURIComponent(browsePath)}&kind=media`);
            if (response.ok) {
                const data = await response.json();
                files = [];
                for (const entry of Array.isArray(data?.files) ? data.files : []) {
                    const absPath = typeof entry === "string" ? entry : entry?.path;
                    if (!absPath) continue;
                    const value = classifySelection(absPath, roots)?.value || String(absPath);
                    if (!files.includes(value)) files.push(value);
                }
            }
        }
        if (!files) {
            const response = await api.fetchApi(`/prompt-extractor/list-files?source=${encodeURIComponent(sourceFolder(node))}`);
            if (!response.ok) return;
            const data = await response.json();
            files = Array.isArray(data?.files) ? data.files : [];
        }
    } catch (error) {
        console.warn("[PromptExtractor] Could not list files:", error);
        return;
    }
    // A file picked elsewhere (an absolute path) stays listed.
    const keep = preferred && preferred !== "(none)" && !files.includes(preferred) ? [preferred] : [];
    widget.options.values = ["(none)", ...keep, ...files];
    node._pe.card.refresh();
}

function pickFile(node, value) {
    node._pe.card.setWidget("image", value);
}

function stepFile(node, delta) {
    if (videoLinked(node)) return false;
    const values = comboValues(findWidget(node, "image")).map(stripAnnotation).filter((value) => value && value !== "(none)");
    if (values.length < 1) return false;
    const index = values.indexOf(imageValue(node));
    const next = index < 0 ? (delta > 0 ? 0 : values.length - 1) : (index + delta + values.length) % values.length;
    if (values[next] === imageValue(node)) return false;
    pickFile(node, values[next]);
    return true;
}

async function browse(node) {
    if (videoLinked(node)) return;
    const roots = await getMediaRoots();
    const source = sourceFolder(node);
    const current = imageValue(node);
    let selectedAbsPath = "";
    if (current && current !== "(none)") {
        if (isAbsolutePath(current)) selectedAbsPath = current;
        else {
            const root = source === "output" ? roots.output : roots.input;
            if (root) selectedAbsPath = `${String(root).replace(/[\\/]+$/, "")}/${String(current).replace(/^[\\/]+/, "")}`;
        }
    }
    if (!selectedAbsPath) selectedAbsPath = node.properties?._browseSelectedAbsPath || "";
    const initialPath = node.properties?._browsePath || (source === "output" ? roots.output : roots.input);
    await createFileBrowserModal(current, (selected, meta) => {
        node.properties ??= {};
        if (meta?.absPath) {
            node.properties._browsePath = meta.dir || "";
            node.properties._browseSelectedAbsPath = meta.absPath;
            const picked = classifySelection(meta.absPath, meta.roots);
            if (picked.sourceFolder) findWidget(node, "source_folder").value = picked.sourceFolder;
            refreshFileList(node, picked.value).then(() => pickFile(node, picked.value));
        } else {
            node.properties._browseSelectedAbsPath = "";
            refreshFileList(node, selected).then(() => pickFile(node, selected));
        }
    }, source, { navKind: "all", allowedTypes: ["image", "video", "json"], initialPath, selectedAbsPath });
}

// --- Arrow-key media navigation (Left/Right steps files while hovering a node) ---
let _peHoveredNode = null;
let _peKeyListenerInstalled = false;

function installArrowKeyNavigation() {
    if (_peKeyListenerInstalled) return;
    _peKeyListenerInstalled = true;
    window.addEventListener("keydown", (event) => {
        if (event.defaultPrevented || (event.key !== "ArrowLeft" && event.key !== "ArrowRight")) return;
        if (event.ctrlKey || event.altKey || event.metaKey || event.shiftKey) return;
        const tag = String(event.target?.tagName || "").toUpperCase();
        if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || event.target?.isContentEditable) return;
        const node = _peHoveredNode;
        if (!node?.graph || node.flags?.collapsed) return;
        if (!stepFile(node, event.key === "ArrowRight" ? 1 : -1)) return;
        event.preventDefault();
        event.stopPropagation();
    }, true);
}

// ---------------------------------------------------------------- the preview

// Show a picture on the stage; a newer request wins over a slower older one.
function showPicture(node, src, filename, framePosition = null) {
    const pe = node._pe;
    const ticket = ++pe.ticket;
    const img = new Image();
    img.onload = () => {
        if (ticket !== pe.ticket) return;
        pe.preview = { src, width: img.naturalWidth, height: img.naturalHeight };
        pe.note = "";
        node._loadedImageFilename = filename;
        node._loadedFramePosition = framePosition;
        pe.card.refresh();
    };
    img.onerror = () => {
        if (ticket === pe.ticket) showNote(node, "Could not show this file");
    };
    img.src = src;
}

function showNote(node, note) {
    const pe = node._pe;
    pe.ticket++;
    pe.preview = null;
    pe.note = note;
    node._loadedImageFilename = null;
    node._loadedFramePosition = null;
    pe.card.refresh();
}

// { frames, fps } of a video, or null when the backend cannot read it.
const videoInfos = new Map();
function videoInfo(filename, source) {
    const key = `${source}|${filename}`;
    if (!videoInfos.has(key)) {
        const params = new URLSearchParams({ filename, source: resolveMediaSource(filename, source) });
        videoInfos.set(key, api.fetchApi(`/prompt-extractor/video-info?${params}`)
            .then((response) => (response.ok ? response.json() : null))
            .then((info) => (info?.frames > 0 ? { frames: info.frames, fps: info.fps } : null))
            .catch(() => null));
    }
    return videoInfos.get(key);
}

function frameUrl(filename, position, source, size = 0) {
    const params = new URLSearchParams({ filename, source: resolveMediaSource(filename, source), position: String(position) });
    if (size) params.set("size", String(size));
    return api.apiURL(`/prompt-extractor/video-frame?${params}`);
}

// Reduced frames while playing or scrubbing: one fetch in flight, the latest
// position wins; the full frame follows when the playhead settles.
function pumpFrame(node, position) {
    const pe = node._pe;
    pe.wantedFrame = position;
    pe.pumping ??= (async () => {
        while (pe.wantedFrame !== null) {
            const at = pe.wantedFrame;
            pe.wantedFrame = null;
            const src = frameUrl(imageValue(node), at, sourceFolder(node), PREVIEW_FRAME_SIZE);
            const loaded = await new Promise((resolve) => {
                const img = new Image();
                img.onload = () => resolve(true);
                img.onerror = () => resolve(false);
                img.src = src;
            });
            if (loaded && pe.preview) {
                pe.preview = { ...pe.preview, src };
                pe.card.refresh();
            }
        }
        pe.pumping = null;
    })();
    return pe.pumping;
}

/**
 * Extract metadata and update the Info state (without affecting display)
 */
async function extractAndUpdateMetadata(node, filename) {
    const setWorkflow = (found) => {
        node.hasWorkflow = found;
        node._pe.card.refresh();
    };
    if (!filename || filename === "(none)") return setWorkflow(false);

    try {
        const ext = extensionOf(filename);
        const viewType = node._sourceFolder || 'input';
        const fileUrl = buildPreviewUrl(filename, viewType);

        // Fetch the file to extract metadata
        const response = await fetch(fileUrl);
        if (!response.ok) {
            console.warn(`[PromptExtractor] Failed to fetch file for metadata: ${filename}`);
            return setWorkflow(false);
        }

        const fileBlob = await response.blob();
        let metadata = null;

        if (ext === 'png') {
            metadata = await getPNGMetadata(fileBlob);
        } else if (ext === 'webp') {
            metadata = await getWebPMetadata(fileBlob);
        } else if (['jpg', 'jpeg'].includes(ext)) {
            metadata = await getJPEGMetadata(fileBlob);
        } else if (ext === 'json') {
            metadata = await getJSONMetadata(fileBlob);
        } else if (VIDEO_EXTENSIONS.includes(ext)) {
            metadata = await getVideoMetadata(fileBlob);
            // If JavaScript parser failed, ask Python to try with ffprobe
            if (metadata === null) metadata = await extractVideoMetadataWithPython(filename, resolveMediaSource(filename, viewType));
        }

        // Cache metadata (or lack thereof) for the Python backend
        await cacheFileMetadata(filename, metadata);

        if (ext === 'json') {
            setWorkflow(!!(metadata && (metadata.workflow || (metadata.nodes && metadata.links))));
        } else {
            // ComfyUI workflow or A1111 parameters
            setWorkflow(!!(metadata && (metadata.workflow || metadata.parameters)));
        }

        // Extract full preview data for RecipeBuilder's "Update Recipe" button.
        // Runs the Python parse+build pipeline on the cached metadata so WB can
        // pull it without executing PromptExtractor (live-menu pattern).
        if (node.hasWorkflow) {
            try {
                const sourceFolder = resolveMediaSource(filename, node._sourceFolder || 'input');
                const previewResp = await fetch(
                    `/prompt-extractor/extract-preview?filename=${encodeURIComponent(filename)}&source=${encodeURIComponent(sourceFolder)}`
                );
                if (previewResp.ok) {
                    const previewData = await previewResp.json();
                    if (previewData.extracted) {
                        const normalizedExtracted = _normalizeExtractedLoraOrder(previewData.extracted);
                        node.properties = node.properties || {};
                        node.properties.pe_extracted_data = JSON.stringify(normalizedExtracted);
                    }
                }
            } catch (previewErr) {
                console.warn('[PromptExtractor] Could not cache preview data:', previewErr);
            }
        }
    } catch (error) {
        console.error("[PromptExtractor] Error extracting metadata:", error);
        setWorkflow(false);
    }
}

/**
 * Show the selected file: a picture, a video frame, or a note for a workflow .json
 */
async function loadAndDisplayImage(node, filename) {
    if (!filename || filename === "(none)") return showNote(node, "Browse, drop or pick a file with a workflow");
    const ext = extensionOf(filename);
    if (VIDEO_EXTENSIONS.includes(ext)) return loadVideoFrame(node, filename);
    if (ext === "json") {
        node._loadedImageFilename = filename;
        return showNote(node, "Workflow file (.json)");
    }
    if (!IMAGE_EXTENSIONS.includes(ext)) return showNote(node, "No preview for this file");
    showPicture(node, `${buildPreviewUrl(filename, node._sourceFolder || "input")}&${Date.now()}`, filename);
}

/**
 * Load a video frame from the server-side PyAV endpoint (for H265/yuv444 videos).
 */
function loadVideoFrameFromServer(node, filename, framePosition, viewType) {
    const img = new Image();
    img.onload = () => {
        // Cache as base64 for Python backend
        const canvas = document.createElement('canvas');
        canvas.width = img.naturalWidth;
        canvas.height = img.naturalHeight;
        canvas.getContext('2d').drawImage(img, 0, 0);
        const frameData = canvas.toDataURL('image/png');
        cacheVideoFrame(filename, frameData, framePosition);
        showPicture(node, frameData, filename, framePosition);
    };
    img.onerror = () => {
        console.error(`[PromptExtractor] Server-side frame extraction failed for: ${filename}`);
        showNote(node, "Could not read this video");
    };
    img.src = frameUrl(filename, framePosition, viewType);
}

/**
 * Show the video's frame at frame_position and hand it to Python for the run
 */
async function loadVideoFrame(node, filename) {
    const framePosition = Number(findWidget(node, "frame_position")?.value) || 0;
    const viewType = node._sourceFolder || 'input';

    // A video the browser cannot decode goes straight to the server
    if (_nonBrowserDecodableVideos.has(filename)) {
        loadVideoFrameFromServer(node, filename, framePosition, viewType);
        return;
    }

    const video = document.createElement('video');
    video.crossOrigin = 'anonymous';
    video.preload = 'auto';
    video.muted = true;
    video.playsInline = true;
    video.style.cssText = 'position:fixed;top:-9999px;left:-9999px;width:1px;height:1px;opacity:0;pointer-events:none;';

    const cleanupVideo = () => {
        video.onloadedmetadata = null;
        video.onseeked = null;
        video.onerror = null;
        try { video.src = ''; video.load(); } catch (e) { /* ignore */ }
        video.remove();
    };

    video.onloadedmetadata = () => {
        // 0.0 = start, 1.0 = end
        video.currentTime = framePosition * Math.max(0, video.duration - 0.1);
    };

    video.onseeked = () => {
        const canvas = document.createElement('canvas');
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
        canvas.getContext('2d').drawImage(video, 0, 0, canvas.width, canvas.height);
        const frameData = canvas.toDataURL('image/png');
        // Cache frame as base64 for Python backend
        cacheVideoFrame(filename, frameData, framePosition);
        showPicture(node, frameData, filename, framePosition);
        cleanupVideo();
    };

    video.onerror = () => {
        // Remember this video can't be decoded by the browser - skip it on future scrubs
        _nonBrowserDecodableVideos.add(filename);
        cleanupVideo();
        loadVideoFrameFromServer(node, filename, framePosition, viewType);
    };

    // Append to DOM (some browsers require this for decoding) and load
    document.body.appendChild(video);
    video.src = buildPreviewUrl(filename, viewType) + `&${Date.now()}`;
}

// A new file: the frame picker starts over, the preview and Info follow.
function fileChanged(node) {
    const pe = node._pe;
    const filename = imageValue(node);
    pe.stopPlayback?.();
    pe.video = null;
    pe.wantedFrame = null;
    if (isVideoFile(filename)) {
        findWidget(node, "frame_position").value = 0;
        const source = sourceFolder(node);
        videoInfo(filename, source).then((info) => {
            if (imageValue(node) !== filename) return;
            pe.video = info;
            pe.card.refresh();
        });
    }
    loadAndDisplayImage(node, filename);
    extractAndUpdateMetadata(node, filename);
    pe.card.refresh();
}

// ---------------------------------------------------------------- card panels

function stagePanel(node) {
    const pe = node._pe;
    const stage = el("div", "fbui-stage");
    const img = el("img", "fbui-fit");
    img.draggable = false;
    const empty = el("div", "fbui-stage-empty");
    const tools = el("div", "fbui-stage-tools");
    const info = button("Info", { small: true, onClick: () => showExtractorWorkflowDiscoverySummary(node) });
    const large = button("", { icon: ICONS.open, small: true, title: "Open a large preview", onClick: () => {
        const filename = imageValue(node);
        if (isVideoFile(filename)) showVideoPreviewModal(filename, node._sourceFolder || "input");
        else showImagePreviewModal(filename, node._sourceFolder || "input");
    } });
    tools.append(info, large);
    stage.append(img, empty, tools);
    // A click on the preview opens the browser, as on Load Image+.
    stage.addEventListener("click", (event) => {
        if (!event.target.closest("button")) browse(node);
    });
    stage.addEventListener("pointerenter", () => { _peHoveredNode = node; });
    stage.addEventListener("pointerleave", () => { if (_peHoveredNode === node) _peHoveredNode = null; });
    return {
        element: stage,
        sync() {
            const linked = videoLinked(node);
            const preview = !linked && pe.preview;
            img.hidden = !preview;
            if (preview && img.getAttribute("src") !== preview.src) img.src = preview.src;
            empty.hidden = !!preview;
            empty.textContent = linked ? "Reads the connected video" : pe.note;
            stage.style.cursor = linked ? "" : "pointer";
            info.hidden = linked || !hasFile(node);
            info.disabled = !node.hasWorkflow;
            info.classList.toggle("on", !!node.hasWorkflow);
            info.title = node.hasWorkflow ? "What this file's workflow holds" : "No workflow found in this file";
            large.hidden = linked || !preview;
        },
    };
}

// Frame picker for videos, as Load Image+'s: play, a rail with a playhead and
// a FRAME number box with the time. With the frame count known, frame n is
// stored as n / frames; otherwise the rail sets the 0..1 position itself.
function framePanel(node) {
    const pe = node._pe;
    const frames = () => (pe.video?.frames > 1 ? pe.video.frames : 0);
    const position = () => Number(findWidget(node, "frame_position")?.value) || 0;
    const settle = () => {
        if (isVideoFile(imageValue(node))) loadVideoFrame(node, imageValue(node));
        notifyChange();
    };
    const setPosition = (value, settled) => {
        stop();
        findWidget(node, "frame_position").value = Math.max(0, Math.min(1, value));
        if (settled) settle();
        else pumpFrame(node, position());
        pe.card.refresh();
        node.setDirtyCanvas(true, true);
    };
    const toFrame = (count, fraction) => Math.min(count - 1, Math.max(0, Math.round(fraction * (count - 1))));

    // Each tick awaits a frame, so a pause usually lands mid-fetch; the
    // session counter lets that tick die instead of rescheduling.
    const playback = { session: 0, playing: false, timer: 0 };
    const stop = () => {
        if (!playback.playing) return;
        playback.playing = false;
        playback.session++;
        clearTimeout(playback.timer);
        play.innerHTML = ICONS.play;
        settle();
    };
    const start = () => {
        const count = frames();
        if (!count || playback.playing) return;
        let next = Math.min(count - 1, Math.round(position() * count));
        // From the start when parked on the last frame.
        if (next >= count - 1) next = 0;
        playback.playing = true;
        play.innerHTML = ICONS.pause;
        const session = ++playback.session;
        const interval = 1000 / (Number(pe.video.fps) || 30);
        const tick = async () => {
            if (playback.session !== session) return;
            const started = performance.now();
            findWidget(node, "frame_position").value = next / count;
            pe.card.refresh();
            await pumpFrame(node, next / count);
            if (playback.session !== session) return;
            if (next >= count - 1) return stop();
            next++;
            playback.timer = setTimeout(tick, Math.max(0, interval - (performance.now() - started)));
        };
        tick();
    };
    const play = button("", { icon: ICONS.play, title: "Play the video on the node; pause keeps the frame shown", onClick: () => (playback.playing ? stop() : start()) });
    pe.stopPlayback = () => {
        if (!playback.playing) return;
        playback.playing = false;
        playback.session++;
        clearTimeout(playback.timer);
        play.innerHTML = ICONS.play;
    };

    const panel = el("div");
    panel.style.cssText = "display:flex;flex-direction:column;gap:6px;height:100%;justify-content:center";
    const track = rail({
        title: "Press or drag to pick the frame the node reads.",
        onSeek: (fraction, settled) => {
            const count = frames();
            setPosition(count ? toFrame(count, fraction) / count : fraction, settled);
        },
    });
    const transport = el("div", "fbui-field");
    transport.style.flex = "none";
    transport.style.height = `${ROW_HEIGHT}px`;
    transport.append(play, track.root);
    track.root.style.flex = "1";
    const line = el("div", "fbui-field");
    line.style.flex = "none";
    line.style.height = `${ROW_HEIGHT}px`;
    const scrub = makeScrub({
        value: 0, min: 0, max: 1, step: 0.01, fineStep: 0.001, decimals: 2,
        title: "Which frame of the video to read.",
        onChange: (value) => {
            const count = frames();
            setPosition(count ? value / count : value, false);
        },
        onSettle: settle,
    });
    scrub.root.style.cssText = "flex:none;width:84px";
    const readout = el("span", "fbui-readout");
    line.append(el("span", "fbui-tag", "Frame"), scrub.root, readout);
    panel.append(transport, line);

    let mode = null;
    return {
        element: panel,
        sync() {
            const count = frames();
            play.disabled = !count;
            if (mode !== count) {
                mode = count;
                scrub.setRange(count ? { min: 0, max: count - 1, step: 1, fineStep: 1, decimals: 0 } : { min: 0, max: 1, step: 0.01, fineStep: 0.001, decimals: 2 });
            }
            readout.replaceChildren();
            if (count) {
                const frame = Math.min(count - 1, Math.round(position() * count));
                scrub.set(frame);
                track.set(count > 1 ? frame / (count - 1) : 0);
                const fps = Number(pe.video.fps) || 0;
                if (fps > 0) readout.append(el("b", "", `${(frame / fps).toFixed(2)} s`), document.createTextNode(` · of ${count} frames`));
                else readout.append(document.createTextNode(`of ${count} frames`));
            } else {
                scrub.set(position());
                track.set(position());
                readout.textContent = "position";
            }
        },
    };
}

// The footnote under the preview: the picture's size.
function captionPanel(node) {
    const caption = el("div", "fbui-caption");
    return {
        element: caption,
        sync() {
            const preview = node._pe.preview;
            caption.textContent = preview && !videoLinked(node) ? `${preview.width} × ${preview.height}` : "—";
        },
    };
}

// ---------------------------------------------------------------- node

// Old workflows carry inputs and outputs these nodes no longer have.
function migrateSlots(node) {
    const isWorkflowExtractor = node.type === "RecipeExtractor";
    const VALID_INPUTS = isWorkflowExtractor ? new Set([]) : new Set(["lora_stack_a", "lora_stack_b", "video"]);
    if (node.inputs) {
        for (let i = node.inputs.length - 1; i >= 0; i--) {
            if (!VALID_INPUTS.has(node.inputs[i].name)) node.removeInput(i);
        }
    }
    const VALID_OUTPUTS = isWorkflowExtractor
        ? [
            { name: "image",           type: "IMAGE" },
            { name: "manager_data",    type: "MANAGER_DATA" },
        ]
        : [
            { name: "positive_prompt", type: "STRING" },
            { name: "negative_prompt", type: "STRING" },
            { name: "lora_stack_a",    type: "LORA_STACK" },
            { name: "lora_stack_b",    type: "LORA_STACK" },
            { name: "image",           type: "IMAGE" },
        ];
    if (!node.outputs) return;
    const namesMatch = node.outputs.length === VALID_OUTPUTS.length &&
        VALID_OUTPUTS.every((v, i) => node.outputs[i]?.name === v.name && node.outputs[i]?.type === v.type);
    if (namesMatch) return;
    // Preserve existing links by output name (recipe_data was renamed manager_data)
    const legacyNames = { recipe_data: "manager_data" };
    const savedByIndex = node.outputs.map(o => o.links ? [...o.links] : null);
    const savedLinks = new Map(node.outputs.map((o, i) => [legacyNames[o.name] || o.name, savedByIndex[i]]));
    node.outputs.length = 0;
    for (let i = 0; i < VALID_OUTPUTS.length; i++) {
        node.addOutput(VALID_OUTPUTS[i].name, VALID_OUTPUTS[i].type);
        const links = savedLinks.has(VALID_OUTPUTS[i].name) || isWorkflowExtractor
            ? savedLinks.get(VALID_OUTPUTS[i].name)
            : savedByIndex[i];
        if (!links) continue;
        node.outputs[i].links = links;
        for (const linkId of links) {
            const link = node.graph?.links?.[linkId];
            if (link) {
                link.origin_slot = i;
                link.type = VALID_OUTPUTS[i].type;
            }
        }
    }
}

const sourceLabel = (value) => (value === "(none)" ? value : basenameForDisplay(stripAnnotation(value)));

function setupNode(node) {
    const pe = { card: null, preview: null, note: "", video: null, ticket: 0, wantedFrame: null, pumping: null };
    node._pe = pe;
    node.hasWorkflow = false;
    // The metadata helpers read the folder the file comes from.
    Object.defineProperty(node, "_sourceFolder", { configurable: true, get: () => sourceFolder(node) });
    hideWidget(findWidget(node, "source_folder"));
    hideWidget(findWidget(node, "frame_position"));

    const picking = (_values, n) => !videoLinked(n);
    const rows = [
        {
            widget: "image", label: "Source", kind: "select", labels: sourceLabel, when: picking,
            button: [
                { text: "", icon: ICONS.chevronLeft, title: "Previous file (←)", onClick: (n) => stepFile(n, -1) },
                { text: "", icon: ICONS.chevronRight, title: "Next file (→)", onClick: (n) => stepFile(n, 1) },
                { text: "Browse", icon: ICONS.folder, soft: true, title: "Browse for an image, video or workflow .json", onClick: (n) => browse(n) },
            ],
        },
    ];
    if (findWidget(node, "use_lora_input_only")) rows.push({ widget: "use_lora_input_only", label: "LoRAs", offText: "extract", onText: "input only" });
    rows.push(
        { panel: stagePanel, grow: true, height: STAGE_MIN_HEIGHT },
        { panel: framePanel, height: FRAME_PANEL_HEIGHT, when: (_values, n) => picking(_values, n) && isVideoFile(imageValue(n)) },
        { panel: captionPanel, height: CAPTION_HEIGHT },
    );
    pe.card = mountCard(node, { minWidth: MIN_WIDTH, rows });
    helpBadge(node, GUIDE);

    chainCallback(findWidget(node, "image"), "callback", () => fileChanged(node));
    chainCallback(node, "onConnectionsChange", () => queueMicrotask(() => pe.card.refresh()));

    // Files dropped on the node go to the input folder.
    node.onDragOver = (event) => !!event.dataTransfer?.types?.includes?.("Files");
    node.onDragDrop = async (event) => {
        const file = event.dataTransfer?.files?.[0];
        if (!file) return false;
        if (!["png", "jpg", "jpeg", "webp", "json", ...VIDEO_EXTENSIONS].includes(extensionOf(file.name))) {
            console.warn(`[PromptExtractor] Unsupported file type: ${file.name}`);
            return false;
        }
        const body = new FormData();
        body.append("image", file);
        body.append("subfolder", "");
        body.append("type", "input");
        const response = await api.fetchApi("/upload/image", { method: "POST", body });
        if (!response.ok) {
            console.error("[PromptExtractor] Upload failed:", response.status);
            return true;
        }
        const { name } = await response.json();
        findWidget(node, "source_folder").value = "input";
        node.properties._browsePath = "";
        await refreshFileList(node, name);
        pickFile(node, name);
        return true;
    };

    // Restored workflows: list the folder again and show the saved file.
    const show = () => {
        refreshFileList(node);
        if (!hasFile(node)) return showNote(node, "Browse, drop or pick a file with a workflow");
        const filename = imageValue(node);
        if (isVideoFile(filename)) videoInfo(filename, sourceFolder(node)).then((info) => {
            pe.video = info;
            pe.card.refresh();
        });
        loadAndDisplayImage(node, filename);
        extractAndUpdateMetadata(node, filename);
    };
    chainCallback(node, "onConfigure", function () {
        pe.configured = true;
        migrateSlots(this);
        show();
    });
    queueMicrotask(() => {
        if (!pe.configured) show();
    });
}

app.registerExtension({
    name: "PromptExtractor",

    async setup() {
        installArrowKeyNavigation();
        // Python asks for a video frame it has no cached copy of.
        api.addEventListener("prompt-extractor-extract-frame", async (event) => {
            const { filename, frame_position } = event.detail;
            for (const node of app.graph?._nodes ?? []) {
                if (!NODE_TYPES.includes(node.type) || findWidget(node, "image")?.value !== filename) continue;
                if (frame_position !== undefined) findWidget(node, "frame_position").value = frame_position;
                await loadAndDisplayImage(node, filename);
                break;
            }
        });
    },

    beforeRegisterNodeDef(nodeType, nodeData) {
        if (!NODE_TYPES.includes(nodeData.name)) return;
        hideInputsInDef(nodeData, ["source_folder", "image", "frame_position", "use_lora_input_only"]);
        chainCallback(nodeType.prototype, "onNodeCreated", function () {
            setupNode(this);
            this.setSize([Math.max(MIN_WIDTH, this.size[0]), Math.max(480, this.size[1])]);
        });
    },
});
