export type ToolImageRef = { id: string; mime: string; name: string };
export type FetchToolImage = (id: string, signal: AbortSignal) => Promise<Blob>;

const IMAGE_TYPES = new Set([
  "image/png", "image/jpeg", "image/gif", "image/webp", "image/avif", "image/bmp",
]);

export function toolImageRef(tool: string, output: string): ToolImageRef | null {
  if (tool !== "show_image") return null;
  try {
    const image = JSON.parse(output);
    if (
      typeof image?.attachment_id === "string" &&
      /^[a-zA-Z0-9_-]+$/.test(image.attachment_id) &&
      IMAGE_TYPES.has(image.mime) &&
      typeof image.name === "string"
    ) {
      return { id: image.attachment_id, mime: image.mime, name: image.name || "Agent image" };
    }
  } catch {
    // Older or incomplete results can still be displayed as tool output.
  }
  return null;
}
