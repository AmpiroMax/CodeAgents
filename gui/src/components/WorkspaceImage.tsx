import { useImageBlob } from "../lib/imageBlob";
import type { FetchWorkspaceImage } from "../lib/workspaceImage";

const WORKSPACE_IMAGE_TYPES = new Set(["image/png", "image/jpeg", "image/webp", "image/gif"]);
const acceptsWorkspaceMime = (mime: string) => WORKSPACE_IMAGE_TYPES.has(mime);

export function WorkspaceImage({ path, alt, fetchImage }: {
  path: string;
  alt: string;
  fetchImage: FetchWorkspaceImage | null;
}) {
  const { url, unavailable, onError } = useImageBlob(path, fetchImage, acceptsWorkspaceMime);
  return url ? (
    <img className="workspace-image" src={url} alt={alt} decoding="async" onError={onError} />
  ) : (
    <span role="status">{alt ? `${alt} · ` : ""}{unavailable ? "Image unavailable" : "Loading image…"}</span>
  );
}
