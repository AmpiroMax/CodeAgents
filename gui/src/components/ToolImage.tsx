import { useCallback } from "react";
import { useImageBlob } from "../lib/imageBlob";
import type { FetchToolImage, ToolImageRef } from "../lib/toolImage";

export function ToolImage({ image, fetchImage }: { image: ToolImageRef; fetchImage: FetchToolImage }) {
  const { id, mime, name } = image;
  const acceptsMime = useCallback((type: string) => type === mime, [mime]);
  const { url, unavailable, onError } = useImageBlob(id, fetchImage, acceptsMime);

  return (
    <figure className="tool-image">
      {url ? (
        <img src={url} alt={name} decoding="async" onError={onError} />
      ) : (
        <div role="status">{unavailable ? "Image unavailable" : "Loading image…"}</div>
      )}
      <figcaption>{name}</figcaption>
    </figure>
  );
}
