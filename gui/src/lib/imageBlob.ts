import { useEffect, useState } from "react";

export type FetchImageBlob = (reference: string, signal: AbortSignal) => Promise<Blob>;

export function useImageBlob(
  reference: string,
  loader: FetchImageBlob | null,
  acceptsMime: (mime: string) => boolean,
) {
  const [result, setResult] = useState<{
    reference: string;
    loader: FetchImageBlob;
    acceptsMime: (mime: string) => boolean;
    url: string | null;
  }>();
  const current = result?.reference === reference && result.loader === loader &&
    result.acceptsMime === acceptsMime ? result : undefined;

  useEffect(() => {
    if (!loader) return;
    const controller = new AbortController();
    let url: string | undefined;

    void (async () => {
      try {
        const blob = await loader(reference, controller.signal);
        if (controller.signal.aborted) return;
        if (!blob.size || !acceptsMime(blob.type)) throw new Error("Invalid image blob");
        url = URL.createObjectURL(blob);
        setResult({ reference, loader, acceptsMime, url });
      } catch {
        if (!controller.signal.aborted) setResult({ reference, loader, acceptsMime, url: null });
      }
    })();

    return () => {
      controller.abort();
      if (url) URL.revokeObjectURL(url);
    };
  }, [reference, loader, acceptsMime]);

  return {
    url: current?.url,
    unavailable: current?.url === null || !loader,
    onError: () => {
      if (current) setResult({ ...current, url: null });
    },
  };
}
