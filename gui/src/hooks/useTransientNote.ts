import { useCallback, useEffect, useRef, useState } from "react";

/** A short informational line that clears itself after ``ms``
 *  (e.g. «Запрос уже неактуален»). */
export function useTransientNote(ms = 4000): [string | null, (text: string) => void] {
  const [note, setNote] = useState<string | null>(null);
  const timer = useRef<number | null>(null);
  const show = useCallback(
    (text: string) => {
      setNote(text);
      if (timer.current !== null) window.clearTimeout(timer.current);
      timer.current = window.setTimeout(() => {
        timer.current = null;
        setNote(null);
      }, ms);
    },
    [ms],
  );
  useEffect(
    () => () => {
      if (timer.current !== null) window.clearTimeout(timer.current);
    },
    [],
  );
  return [note, show];
}
