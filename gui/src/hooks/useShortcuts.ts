import { useEffect, useRef } from "react";
import { pickShortcut, type Shortcut } from "../lib/shortcuts";

/**
 * The app's single global keyboard handler. Modal dialogs own their keys
 * (Esc/Enter/arrows) while open; global shortcuts are skipped then unless
 * they opt in with ``inModal``.
 */
export function useShortcuts(shortcuts: Shortcut[], modalOpen: boolean): void {
  const ref = useRef({ shortcuts, modalOpen });
  ref.current = { shortcuts, modalOpen };

  useEffect(() => {
    const handler = (event: KeyboardEvent) => {
      if (event.defaultPrevented || event.isComposing) return;
      const { shortcuts: list, modalOpen: modal } = ref.current;
      const hit = pickShortcut(event, list, modal);
      if (!hit) return;
      event.preventDefault();
      hit.run(event);
    };
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  }, []);
}
