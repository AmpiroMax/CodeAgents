/** Keyboard shortcut descriptors + matching (pure, testable). */

export type Shortcut = {
  id: string;
  /** ``KeyboardEvent.key`` (case-insensitive for letters) … */
  key?: string;
  /** … or ``KeyboardEvent.code`` for layout-sensitive keys like ``[``. */
  code?: string;
  /** ⌘ on macOS, Ctrl elsewhere. */
  mod?: boolean;
  shift?: boolean;
  alt?: boolean;
  /** Still fire while a modal dialog is open (default false). */
  inModal?: boolean;
  run: (event: KeyboardEvent) => void;
  /** Return false to let the event through untouched. */
  enabled?: () => boolean;
};

export type KeyLike = Pick<
  KeyboardEvent,
  "key" | "code" | "metaKey" | "ctrlKey" | "shiftKey" | "altKey"
>;

export function matchShortcut(event: KeyLike, shortcut: Shortcut): boolean {
  const mod = event.metaKey || event.ctrlKey;
  if (!!shortcut.mod !== mod) return false;
  if (!!shortcut.shift !== event.shiftKey) return false;
  if (!!shortcut.alt !== event.altKey) return false;
  if (shortcut.code) return event.code === shortcut.code;
  if (shortcut.key) {
    const k = shortcut.key;
    return k.length === 1 ? event.key.toLowerCase() === k.toLowerCase() : event.key === k;
  }
  return false;
}

export type AppShortcutContext = {
  paletteOpen: boolean;
  modalOpen: boolean;
  embedded: boolean;
  running: boolean;
  /** Tab cycles the mode only from here (or with nothing focused). */
  isComposerFocused: () => boolean;
  togglePalette: () => void;
  newChat: () => void;
  toggleSidebar: () => void;
  stepChat: (dir: 1 | -1) => void;
  cycleMode: () => void;
  cancelRun: () => void;
  askExit: () => void;
};

/** The app's global key map (handled by the single ``useShortcuts``). */
export function buildAppShortcuts(ctx: AppShortcutContext): Shortcut[] {
  const palette = (key: string): Shortcut => ({
    id: `palette-${key}`,
    key,
    mod: true,
    inModal: true,
    // ⌘K closes the palette itself, but never opens over another dialog.
    enabled: () => ctx.paletteOpen || !ctx.modalOpen,
    run: ctx.togglePalette,
  });
  return [
    palette("k"),
    palette("p"),
    { id: "new-chat", key: "n", mod: true, run: ctx.newChat },
    { id: "sidebar", key: "b", mod: true, enabled: () => !ctx.embedded, run: ctx.toggleSidebar },
    { id: "prev-chat", code: "BracketLeft", mod: true, shift: true, run: () => ctx.stepChat(-1) },
    { id: "next-chat", code: "BracketRight", mod: true, shift: true, run: () => ctx.stepChat(1) },
    { id: "mode", key: "Tab", enabled: ctx.isComposerFocused, run: ctx.cycleMode },
    {
      id: "escape",
      key: "Escape",
      // Esc stops the open chat's run; otherwise (desktop only) asks to quit.
      enabled: () => ctx.running || !ctx.embedded,
      run: () => (ctx.running ? ctx.cancelRun() : ctx.askExit()),
    },
  ];
}

/** First shortcut that should handle ``event``, honouring open modals. */
export function pickShortcut(
  event: KeyLike,
  shortcuts: readonly Shortcut[],
  modalOpen: boolean,
): Shortcut | null {
  for (const s of shortcuts) {
    if (modalOpen && !s.inModal) continue;
    if (!matchShortcut(event, s)) continue;
    if (s.enabled && !s.enabled()) continue;
    return s;
  }
  return null;
}
