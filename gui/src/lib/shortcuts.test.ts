import { describe, expect, it, vi } from "vitest";
import {
  buildAppShortcuts,
  matchShortcut,
  pickShortcut,
  type KeyLike,
  type Shortcut,
} from "./shortcuts";

/** ``run`` receives the KeyboardEvent; node has none, and our handlers ignore it. */
class KeyboardEventStub {}

const key = (k: Partial<KeyLike>): KeyLike => ({
  key: "",
  code: "",
  metaKey: false,
  ctrlKey: false,
  shiftKey: false,
  altKey: false,
  ...k,
});

describe("shortcuts", () => {
  const palette: Shortcut = { id: "palette", key: "k", mod: true, inModal: true, run: vi.fn() };
  const newChat: Shortcut = { id: "new", key: "n", mod: true, run: vi.fn() };
  const tab: Shortcut = { id: "tab", key: "Tab", run: vi.fn() };
  const next: Shortcut = { id: "next", code: "BracketRight", mod: true, shift: true, run: vi.fn() };

  it("matches ⌘ or Ctrl, case-insensitively for letters", () => {
    expect(matchShortcut(key({ key: "K", metaKey: true }), palette)).toBe(true);
    expect(matchShortcut(key({ key: "k", ctrlKey: true }), palette)).toBe(true);
    expect(matchShortcut(key({ key: "k" }), palette)).toBe(false);
    expect(matchShortcut(key({ key: "k", metaKey: true, shiftKey: true }), palette)).toBe(false);
  });

  it("matches by code for layout-dependent keys", () => {
    expect(matchShortcut(key({ key: "}", code: "BracketRight", metaKey: true, shiftKey: true }), next)).toBe(true);
  });

  it("does not treat Shift+Tab as Tab", () => {
    expect(matchShortcut(key({ key: "Tab", shiftKey: true }), tab)).toBe(false);
  });

  it("stands down while a modal is open unless the shortcut opts in", () => {
    const list = [palette, newChat, tab];
    expect(pickShortcut(key({ key: "n", metaKey: true }), list, true)).toBeNull();
    expect(pickShortcut(key({ key: "n", metaKey: true }), list, false)?.id).toBe("new");
    expect(pickShortcut(key({ key: "k", metaKey: true }), list, true)?.id).toBe("palette");
  });

  it("app key map: Esc stops a run, else asks to quit (never when embedded)", () => {
    const ctx = {
      paletteOpen: false,
      modalOpen: false,
      embedded: false,
      running: true,
      isComposerFocused: () => true,
      togglePalette: vi.fn(),
      newChat: vi.fn(),
      toggleSidebar: vi.fn(),
      stepChat: vi.fn(),
      cycleMode: vi.fn(),
      cancelRun: vi.fn(),
      askExit: vi.fn(),
    };
    const esc = key({ key: "Escape" });
    pickShortcut(esc, buildAppShortcuts(ctx), false)?.run(new KeyboardEventStub() as KeyboardEvent);
    expect(ctx.cancelRun).toHaveBeenCalledTimes(1);
    pickShortcut(esc, buildAppShortcuts({ ...ctx, running: false }), false)?.run(new KeyboardEventStub() as KeyboardEvent);
    expect(ctx.askExit).toHaveBeenCalledTimes(1);
    expect(pickShortcut(esc, buildAppShortcuts({ ...ctx, running: false, embedded: true }), false)).toBeNull();
    // A modal owns Esc.
    expect(pickShortcut(esc, buildAppShortcuts(ctx), true)).toBeNull();
  });

  it("app key map: ⌘K toggles the palette but never opens over another dialog", () => {
    const base = {
      paletteOpen: false,
      modalOpen: false,
      embedded: false,
      running: false,
      isComposerFocused: () => false,
      togglePalette: vi.fn(),
      newChat: vi.fn(),
      toggleSidebar: vi.fn(),
      stepChat: vi.fn(),
      cycleMode: vi.fn(),
      cancelRun: vi.fn(),
      askExit: vi.fn(),
    };
    const k = key({ key: "k", metaKey: true });
    expect(pickShortcut(k, buildAppShortcuts(base), false)?.id).toBe("palette-k");
    expect(pickShortcut(k, buildAppShortcuts({ ...base, paletteOpen: true, modalOpen: true }), true)?.id).toBe(
      "palette-k",
    );
    expect(pickShortcut(k, buildAppShortcuts({ ...base, modalOpen: true }), true)).toBeNull();
    // Tab only cycles the mode from the composer.
    expect(pickShortcut(key({ key: "Tab" }), buildAppShortcuts(base), false)).toBeNull();
    expect(pickShortcut(key({ key: "b", ctrlKey: true }), buildAppShortcuts({ ...base, embedded: true }), false)).toBeNull();
  });

  it("respects enabled()", () => {
    const guarded: Shortcut = { id: "g", key: "Escape", run: vi.fn(), enabled: () => false };
    expect(pickShortcut(key({ key: "Escape" }), [guarded], false)).toBeNull();
  });
});
