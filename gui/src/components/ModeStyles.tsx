import { MODE_COLORS } from "../lib/modeColors";

const SAFE_NAME = /^[a-z][a-z0-9_-]*$/i;
const SAFE_COLOR = /^(#[0-9a-f]{3,8}|rgba?\([\d\s.,%]+\)|hsla?\([\d\s.,%deg]+\))$/i;

/**
 * One accent per mode, taken from ``GET /modes`` (``ui_color``) once it has
 * been hydrated into ``MODE_COLORS``. Any element with ``data-mode`` picks
 * up ``--mode-accent`` / ``--mode-soft`` / ``--mode-strong``.
 * ``version`` only exists to re-render after hydration.
 */
export function ModeStyles({ version }: { version: number }) {
  const rules = Object.entries(MODE_COLORS)
    .filter(([name, color]) => SAFE_NAME.test(name) && SAFE_COLOR.test(color.trim()))
    .map(
      ([name, color]) =>
        `[data-mode="${name}"]{--mode-accent:${color};` +
        `--mode-soft:color-mix(in srgb, ${color} 14%, transparent);` +
        `--mode-strong:color-mix(in srgb, ${color} 45%, transparent);}`,
    )
    .join("\n");
  return <style data-mode-styles={version}>{rules}</style>;
}
