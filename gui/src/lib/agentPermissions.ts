export const PERMISSION_LABELS = {
  minimal: "Minimal permissions",
  default: "Default permissions",
  full_access: "Full access",
} as const;

export type PermissionLevel = keyof typeof PERMISSION_LABELS;

export function normalizePermissionLevel(value: unknown): PermissionLevel {
  if (value === "minimal" || value === "full_access") return value;
  return "default";
}

export function parsePermissionSelections(raw: string): Record<string, PermissionLevel> {
  const stored: unknown = JSON.parse(raw);
  if (!stored || typeof stored !== "object" || Array.isArray(stored)) return {};
  return Object.fromEntries(
    Object.entries(stored).map(([key, value]) => [
      key,
      value === true ? "full_access" : normalizePermissionLevel(value),
    ]),
  );
}

export function agentPermissionPayload(
  mode: string | undefined,
  level?: PermissionLevel,
): { permission_level?: PermissionLevel } {
  return mode === "agent" && level ? { permission_level: level } : {};
}
