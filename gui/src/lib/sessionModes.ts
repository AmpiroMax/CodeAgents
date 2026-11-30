export const SESSION_MODES = ["ask", "agent", "plan"] as const;
export type SessionMode = (typeof SESSION_MODES)[number];

export const MODE_LABELS: Record<SessionMode, string> = {
  ask: "Ask",
  agent: "Agent",
  plan: "Plan",
};

export function normalizeMode(value: unknown): SessionMode {
  const mode = typeof value === "string" ? value.trim().toLowerCase() : "";
  switch (mode) {
    case "ask":
    case "quick":
    case "research":
      return "ask";
    case "plan":
      return "plan";
    default:
      return "agent";
  }
}
