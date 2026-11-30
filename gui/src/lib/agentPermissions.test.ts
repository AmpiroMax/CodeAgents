import { describe, expect, it } from "vitest";
import { parsePermissionSelections } from "./agentPermissions";
import { applyRunEvent, initialRunState } from "./runState";

describe("agent permissions", () => {
  it("migrates legacy booleans and round-trips the three selections", () => {
    const selections = parsePermissionSelections(JSON.stringify({
      oldFull: true,
      oldDefault: false,
      newMinimal: "minimal",
      newFull: "full_access",
      newDefault: "default",
      invalid: "unknown",
    }));
    expect(selections).toEqual({
      oldFull: "full_access",
      oldDefault: "default",
      newMinimal: "minimal",
      newFull: "full_access",
      newDefault: "default",
      invalid: "default",
    });
    expect(parsePermissionSelections(JSON.stringify(selections))).toEqual(selections);
  });

  it("tracks the active run's level from each run start", () => {
    const initial = initialRunState("chat");
    const full = applyRunEvent(initial, { type: "run_start", run_id: "one", permission_level: "full_access" });
    const changed = applyRunEvent(full, { type: "permissions_changed", run_id: "one", permission_level: "default" });
    expect(changed.permissionLevel).toBe("default");
    expect(changed.runId).toBe(full.runId);
    const minimal = applyRunEvent(changed, { type: "run_start", run_id: "two", permission_level: "minimal" });
    const legacy = applyRunEvent(minimal, { type: "run_start", run_id: "three" });
    expect([full.permissionLevel, minimal.permissionLevel, legacy.permissionLevel]).toEqual([
      "full_access", "minimal", "default",
    ]);
  });
});
