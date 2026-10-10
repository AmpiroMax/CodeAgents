import { describe, expect, it } from "vitest";
import type { PendingTool } from "../lib/timeline";
import { rememberOptions } from "./PermissionDialog";

const base: PendingTool = {
  decision_id: "d1",
  name: "bash",
  arguments: '{"command":"python3 -m pytest -q tests/test_a.py"}',
  remember_supported: true,
  remember_pattern: "python3 -m pytest *",
  warning: "",
};

describe("rememberOptions", () => {
  it("offers once, the exact command and the server's pattern", () => {
    expect(rememberOptions(base)).toEqual([
      { id: "once", label: "Approve once", remember: false, pattern: null },
      { id: "exact", label: "Always allow this command", remember: true, pattern: null },
      {
        id: "pattern",
        label: "Always allow pattern python3 -m pytest *",
        remember: true,
        pattern: "python3 -m pytest *",
      },
    ]);
  });

  it("shows the pattern only when one is offered", () => {
    const ids = rememberOptions({ ...base, remember_pattern: null }).map((o) => o.id);
    expect(ids).toEqual(["once", "exact"]);
  });

  it("offers only 'Approve once' when the server cannot remember the call", () => {
    const options = rememberOptions({ ...base, remember_supported: false });
    expect(options.map((o) => o.id)).toEqual(["once"]);
  });

  it("names the host for web requests and the tool otherwise", () => {
    const fetchCall = { ...base, name: "web_fetch", arguments: '{"url":"https://arxiv.org/abs/1"}', remember_pattern: null };
    expect(rememberOptions(fetchCall)[1]!.label).toBe("Always allow requests to arxiv.org");
    const write = { ...base, name: "write_file", arguments: "{}", remember_pattern: null };
    expect(rememberOptions(write)[1]!.label).toBe("Always allow write_file in this workspace");
  });
});
