import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { PendingTool } from "../lib/timeline";
import { ENTER_GRACE_MS, PermissionDialog, permissionKeyAction, rememberOptions } from "./PermissionDialog";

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

describe("permission keys", () => {
  const opened = { openedAt: 1_000, now: 5_000, busy: false };

  it("Enter approves (with the selected option) and Esc rejects", () => {
    expect(permissionKeyAction({ key: "Enter", targetTag: "INPUT", targetType: "radio" }, opened)).toBe("approve");
    expect(permissionKeyAction({ key: "Enter", targetTag: "DIV" }, opened)).toBe("approve");
    expect(permissionKeyAction({ key: "Escape", targetTag: "INPUT", targetType: "radio" }, opened)).toBe("reject");
    expect(permissionKeyAction({ key: "Escape", targetTag: "BUTTON" }, opened)).toBe("reject");
    expect(permissionKeyAction({ key: "ArrowDown", targetTag: "INPUT", targetType: "radio" }, opened)).toBeNull();
  });

  it("never approves on an Enter typed for the composer as the prompt opens", () => {
    const justOpened = { ...opened, now: opened.openedAt + ENTER_GRACE_MS - 1 };
    expect(permissionKeyAction({ key: "Enter", targetTag: "DIV" }, justOpened)).toBeNull();
    expect(permissionKeyAction({ key: "Enter", targetTag: "DIV", repeat: true }, opened)).toBeNull();
    expect(permissionKeyAction({ key: "Enter", targetTag: "DIV", isComposing: true }, opened)).toBeNull();
    for (const mod of ["shiftKey", "metaKey", "ctrlKey", "altKey"] as const) {
      expect(permissionKeyAction({ key: "Enter", targetTag: "DIV", [mod]: true }, opened)).toBeNull();
    }
  });

  it("leaves Enter to focused buttons and text fields, and ignores keys while answering", () => {
    expect(permissionKeyAction({ key: "Enter", targetTag: "BUTTON" }, opened)).toBeNull();
    expect(permissionKeyAction({ key: "Enter", targetTag: "TEXTAREA" }, opened)).toBeNull();
    expect(permissionKeyAction({ key: "Enter", targetTag: "INPUT", targetType: "text" }, opened)).toBeNull();
    expect(permissionKeyAction({ key: "Escape" }, { ...opened, busy: true })).toBeNull();
    expect(permissionKeyAction({ key: "Enter", targetTag: "DIV" }, { ...opened, busy: true })).toBeNull();
  });

  it("shows the key hints and preselects «Approve once»", () => {
    const html = renderToStaticMarkup(
      createElement(PermissionDialog, {
        pending: base,
        chatTitle: "Chat",
        onApprove: vi.fn(),
        onReject: vi.fn(),
        onLater: vi.fn(),
      }),
    );
    expect(html).toContain('<kbd class="ca-kbd">Enter</kbd> approve once');
    expect(html).toContain('<kbd class="ca-kbd">Esc</kbd> reject');
    const radios = html.match(/<input[^>]*type="radio"[^>]*>/g) ?? [];
    expect(radios).toHaveLength(3);
    expect(radios[0]).toContain('checked=""');
    expect(radios.slice(1).join("")).not.toContain("checked");
  });
});
