import { createElement, type ComponentProps } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { expect, it, vi } from "vitest";
import { ChatHeader } from "./ChatHeader";

const props: ComponentProps<typeof ChatHeader> = {
  title: "Chat",
  projectName: null,
  projectPath: null,
  cwd: null,
  mode: "agent",
  model: "",
  modelGroups: [],
  running: true,
  awaiting: false,
  connection: "live",
  showSidebarToggle: false,
  onToggleSidebar: vi.fn(),
  onModeChange: vi.fn(),
  onModelChange: vi.fn(),
  onStop: vi.fn(),
  onRename: null,
  onNewChat: null,
  selectedPermission: "full_access",
  activePermissionLevel: "minimal",
  onPermissionChange: vi.fn(),
};

it("shows the effective permissions in the selector during a run", () => {
  const html = renderToStaticMarkup(createElement(ChatHeader, props));
  expect(html).toContain('aria-label="Agent permissions"');
  expect(html).toContain('<option value="minimal" selected="">Minimal permissions</option>');
  expect(html).toContain('<option value="default">Default permissions</option>');
  expect(html).toContain('<option value="full_access">Full access</option>');
  expect(html).toContain("Current run · Minimal permissions");
});

it("keeps the current Agent permissions visible when the next run is set to Plan", () => {
  const html = renderToStaticMarkup(createElement(ChatHeader, { ...props, mode: "plan" }));
  expect(html).not.toContain('aria-label="Agent permissions"');
  expect(html).toContain("Current run · Minimal permissions");
});
