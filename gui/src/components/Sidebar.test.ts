import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { expect, it, vi } from "vitest";
import { Sidebar } from "./Sidebar";

it.each([
  ["3.1.1", true, "v3.1.1"],
  ["mock", true, "mock"],
  ["", true, "connecting…"],
  ["3.1.1", false, "backend offline"],
])("renders the sidebar status for backend version %j, health %s", (serverVersion, healthOk, label) => {
  const html = renderToStaticMarkup(createElement(Sidebar, {
    groups: [], loaded: true, error: null, connected: false, healthOk, serverVersion, draftProjectId: null,
    onToggleGroup: vi.fn(), onSelectChat: vi.fn(), onNewChat: vi.fn(), onNewProject: vi.fn(),
    onOpenPalette: vi.fn(), onOpenMenu: vi.fn(), chatMenuItems: () => [], projectMenuItems: () => [],
  }));
  expect(html).toContain(`<span class="footer-text">${label}</span>`);
});
