import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { expect, it, vi } from "vitest";
import { selectVisiblePlans } from "../hooks/usePlans";
import type { Plan } from "../lib/api";
import { PlanBanner } from "./PlanBanner";
import { buildPlanCommands } from "./paletteMenus";

const checklist: Plan = {
  id: "working",
  kind: "checklist",
  title: "Local build",
  summary: "Build the project",
  steps: [
    { n: 1, title: "Check the SDK", detail: "", status: "done", note: "Headers verified" },
    { n: 2, title: "Compile", detail: "", status: "in_progress", note: "" },
  ],
  status: "building",
  workspace: "/fixtures/workspace",
  chat_id: "chat-a",
  created_at: "",
  updated_at: "",
};
const formal: Plan = { ...checklist, id: "formal", kind: undefined, title: "Release plan" };

it.each([
  [checklist, "Рабочие шаги"],
  [formal, "План работы"],
])("renders only the direction, progress, and steps for %j", (plan, label) => {
  const html = renderToStaticMarkup(createElement(PlanBanner, { plans: [plan] }));
  expect(html).toContain(`aria-label="${label}"`);
  expect(html).toContain(plan.title);
  expect(html).toContain("1/2");
  expect(html).toContain("Check the SDK");
  expect(html).toContain("Headers verified");
  expect(html).toContain('aria-current="step"');
  expect(html).not.toMatch(/<button|plan-card-actions|Детали и история|Dismiss plan/);
});

it("shows the current mode's records for the open chat", () => {
  const records = [checklist, formal, { ...checklist, id: "other", chat_id: "chat-b" }];
  expect(selectVisiblePlans(records, "chat-a", "agent")).toEqual([checklist]);
  expect(selectVisiblePlans(records, "chat-a", "plan")).toEqual([formal]);
  expect(selectVisiblePlans(records, "chat-a", "ask")).toEqual([]);
  const previous = { ...checklist, id: "old", status: "completed" } satisfies Plan;
  const cleared = { ...previous, id: "cleared", steps: [] };
  expect(selectVisiblePlans([previous], "chat-a", "agent")).toEqual([previous]);
  expect(selectVisiblePlans([cleared, previous], "chat-a", "agent")).toEqual([]);
});

it("keeps checklist and formal plan history accessible through the Plans palette", () => {
  const archived = { ...checklist, id: "archived", status: "completed" } satisfies Plan;
  const onView = vi.fn();
  const cmds = buildPlanCommands([archived, formal], vi.fn(), onView);
  const active = cmds.find(cmd => cmd.id === "plans-group-active")?.children?.();
  const completed = cmds.find(cmd => cmd.id === "plans-group-completed")?.children?.();
  expect(active?.[0].hint).toContain("Plan");
  expect(completed?.[0].hint).toContain("Working steps");
  active?.[0].action?.();
  completed?.[0].action?.();
  expect(onView.mock.calls).toEqual([[formal], [archived]]);
});
