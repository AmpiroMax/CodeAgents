/** Command-palette menus (moved out of App.tsx). */
import type { ThemeSetting } from "../design-system/ThemeProvider";
import type { Plan, ResearchReport, ToolInfo, ToolsByMode } from "../lib/api";
import type { ModelGroup } from "../lib/models";
import { MODE_LABELS, SESSION_MODES, type SessionMode } from "../lib/sessionModes";
import type { SidebarGroup } from "../lib/sidebar";
import type { PaletteCommand } from "./CommandPalette";

const availableToolModes = (data: ToolsByMode) => SESSION_MODES.filter((mode) => Object.hasOwn(data.modes ?? {}, mode));

/** Build the nested palette tree for "Available tools".
 *
 *   Available tools
 *     → <mode>             (one row per mode, hint: tool count)
 *         → <tool name>    (just the name, with a ``›`` chevron)
 *             → description (label left, value right; wraps)
 *             → permission  (label left, value right)
 *             → kind        (label left, value right)
 *             → arguments   (sub-page when the tool has parameters)
 *                 → <arg>   (label = name, hint = "type · required",
 *                             drills into the arg description)
 *
 * Nothing here is truncated — descriptions are shown verbatim so the
 * user sees exactly what the agent sees. */
export function buildToolsMenu(data: ToolsByMode | null): PaletteCommand[] {
  if (!data) {
    // Should be rare: the parent fetches eagerly on mount + on health-ok.
    // We only land here if the backend is unreachable.
    return [{ id: "tools-loading", label: "tools unavailable — backend offline" }];
  }
  const modes = availableToolModes(data);
  return modes.map((mode) => {
    const tools = data.modes[mode] ?? [];
    return {
      id: `tools-mode-${mode}`,
      label: MODE_LABELS[mode],
      hint: `${tools.length} tools`,
      children: () =>
        tools.length === 0
          ? [{ id: `tools-empty-${mode}`, label: "(no tools)" }]
          : tools.map((tool) => ({
              id: `tool-${mode}-${tool.name}`,
              label: tool.name,
              // No ``hint`` — the full row goes to the tool name; the
              // automatic ``›`` chevron signals "open for details".
              children: () => buildToolDetailRows(tool),
            })),
    } as PaletteCommand;
  });
}

function buildToolDetailRows(tool: ToolInfo): PaletteCommand[] {
  const rows: PaletteCommand[] = [];
  rows.push({
    id: `desc-${tool.name}`,
    label: "description",
    hint: tool.description || "(no description)",
    wrapHint: true,
  });
  rows.push({
    id: `perm-${tool.name}`,
    label: "permission",
    hint: tool.permission,
  });
  rows.push({
    id: `kind-${tool.name}`,
    label: "kind",
    hint: tool.kind,
  });
  if (tool.parameters.length === 0) {
    rows.push({
      id: `noargs-${tool.name}`,
      label: "arguments",
      hint: "(none)",
    });
  } else {
    rows.push({
      id: `args-${tool.name}`,
      label: "arguments",
      hint: `${tool.parameters.length}`,
      children: () => buildToolArgumentRows(tool),
    });
  }
  return rows;
}

/** Sub-page rows for a tool's parameters.
 *
 * Each parameter is one drill-in row: ``name`` on the left, type info
 * on the right. Drilling in shows the full argument description plus
 * type / required / enum metadata as label/value pairs. */
function buildToolArgumentRows(tool: ToolInfo): PaletteCommand[] {
  return tool.parameters.map((p) => {
    const flags: string[] = [p.type];
    if (p.required) flags.push("required");
    if (p.enum && p.enum.length > 0) flags.push(`enum: ${p.enum.join("|")}`);
    return {
      id: `arg-${tool.name}-${p.name}`,
      label: p.name,
      hint: flags.join(" · "),
      children: () => buildArgumentDetailRows(tool, p),
    };
  });
}

function buildArgumentDetailRows(
  tool: ToolInfo,
  p: ToolInfo["parameters"][number],
): PaletteCommand[] {
  const rows: PaletteCommand[] = [
    {
      id: `argdesc-${tool.name}-${p.name}`,
      label: "description",
      hint: p.description || "(no description)",
      wrapHint: true,
    },
    {
      id: `argtype-${tool.name}-${p.name}`,
      label: "type",
      hint: p.type,
    },
    {
      id: `argreq-${tool.name}-${p.name}`,
      label: "required",
      hint: p.required ? "yes" : "no",
    },
  ];
  if (p.enum && p.enum.length > 0) {
    rows.push({
      id: `argenum-${tool.name}-${p.name}`,
      label: "enum",
      hint: p.enum.join(" | "),
      wrapHint: true,
    });
  }
  return rows;
}

/** "Plans" submenu: archive grouped by status, each row opens the viewer. */
export function buildPlanCommands(
  allPlans: Plan[],
  onRefresh: () => void,
  onView: (plan: Plan) => void,
): PaletteCommand[] {
  const groups: { label: string; statuses: string[] }[] = [
    { label: "Active", statuses: ["draft", "building"] },
    { label: "Completed", statuses: ["completed"] },
    { label: "Rejected", statuses: ["rejected"] },
  ];
  const cmds: PaletteCommand[] = [
    { id: "plans-refresh", label: "Refresh plan list", action: onRefresh },
  ];
  for (const group of groups) {
    const inGroup = allPlans.filter((p) => group.statuses.includes(p.status));
    if (inGroup.length === 0) continue;
    const groupItems = inGroup.map((plan) => {
      const done = plan.steps.filter((s) => s.status === "done" || s.status === "skipped").length;
      return {
        id: `plan-${plan.id}`,
        label: plan.title || "(untitled)",
        hint: `${plan.kind === "checklist" ? "Working steps" : "Plan"} · ${done}/${plan.steps.length} · ${plan.status}`,
        action: () => onView(plan),
      } as PaletteCommand;
    });
    cmds.push({
      id: `plans-group-${group.label.toLowerCase()}`,
      label: group.label,
      hint: `${inGroup.length}`,
      children: () => groupItems,
    });
  }
  return cmds;
}

export type PaletteContext = {
  groups: SidebarGroup[];
  activeChatId: string | null;
  activeTitle: string;
  projectName: string | null;
  mode: SessionMode;
  model: string;
  modelGroups: ModelGroup[];
  themeSetting: ThemeSetting;
  allPlans: Plan[];
  toolsByMode: ToolsByMode | null;
  reports: ResearchReport[];
  embedded: boolean;
  sidebarCollapsed: boolean;
  previewOpen?: boolean;
  actions: {
    newChat: () => void;
    newProject: () => void;
    openChat: (chatId: string) => void;
    setMode: (mode: SessionMode) => void;
    setModel: (model: string) => void;
    setTheme: (theme: ThemeSetting) => void;
    refreshPlans: () => void;
    viewPlan: (plan: Plan) => void;
    openMetrics: () => void;
    openNews: () => void;
    openBackground?: () => void;
    openProviders: () => void;
    openModels?: () => void;
    togglePreview?: () => void;
    reindex: () => void;
    toggleSidebar: () => void;
    openReport: (reportId: string) => void;
    renameActiveChat: () => void;
    deleteActiveChat: () => void;
  };
};

/** Root commands of the ⌘K / ⌘P palette. */
export function buildPaletteCommands(ctx: PaletteContext): PaletteCommand[] {
  const { actions: a, mode, model } = ctx;
  const allChats: PaletteCommand[] = ctx.groups.flatMap((g) =>
    g.chats.map((c) => ({
      id: `open-${c.id}`,
      label: c.title || "Untitled chat",
      hint: g.name,
      action: () => a.openChat(c.id),
    })),
  );
  const cmds: PaletteCommand[] = [
    {
      id: "new-chat",
      label: "New chat",
      hint: ctx.projectName ? `in ${ctx.projectName}` : "⌘N",
      action: a.newChat,
    },
    { id: "new-project", label: "New project…", action: a.newProject },
    {
      id: "open-chat",
      label: "Open chat",
      hint: `${allChats.length}`,
      children: () => (allChats.length ? allChats : [{ id: "no-chats", label: "(no chats yet)" }]),
    },
    {
      id: "switch-mode",
      label: "Switch mode",
      hint: MODE_LABELS[mode],
      children: () =>
        SESSION_MODES.map((m) => ({
          id: `mode-${m}`,
          label: MODE_LABELS[m],
          hint: m === mode ? "current" : undefined,
          action: () => a.setMode(m),
        })),
    },
    {
      id: "switch-model",
      label: "Switch model",
      hint: model || "default",
      children: () => [
        {
          id: "model-default",
          label: "default (router decides)",
          hint: model === "" ? "current" : undefined,
          action: () => a.setModel(""),
        },
        ...ctx.modelGroups.flatMap((g) =>
          g.models.map((m) => {
            const current = model === m.id || m.aliases.includes(model);
            const tags = [g.provider, g.locality === "cloud" ? "cloud" : null, m.canListen ? "listens" : null]
              .filter(Boolean)
              .join(" · ");
            return {
              id: `model-${g.provider}-${m.id}`,
              label: m.label,
              hint: current ? `current · ${tags}` : tags,
              action: () => a.setModel(m.id),
            };
          }),
        ),
      ],
    },
    {
      id: "providers",
      label: "Providers…",
      hint: ctx.modelGroups.some((g) => g.locality === "cloud") ? "local + cloud" : "where models run",
      action: a.openProviders,
    },
    ...(a.openModels
      ? [{ id: "models", label: "Models…", hint: "download / delete local models", action: a.openModels }]
      : []),
    ...(a.togglePreview
      ? [
          {
            id: "toggle-preview",
            label: ctx.previewOpen ? "Hide page preview" : "Preview page",
            hint: "workspace HTML in a side panel",
            action: a.togglePreview,
          },
        ]
      : []),
    {
      id: "switch-theme",
      label: "Theme",
      hint: ctx.themeSetting,
      children: () =>
        (["dark", "light", "auto"] as const).map((candidate) => ({
          id: `theme-${candidate}`,
          label: candidate,
          hint: candidate === ctx.themeSetting ? "current" : undefined,
          action: () => a.setTheme(candidate),
        })),
    },
    {
      id: "plans",
      label: "Plans",
      hint: `${ctx.allPlans.length} stored`,
      children: () => buildPlanCommands(ctx.allPlans, a.refreshPlans, a.viewPlan),
    },
    { id: "metrics", label: "Metrics", hint: "CPU / RAM / GPU / Ollama", action: a.openMetrics },
    { id: "news", label: "Лента новостей", hint: "сюжеты · дайджест · темы", action: a.openNews },
    ...(a.openBackground
      ? [
          {
            id: "background-tasks",
            label: "Фоновые задачи…",
            hint: "расписание · процессы агентов",
            action: a.openBackground,
          },
        ]
      : []),
    {
      id: "available-tools",
      label: "Available tools",
      hint: ctx.toolsByMode ? `${availableToolModes(ctx.toolsByMode).length} modes` : "loading…",
      children: () => buildToolsMenu(ctx.toolsByMode),
    },
    {
      id: "reindex-workspace",
      label: "Reindex workspace",
      hint: "rebuild semantic search",
      action: a.reindex,
    },
  ];
  if (!ctx.embedded) {
    cmds.push({
      id: "toggle-sidebar",
      label: ctx.sidebarCollapsed ? "Show sidebar" : "Hide sidebar",
      hint: "⌘B",
      action: a.toggleSidebar,
    });
  }
  if (ctx.activeChatId) {
    cmds.push(
      {
        id: "research-reports",
        label: "Research reports",
        hint: `${ctx.reports.length} in this chat`,
        children: () =>
          ctx.reports.length
            ? ctx.reports.map((r) => ({
                id: `report-${r.id}`,
                label: r.query || r.id,
                hint: r.status,
                action: () => a.openReport(r.id),
              }))
            : [{ id: "no-reports", label: "(no research reports in this chat)" }],
      },
      { id: "rename-chat", label: "Rename current chat…", action: a.renameActiveChat },
      {
        id: "delete-chat",
        label: "Delete current chat…",
        hint: "removes from disk",
        action: a.deleteActiveChat,
      },
    );
  }
  return cmds;
}
