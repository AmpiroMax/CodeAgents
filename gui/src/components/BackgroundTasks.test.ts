import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { emptyForm, type AgentProcess, type Job, type JobForm } from "../lib/backgroundApi";
import { JobFormView, JobRowView, ProcessRowView, schedulePreview } from "./BackgroundTasks";
import { buildPaletteCommands, type PaletteContext } from "./paletteMenus";

const NOW = new Date(2026, 9, 12, 14, 0, 0).getTime();

function job(over: Partial<Job> = {}): Job {
  return {
    name: "nightly",
    description: "Ночная регрессия",
    schedule: "cron 0 2 * * *",
    every: null,
    every_seconds: null,
    cron: "0 2 * * *",
    command: "codeagents bench nightly",
    timeout: "8h",
    max_delay: "3h",
    cwd: "",
    enabled: true,
    status: "never",
    running: false,
    last_status: null,
    last_started: null,
    last_finished: null,
    duration: null,
    exit_code: null,
    runs: 0,
    failures: 0,
    next_run: new Date(2026, 9, 13, 2, 0).toISOString(),
    pid: null,
    running_since: null,
    log: "",
    ...over,
  };
}

function row(over: Partial<Job> = {}, props: Record<string, unknown> = {}): string {
  return renderToStaticMarkup(
    createElement(JobRowView, {
      job: job(over),
      now: NOW,
      busy: false,
      confirmingDelete: false,
      logOpen: false,
      error: null,
      onAction: vi.fn(),
      onEdit: vi.fn(),
      onToggleLog: vi.fn(),
      onConfirmDelete: vi.fn(),
      ...props,
    }),
  );
}

function formHtml(form: Partial<JobForm>, errors: Record<string, string>, editing = false): string {
  return renderToStaticMarkup(
    createElement(JobFormView, {
      form: { ...emptyForm(), ...form },
      errors,
      busy: false,
      editing,
      onChange: vi.fn(),
      onSubmit: vi.fn(),
      onCancel: vi.fn(),
    }),
  );
}

describe("job rows", () => {
  it("shows the schedule in words, the status pill and next run", () => {
    const html = row();
    expect(html).toContain("nightly");
    expect(html).toContain("Ночная регрессия");
    expect(html).toContain("каждый день в 02:00");
    expect(html).toContain("не запускалась");
    expect(html).toContain("завтра 02:00");
    expect(html).toContain("Запустить сейчас");
    expect(html).not.toContain("Остановить");
    for (const label of ["Лог", "Изменить", "Удалить"]) expect(html).toContain(label);
  });

  it("offers «Остановить» while running", () => {
    const html = row({ running: true, status: "running", pid: 4242, running_since: new Date(NOW - 65_000).toISOString() });
    expect(html).toContain("выполняется");
    expect(html).toContain("Остановить");
    expect(html).not.toContain("Запустить сейчас");
    expect(html).toContain("идёт 1 мин 5 с");
    expect(html).toContain("pid 4242");
  });

  it("shows the last run, exit code and a failure", () => {
    const html = row({
      status: "failed",
      last_status: "failed",
      last_started: new Date(2026, 9, 12, 2, 16).toISOString(),
      duration: 20924.3,
      exit_code: 2,
    });
    expect(html).toContain("ошибка");
    expect(html).toContain("сегодня 02:16 · 5 ч 48 мин · код 2");
  });

  it("confirms a delete inline instead of window.confirm", () => {
    const html = row({}, { confirmingDelete: true });
    expect(html).toContain("Удалить задачу <strong>nightly</strong>?");
    expect(html).toContain("Отмена");
    expect(html).not.toContain("Запустить сейчас");
  });

  it("shows an action error and a disabled job", () => {
    const html = row({ enabled: false, status: "off" }, { error: "Задача сейчас выполняется — сначала остановите её." });
    expect(html).toContain("выключено");
    expect(html).toContain('role="alert"');
    expect(html).toContain("сначала остановите её");
    expect(html).toContain('class="bg-row disabled"');
  });
});

describe("job form", () => {
  it("renders server and client errors next to their fields", () => {
    const html = formHtml(
      { name: "bad name", command: "", kind: "cron", cron: "0 2 * *" },
      {
        name: "Имя — латиница, цифры",
        command: "Укажите команду.",
        schedule: "cron: cron needs 5 fields",
        timeout: "Тайм-аут — длительность",
        form: "env must map variable names to strings",
      },
    );
    const alerts = html.match(/role="alert"/g) ?? [];
    expect(alerts).toHaveLength(5);
    expect(html).toContain("cron: cron needs 5 fields");
    expect(html).toContain('aria-invalid="true"');
    // Each message sits right after its own input.
    expect(html.indexOf("Укажите команду.")).toBeGreaterThan(html.indexOf("codeagents news fetch"));
    expect(html.indexOf("Укажите команду.")).toBeLessThan(html.indexOf("Тип расписания"));
  });

  it("shows the schedule controls for each kind and a preview", () => {
    expect(formHtml({ kind: "interval", intervalValue: "45" }, {})).toContain("→ каждые 45 мин");
    const weekly = formHtml({ kind: "weekly", weekdays: [1, 5], time: "08:00" }, {});
    expect(weekly).toContain("→ по пн, пт в 08:00");
    expect(weekly).toContain('aria-pressed="true"');
    expect(formHtml({ kind: "daily", time: "07:30" }, {})).toContain('type="time"');
    expect(formHtml({ kind: "cron", cron: "0 8 * * mon" }, {})).toContain("→ по понедельникам в 08:00");
    expect(schedulePreview({ ...emptyForm(), kind: "weekly", weekdays: [] })).toBe("");
  });

  it("locks the name while editing", () => {
    const html = formHtml({ name: "nightly", command: "x" }, {}, true);
    expect(html).toContain("Изменить «nightly»");
    expect(html).toMatch(/<input[^>]*disabled=""[^>]*value="nightly"/);
    expect(html).toContain("Сохранить");
    expect(formHtml({}, {})).toContain("Создать задачу");
  });
});

describe("process rows", () => {
  const proc: AgentProcess = {
    id: "p3",
    chat_id: "abc",
    chat_title: "Сайт",
    command: "npm run dev",
    cwd: "/w",
    workspace: "/w",
    pid: 777,
    status: "running",
    running: true,
    exit_code: null,
    ports: [5173],
    started: new Date(2026, 9, 12, 13, 5).toISOString(),
    ended: null,
    uptime_s: 3300,
    last_line: "ready in 300 ms",
    log: "/w/.codeagents/processes/p3.log",
  };

  it("links ports and offers log and stop", () => {
    const html = renderToStaticMarkup(
      createElement(ProcessRowView, {
        proc,
        now: NOW,
        busy: false,
        logOpen: false,
        error: null,
        onKill: vi.fn(),
        onToggleLog: vi.fn(),
      }),
    );
    expect(html).toContain('href="http://localhost:5173"');
    expect(html).toContain("чат «Сайт»");
    expect(html).toContain("ready in 300 ms");
    expect(html).toContain("работает");
    expect(html).toContain("сегодня 13:05");
    expect(html).toContain("Остановить");
  });

  it("has no stop button once the process ended", () => {
    const html = renderToStaticMarkup(
      createElement(ProcessRowView, {
        proc: { ...proc, running: false, status: "exited", exit_code: 1, ports: [] },
        now: NOW,
        busy: false,
        logOpen: false,
        error: null,
        onKill: vi.fn(),
        onToggleLog: vi.fn(),
      }),
    );
    expect(html).toContain("завершён, код 1");
    expect(html).not.toContain("Остановить");
  });
});

describe("palette", () => {
  it("always offers «Фоновые задачи…»", () => {
    const open = vi.fn();
    const ctx = {
      groups: [],
      activeChatId: null,
      activeTitle: "",
      projectName: null,
      mode: "agent",
      model: "",
      modelGroups: [],
      themeSetting: "auto",
      allPlans: [],
      toolsByMode: null,
      reports: [],
      embedded: false,
      sidebarCollapsed: false,
      actions: new Proxy({ openBackground: open }, { get: (t, k) => (k in t ? t[k as "openBackground"] : vi.fn()) }),
    } as unknown as PaletteContext;
    const entry = buildPaletteCommands(ctx).find((c) => c.label === "Фоновые задачи…");
    expect(entry?.hint).toBe("расписание · процессы агентов");
    entry?.action?.();
    expect(open).toHaveBeenCalledOnce();
  });
});
