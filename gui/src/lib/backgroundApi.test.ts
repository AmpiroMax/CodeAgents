import { afterEach, describe, expect, it, vi } from "vitest";
import {
  BackgroundApiError,
  actionErrorText,
  createJob,
  emptyForm,
  errorsFromApi,
  fetchRunningCount,
  formFromJob,
  formToPayload,
  formatDuration,
  humanCron,
  humanInterval,
  humanSchedule,
  jobAction,
  killProcess,
  lastRunText,
  nextRunText,
  runningSummary,
  setScheduler,
  statusPill,
  submitJobForm,
  whenText,
  type Job,
  type JobForm,
} from "./backgroundApi";

const NOW = new Date(2026, 9, 12, 14, 0, 0).getTime(); // Mon 12 Oct 2026 14:00 local

function local(day: number, h: number, m = 0): string {
  return new Date(2026, 9, day, h, m).toISOString();
}

function job(over: Partial<Job> = {}): Job {
  return {
    name: "fetch",
    description: "",
    schedule: "every 30m",
    every: "30m",
    every_seconds: 1800,
    cron: null,
    command: "codeagents news fetch",
    timeout: "20m",
    max_delay: null,
    cwd: "",
    enabled: true,
    status: "ok",
    running: false,
    last_status: "ok",
    last_started: local(12, 13, 30),
    last_finished: local(12, 13, 31),
    duration: 95,
    exit_code: 0,
    runs: 3,
    failures: 0,
    next_run: local(12, 14, 30),
    pid: null,
    running_since: null,
    log: "/x/fetch.log",
    ...over,
  };
}

function reply(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}

afterEach(() => vi.unstubAllGlobals());

describe("schedule humanizer", () => {
  it("says intervals in Russian", () => {
    expect(humanInterval(1800)).toBe("каждые 30 мин");
    expect(humanInterval(60)).toBe("каждую минуту");
    expect(humanInterval(3600)).toBe("каждый час");
    expect(humanInterval(7200)).toBe("каждые 2 ч");
    expect(humanInterval(5400)).toBe("каждые 90 мин");
    expect(humanInterval(86400)).toBe("каждый день");
    expect(humanInterval(2 * 86400)).toBe("каждые 2 дня");
    expect(humanInterval(90)).toBe("каждые 90 с");
  });

  it("reads common cron shapes", () => {
    expect(humanCron("30 7 * * *")).toBe("каждый день в 07:30");
    expect(humanCron("0 8 * * mon")).toBe("по понедельникам в 08:00");
    expect(humanCron("0 8 * * 1")).toBe("по понедельникам в 08:00");
    expect(humanCron("0 2 * * 7")).toBe("по воскресеньям в 02:00");
    expect(humanCron("15 9 * * mon-fri")).toBe("по будням в 09:15");
    expect(humanCron("0 10 * * sat,sun")).toBe("по выходным в 10:00");
    expect(humanCron("0 9 * * 1,3,5")).toBe("по пн, ср, пт в 09:00");
    expect(humanCron("0 9,18 * * *")).toBe("каждый день в 09:00 и 18:00");
    expect(humanCron("5 * * * *")).toBe("каждый час в :05");
    expect(humanCron("*/15 * * * *")).toBe("каждые 15 мин");
    expect(humanCron("0 */6 * * *")).toBe("каждые 6 ч");
    expect(humanCron("0 3 1 * *")).toBe("каждый месяц 1-го в 03:00");
    expect(humanCron("@daily")).toBe("каждый день в 00:00");
  });

  it("falls back to the raw expression", () => {
    expect(humanCron("0 2 1-7 * mon")).toBe("cron 0 2 1-7 * mon");
    expect(humanCron("0 0 1 jan *")).toBe("cron 0 0 1 jan *");
    expect(humanCron("*/5 9-17 * * *")).toBe("cron */5 9-17 * * *");
    expect(humanCron("garbage")).toBe("cron garbage");
    expect(humanSchedule({ every_seconds: null, cron: null, schedule: "every 1h" })).toBe("every 1h");
    expect(humanSchedule(job({ every_seconds: null, cron: "0 2 * * *" }))).toBe("каждый день в 02:00");
  });
});

describe("formatting", () => {
  it("formats durations and times", () => {
    expect(formatDuration(2.34)).toBe("2.3 с");
    expect(formatDuration(45)).toBe("45 с");
    expect(formatDuration(200)).toBe("3 мин 20 с");
    expect(formatDuration(20924.3)).toBe("5 ч 48 мин");
    expect(formatDuration(null)).toBe("");
    expect(whenText(local(12, 14, 10), NOW)).toBe("сегодня 14:10");
    expect(whenText(local(11, 2, 16), NOW)).toBe("вчера 02:16");
    expect(whenText(local(13, 2), NOW)).toBe("завтра 02:00");
    expect(whenText(local(9, 8, 1), NOW)).toBe("09.10 08:01");
    expect(whenText(null, NOW)).toBe("—");
  });

  it("describes the last and next run", () => {
    expect(lastRunText(job(), NOW)).toBe("сегодня 13:30 · 1 мин 35 с · код 0");
    const running = job({ running: true, status: "running", running_since: new Date(NOW - 125_000).toISOString() });
    expect(lastRunText(running, NOW)).toBe("идёт 2 мин 5 с");
    expect(lastRunText(job({ last_started: null }), NOW)).toBe("—");
    expect(nextRunText(job(), NOW)).toBe("сегодня 14:30 (через 30 мин)");
    expect(nextRunText(job({ enabled: false }), NOW)).toBe("—");
  });

  it("labels statuses with pills", () => {
    expect(statusPill(job({ status: "running" }))).toMatchObject({ label: "выполняется", tone: "running" });
    expect(statusPill(job({ status: "ok" }))).toMatchObject({ label: "ок", tone: "ok" });
    expect(statusPill(job({ status: "failed", last_status: "timeout" }))).toEqual({
      label: "ошибка",
      tone: "error",
      title: "превышено время ожидания",
    });
    expect(statusPill(job({ status: "missed" })).label).toBe("пропущено");
    expect(statusPill(job({ status: "off" })).label).toBe("выключено");
    expect(statusPill(job({ status: "never", last_status: null })).label).toBe("не запускалась");
    expect(statusPill(job({ status: "stopped" })).label).toBe("остановлена");
    expect(runningSummary(1, 2)).toBe("Работает: 1 задача и 2 процесса");
    expect(runningSummary(0, 5)).toBe("Работает: 5 процессов");
  });
});

describe("job form", () => {
  const base: JobForm = { ...emptyForm(), name: "backup", command: "tar czf x.tgz notes" };

  it("maps each schedule kind to every / cron", () => {
    expect(formToPayload(base).payload).toEqual({
      name: "backup",
      description: "",
      command: "tar czf x.tgz notes",
      every: "30m",
      cron: null,
      timeout: "1h",
      enabled: true,
    });
    expect(formToPayload({ ...base, intervalValue: "2", intervalUnit: "h" }).payload?.every).toBe("2h");
    expect(formToPayload({ ...base, kind: "daily", time: "07:30" }).payload).toMatchObject({
      every: null,
      cron: "30 7 * * *",
    });
    expect(formToPayload({ ...base, kind: "weekly", time: "08:00", weekdays: [5, 1] }).payload?.cron).toBe(
      "0 8 * * 1,5",
    );
    expect(formToPayload({ ...base, kind: "cron", cron: " 0  2 * * * " }).payload?.cron).toBe("0 2 * * *");
    expect(formToPayload({ ...base, timeout: "" }).payload?.timeout).toBeNull();
    // Editing never sends the name (it cannot change).
    expect(formToPayload(base, { editing: true }).payload).not.toHaveProperty("name");
  });

  it("reports client-side errors per field", () => {
    const bad = formToPayload({ ...emptyForm(), name: "bad name", intervalValue: "0", timeout: "soon" });
    expect(bad.payload).toBeNull();
    expect(Object.keys(bad.errors ?? {}).sort()).toEqual(["command", "name", "schedule", "timeout"]);
    expect(formToPayload({ ...base, kind: "weekly", weekdays: [] }).errors?.schedule).toBe(
      "Выберите хотя бы один день недели.",
    );
    expect(formToPayload({ ...base, kind: "daily", time: "25:00" }).errors?.schedule).toContain("ЧЧ:ММ");
    expect(formToPayload({ ...base, kind: "cron", cron: "0 2 * *" }).errors?.schedule).toContain("пять полей");
    expect(formToPayload({ ...base, name: "scheduler" }).errors?.name).toBe("Это имя зарезервировано.");
    expect(formToPayload({ ...base, name: "" }, { editing: true }).errors).toBeNull();
  });

  it("opens a job in the simplest schedule kind", () => {
    expect(formFromJob(job())).toMatchObject({ kind: "interval", intervalValue: "30", intervalUnit: "m", timeout: "20m" });
    expect(formFromJob(job({ every_seconds: 7200 }))).toMatchObject({ intervalValue: "2", intervalUnit: "h" });
    expect(formFromJob(job({ every_seconds: null, cron: "30 7 * * *" }))).toMatchObject({ kind: "daily", time: "07:30" });
    expect(formFromJob(job({ every_seconds: null, cron: "0 8 * * mon" }))).toMatchObject({
      kind: "weekly",
      time: "08:00",
      weekdays: [1],
    });
    expect(formFromJob(job({ every_seconds: null, cron: "0 2 1-7 * *" }))).toMatchObject({
      kind: "cron",
      cron: "0 2 1-7 * *",
    });
    expect(formFromJob(job({ timeout: null })).timeout).toBe("0");
    // Round trip: an unchanged daily job saves the same cron.
    const form = formFromJob(job({ every_seconds: null, cron: "30 7 * * *" }));
    expect(formToPayload(form, { editing: true }).payload?.cron).toBe("30 7 * * *");
  });

  it("maps server errors onto form fields", () => {
    expect(errorsFromApi(new BackgroundApiError(400, "invalid_job", "cron: bad", "cron"))).toEqual({
      schedule: "cron: bad",
    });
    expect(errorsFromApi(new BackgroundApiError(400, "invalid_job", "every: bad", "every"))).toEqual({
      schedule: "every: bad",
    });
    expect(errorsFromApi(new BackgroundApiError(409, "job_exists", "taken", "name"))).toEqual({
      name: "Задача с таким именем уже есть.",
    });
    expect(errorsFromApi(new BackgroundApiError(400, "invalid_job", "env must map", "env"))).toEqual({
      form: "env must map",
    });
    expect(errorsFromApi(new Error("offline"))).toEqual({ form: "offline" });
  });
});

describe("requests", () => {
  it("creates a job and turns a 400 into field errors", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(reply({ job: job({ name: "backup" }) }, 201))
      .mockResolvedValueOnce(
        reply({ error: "invalid_job", field: "command", message: "command is required" }, 400),
      );
    vi.stubGlobal("fetch", fetchMock);
    const form: JobForm = { ...emptyForm(), name: "backup", command: "true", kind: "daily", time: "07:30" };
    const ok = await submitJobForm("http://h", form, null);
    expect(ok).toMatchObject({ ok: true, job: { name: "backup" } });
    const [url, init] = fetchMock.mock.calls[0]!;
    expect(url).toBe("http://h/jobs");
    expect(init.method).toBe("POST");
    expect(JSON.parse(init.body)).toMatchObject({ name: "backup", cron: "30 7 * * *", every: null });

    const failed = await submitJobForm("http://h", form, "backup");
    expect(failed).toEqual({ ok: false, errors: { command: "command is required" } });
    expect(fetchMock.mock.calls[1]![0]).toBe("http://h/jobs/backup");
    expect(fetchMock.mock.calls[1]![1].method).toBe("PATCH");
  });

  it("does not call the server when the form is invalid", async () => {
    const fetchMock = vi.fn();
    vi.stubGlobal("fetch", fetchMock);
    const result = await submitJobForm("", { ...emptyForm(), name: "x" }, null);
    expect(result).toEqual({ ok: false, errors: { command: "Укажите команду." } });
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("sends one request per row action", async () => {
    const fetchMock = vi.fn(async (_url: string, init?: RequestInit) => {
      if (init?.method === "DELETE") return reply({ deleted: "a b" });
      return reply({ job: job() });
    });
    vi.stubGlobal("fetch", fetchMock);
    await jobAction("http://h", "run", "a b");
    await jobAction("http://h", "stop", "a b");
    await jobAction("http://h", "disable", "a b");
    expect(await jobAction("http://h", "delete", "a b")).toBeNull();
    const calls = fetchMock.mock.calls.map(([url, init]) => `${init?.method ?? "GET"} ${url}`);
    expect(calls).toEqual([
      "POST http://h/jobs/a%20b/run",
      "POST http://h/jobs/a%20b/stop",
      "PATCH http://h/jobs/a%20b",
      "DELETE http://h/jobs/a%20b",
    ]);
    expect(JSON.parse(fetchMock.mock.calls[2]![1]!.body as string)).toEqual({ enabled: false });
  });

  it("explains conflicts in Russian", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => reply({ error: "job_running", message: "fetch is running; stop it first" }, 409)),
    );
    const error = await jobAction("", "delete", "fetch").catch((e: unknown) => e);
    expect(error).toBeInstanceOf(BackgroundApiError);
    expect((error as BackgroundApiError).status).toBe(409);
    expect(actionErrorText(error)).toBe("Задача сейчас выполняется — сначала остановите её.");
    expect(actionErrorText(new BackgroundApiError(400, "invalid_job", "plain"))).toBe("plain");
  });

  it("toggles the scheduler, kills processes and counts what runs", async () => {
    const fetchMock = vi.fn(async (url: string, _init?: RequestInit) => {
      if (url.endsWith("/jobs/scheduler")) return reply({ installed: true, loaded: true, plist: "p", interval: 900 });
      if (url.endsWith("/kill")) return reply({ process: { id: "p1", status: "killed" } });
      if (url.endsWith("/jobs")) return reply({ jobs: [], running: 2, launchd: {}, file: "" });
      return reply({ error: "boom" }, 500);
    });
    vi.stubGlobal("fetch", fetchMock);
    expect(await setScheduler("", true)).toMatchObject({ loaded: true });
    expect(JSON.parse(fetchMock.mock.calls[0]![1]!.body as string)).toEqual({ installed: true });
    expect(await killProcess("", "p1")).toMatchObject({ status: "killed" });
    expect(fetchMock.mock.calls[1]![0]).toBe("/processes/p1/kill");
    // /processes failing still leaves the jobs count.
    expect(await fetchRunningCount("")).toEqual({ jobs: 2, processes: 0 });
  });

  it("creates through createJob with the JSON body", async () => {
    const fetchMock = vi.fn(async () => reply({ job: job({ name: "n" }) }, 201));
    vi.stubGlobal("fetch", fetchMock);
    const created = await createJob("", {
      name: "n",
      description: "",
      command: "true",
      every: "1h",
      cron: null,
      timeout: null,
      enabled: false,
    });
    expect(created.name).toBe("n");
    expect((fetchMock.mock.calls[0] as unknown[])[0]).toBe("/jobs");
  });
});
