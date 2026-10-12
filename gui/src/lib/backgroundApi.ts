/** «Фоновые задачи»: scheduled jobs and agent background processes.
 *
 *  Backend: src/codeagents/surfaces/http/background_api.py (``/jobs*``,
 *  ``/processes*``). Pure helpers — the schedule humanizer, time formatting,
 *  the job form ⇄ API payload mapping and its validation — are exported for
 *  tests; ``BackgroundTasks.tsx`` only renders. */

import { plural, untilTime } from "./newsApi";

// ── types ────────────────────────────────────────────────────────────

export type JobStatus = "running" | "ok" | "failed" | "missed" | "stopped" | "never" | "off";

export type Job = {
  name: string;
  description: string;
  /** Legacy one-liner ("every 30m", "cron 0 2 * * *"). */
  schedule: string;
  every: string | null;
  every_seconds: number | null;
  cron: string | null;
  command: string;
  timeout: string | null;
  max_delay: string | null;
  cwd: string;
  enabled: boolean;
  status: JobStatus;
  running: boolean;
  last_status: string | null;
  last_started: string | null;
  last_finished: string | null;
  duration: number | null;
  exit_code: number | null;
  runs: number;
  failures: number;
  next_run: string | null;
  pid: number | null;
  running_since: string | null;
  log: string;
  last_error?: string;
};

export type SchedulerState = {
  installed: boolean;
  loaded: boolean;
  plist: string;
  interval: number | null;
};

export type JobsList = {
  jobs: Job[];
  running: number;
  launchd: SchedulerState;
  file: string;
};

export type AgentProcess = {
  id: string;
  chat_id: string | null;
  chat_title: string | null;
  command: string;
  cwd: string;
  workspace: string;
  pid: number;
  status: "running" | "exited" | "killed";
  running: boolean;
  exit_code: number | null;
  ports: number[];
  started: string | null;
  ended: string | null;
  uptime_s: number;
  last_line: string;
  log: string;
};

export type LogTail = { log: string; running: boolean; path?: string };

/** What the server said went wrong; ``field`` names the bad form field. */
export class BackgroundApiError extends Error {
  status: number;
  code: string;
  field: string | null;

  constructor(status: number, code: string, message: string, field: string | null = null) {
    super(message);
    this.name = "BackgroundApiError";
    this.status = status;
    this.code = code;
    this.field = field;
  }
}

// ── requests ─────────────────────────────────────────────────────────

async function json<T>(r: Response): Promise<T> {
  if (!r.ok) {
    let code = `http_${r.status}`;
    let message = `HTTP ${r.status}`;
    let field: string | null = null;
    try {
      const body = (await r.json()) as { error?: string; message?: string; field?: string };
      if (body.error) code = body.error;
      message = body.message || body.error || message;
      field = body.field ?? null;
    } catch {
      // keep the status code
    }
    throw new BackgroundApiError(r.status, code, message, field);
  }
  return (await r.json()) as T;
}

function send(base: string, method: string, path: string, body?: unknown): Promise<Response> {
  return fetch(`${base}${path}`, {
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body ?? {}),
  });
}

const enc = encodeURIComponent;

export async function fetchJobs(base: string): Promise<JobsList> {
  return json(await fetch(`${base}/jobs`));
}

export async function createJob(base: string, payload: JobPayload): Promise<Job> {
  return (await json<{ job: Job }>(await send(base, "POST", "/jobs", payload))).job;
}

export async function updateJob(base: string, name: string, patch: Partial<JobPayload>): Promise<Job> {
  return (await json<{ job: Job }>(await send(base, "PATCH", `/jobs/${enc(name)}`, patch))).job;
}

export async function deleteJob(base: string, name: string): Promise<void> {
  await json(await fetch(`${base}/jobs/${enc(name)}`, { method: "DELETE" }));
}

export async function runJob(base: string, name: string): Promise<Job> {
  return (await json<{ job: Job }>(await send(base, "POST", `/jobs/${enc(name)}/run`))).job;
}

export async function stopJob(base: string, name: string): Promise<Job> {
  return (await json<{ job: Job }>(await send(base, "POST", `/jobs/${enc(name)}/stop`))).job;
}

export async function fetchJobLog(base: string, name: string, lines = 200): Promise<LogTail> {
  return json(await fetch(`${base}/jobs/${enc(name)}/log?lines=${lines}`));
}

export async function setScheduler(base: string, installed: boolean): Promise<SchedulerState> {
  return json(await send(base, "POST", "/jobs/scheduler", { installed }));
}

export async function fetchProcesses(base: string): Promise<{ processes: AgentProcess[]; running: number }> {
  return json(await fetch(`${base}/processes`));
}

export async function fetchProcessLog(base: string, id: string, lines = 200): Promise<LogTail> {
  return json(await fetch(`${base}/processes/${enc(id)}/log?lines=${lines}`));
}

export async function killProcess(base: string, id: string): Promise<AgentProcess> {
  return (await json<{ process: AgentProcess }>(await send(base, "POST", `/processes/${enc(id)}/kill`))).process;
}

/** Running jobs + running agent processes (the header indicator). A side
 *  that fails to answer counts as 0. */
export async function fetchRunningCount(base: string): Promise<{ jobs: number; processes: number }> {
  const [jobs, procs] = await Promise.allSettled([fetchJobs(base), fetchProcesses(base)]);
  return {
    jobs: jobs.status === "fulfilled" ? jobs.value.running : 0,
    processes: procs.status === "fulfilled" ? procs.value.running : 0,
  };
}

// ── row actions ──────────────────────────────────────────────────────

export type JobAction = "run" | "stop" | "enable" | "disable" | "delete";

/** One row button → one request. Returns the updated job (null once deleted). */
export async function jobAction(base: string, action: JobAction, name: string): Promise<Job | null> {
  switch (action) {
    case "run":
      return runJob(base, name);
    case "stop":
      return stopJob(base, name);
    case "enable":
    case "disable":
      return updateJob(base, name, { enabled: action === "enable" });
    case "delete":
      await deleteJob(base, name);
      return null;
  }
}

/** Russian text for an action error (codes from manage.py; else the server's message). */
export function actionErrorText(error: unknown): string {
  if (error instanceof BackgroundApiError) {
    switch (error.code) {
      case "job_running":
        return "Задача сейчас выполняется — сначала остановите её.";
      case "job_not_running":
        return "Задача уже не выполняется.";
      case "job_not_found":
        return "Такой задачи больше нет.";
      case "process_not_found":
        return "Такого процесса больше нет.";
      default:
        return error.message;
    }
  }
  return error instanceof Error ? error.message : String(error);
}

// ── formatting ───────────────────────────────────────────────────────

const WEEKDAY_NAMES = ["sun", "mon", "tue", "wed", "thu", "fri", "sat"];
const WEEKDAY_SHORT = ["вс", "пн", "вт", "ср", "чт", "пт", "сб"];
const WEEKDAY_PLURAL = [
  "по воскресеньям",
  "по понедельникам",
  "по вторникам",
  "по средам",
  "по четвергам",
  "по пятницам",
  "по субботам",
];
/** Monday first, as in a Russian calendar. */
export const WEEK_ORDER = [1, 2, 3, 4, 5, 6, 0];
export const WEEKDAY_LABELS = WEEKDAY_SHORT;

const pad = (n: number) => String(n).padStart(2, "0");

/** 1800 → "каждые 30 мин", 3600 → "каждый час", 86400 → "каждый день". */
export function humanInterval(seconds: number): string {
  if (!(seconds > 0)) return "—";
  if (seconds % 86400 === 0) {
    const d = seconds / 86400;
    return d === 1 ? "каждый день" : `каждые ${d} ${plural(d, "день", "дня", "дней")}`;
  }
  if (seconds % 3600 === 0) {
    const h = seconds / 3600;
    return h === 1 ? "каждый час" : `каждые ${h} ч`;
  }
  if (seconds % 60 === 0) {
    const m = seconds / 60;
    return m === 1 ? "каждую минуту" : `каждые ${m} мин`;
  }
  return `каждые ${Math.round(seconds)} с`;
}

function cronNumber(text: string, names?: string[]): number | null {
  const t = text.toLowerCase();
  if (names) {
    const idx = names.indexOf(t.slice(0, 3));
    if (idx >= 0 && /^[a-z]+$/.test(t)) return idx;
  }
  return /^\d+$/.test(t) ? Number(t) : null;
}

/** "mon-fri" / "1,3,5" / "sun" → weekday numbers (0 = Sunday), or null. */
export function cronWeekdays(field: string): number[] | null {
  const days = new Set<number>();
  for (const part of field.split(",")) {
    if (!part || part.includes("/")) return null;
    const [a, b] = part.split("-");
    const start = cronNumber(a!, WEEKDAY_NAMES);
    const end = b === undefined ? start : cronNumber(b, WEEKDAY_NAMES);
    if (start === null || end === null || start > 7 || end > 7 || start > end) return null;
    for (let d = start; d <= end; d++) days.add(d % 7);
  }
  return [...days].sort((x, y) => x - y);
}

function cronList(field: string, max: number): number[] | null {
  const out: number[] = [];
  for (const part of field.split(",")) {
    if (!/^\d+$/.test(part)) return null;
    const n = Number(part);
    if (n > max) return null;
    out.push(n);
  }
  return out.sort((a, b) => a - b);
}

function joinRu(items: string[]): string {
  return items.length <= 1 ? (items[0] ?? "") : `${items.slice(0, -1).join(", ")} и ${items.at(-1)}`;
}

function weekdaysText(days: number[]): string {
  const key = days.join(",");
  if (key === "1,2,3,4,5") return "по будням";
  if (key === "0,6") return "по выходным";
  if (days.length === 7) return "каждый день";
  if (days.length === 1) return WEEKDAY_PLURAL[days[0]!]!;
  return `по ${WEEK_ORDER.filter((d) => days.includes(d)).map((d) => WEEKDAY_SHORT[d]).join(", ")}`;
}

const CRON_ALIASES: Record<string, string> = {
  "@hourly": "0 * * * *",
  "@daily": "0 0 * * *",
  "@midnight": "0 0 * * *",
  "@weekly": "0 0 * * 0",
  "@monthly": "0 0 1 * *",
};

/** Human Russian text for a cron expression, or the raw expression. */
export function humanCron(expr: string): string {
  const raw = expr.trim();
  const parts = (CRON_ALIASES[raw.toLowerCase()] ?? raw).split(/\s+/);
  if (parts.length !== 5) return `cron ${raw}`;
  const [min, hour, dom, mon, dow] = parts as [string, string, string, string, string];
  const fallback = `cron ${raw}`;
  if (mon !== "*") return fallback;
  const everyMin = /^\*\/(\d+)$/.exec(min);
  if (everyMin && hour === "*" && dom === "*" && dow === "*") return humanInterval(Number(everyMin[1]) * 60);
  const minutes = cronList(min, 59);
  if (!minutes || minutes.length !== 1) return fallback;
  const m = minutes[0]!;
  const everyHour = /^\*\/(\d+)$/.exec(hour);
  if (everyHour && m === 0 && dom === "*" && dow === "*") return humanInterval(Number(everyHour[1]) * 3600);
  if (hour === "*" && dom === "*" && dow === "*") return `каждый час в :${pad(m)}`;
  const hours = cronList(hour, 23);
  if (!hours) return fallback;
  const at = `в ${joinRu(hours.map((h) => `${pad(h)}:${pad(m)}`))}`;
  if (dom === "*" && dow === "*") return `каждый день ${at}`;
  if (dom === "*") {
    const days = cronWeekdays(dow);
    return days && days.length ? `${weekdaysText(days)} ${at}` : fallback;
  }
  if (dow === "*") {
    const dates = cronList(dom, 31);
    if (dates && dates.length === 1 && dates[0]! >= 1) return `каждый месяц ${dates[0]}-го ${at}`;
  }
  return fallback;
}

export function humanSchedule(job: Pick<Job, "every_seconds" | "cron" | "schedule">): string {
  if (job.every_seconds) return humanInterval(job.every_seconds);
  if (job.cron) return humanCron(job.cron);
  return job.schedule;
}

/** 2.3 → "2.3 с", 200 → "3 мин 20 с", 20924 → "5 ч 48 мин". */
export function formatDuration(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds)) return "";
  if (seconds < 10) return `${Math.round(seconds * 10) / 10} с`;
  if (seconds < 60) return `${Math.round(seconds)} с`;
  const total = Math.round(seconds);
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  if (h) return m ? `${h} ч ${m} мин` : `${h} ч`;
  return s ? `${m} мин ${s} с` : `${m} мин`;
}

/** "сегодня 14:10", "вчера 02:16", "завтра 02:00", else "12.10 08:01". */
export function whenText(iso: string | null | undefined, now: number = Date.now()): string {
  if (!iso) return "—";
  const t = Date.parse(iso);
  if (Number.isNaN(t)) return "—";
  const date = new Date(t);
  const clock = `${pad(date.getHours())}:${pad(date.getMinutes())}`;
  const day = (d: Date) => new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime();
  const diff = Math.round((day(date) - day(new Date(now))) / 86400000);
  if (diff === 0) return `сегодня ${clock}`;
  if (diff === -1) return `вчера ${clock}`;
  if (diff === 1) return `завтра ${clock}`;
  return `${pad(date.getDate())}.${pad(date.getMonth() + 1)} ${clock}`;
}

export { untilTime };

export type Tone = "running" | "ok" | "error" | "warn" | "muted";

export const STATUS_PILL: Record<JobStatus, { label: string; tone: Tone }> = {
  running: { label: "выполняется", tone: "running" },
  ok: { label: "ок", tone: "ok" },
  failed: { label: "ошибка", tone: "error" },
  missed: { label: "пропущено", tone: "warn" },
  stopped: { label: "остановлена", tone: "warn" },
  off: { label: "выключено", tone: "muted" },
  never: { label: "не запускалась", tone: "muted" },
};

export function statusPill(job: Pick<Job, "status" | "last_status">): { label: string; tone: Tone; title: string } {
  const pill = STATUS_PILL[job.status] ?? { label: job.status, tone: "muted" as Tone };
  let title = "";
  if (job.status === "failed" && job.last_status === "timeout") title = "превышено время ожидания";
  else if (job.status === "failed" && (job.last_status === "started" || job.last_status === "running"))
    title = "запуск прервался";
  else if (job.status === "off" && job.last_status) title = `последний запуск: ${job.last_status}`;
  return { ...pill, title };
}

/** "сегодня 14:10 · 1 мин 35 с · код 0" (or "идёт 3 мин" while running). */
export function lastRunText(job: Job, now: number = Date.now()): string {
  if (job.running) {
    const since = Date.parse(job.running_since ?? job.last_started ?? "");
    return Number.isNaN(since) ? "идёт" : `идёт ${formatDuration(Math.max(0, (now - since) / 1000))}`;
  }
  if (!job.last_started) return "—";
  const parts = [whenText(job.last_started, now)];
  if (job.duration !== null && job.duration !== undefined) parts.push(formatDuration(job.duration));
  if (job.exit_code !== null && job.exit_code !== undefined) parts.push(`код ${job.exit_code}`);
  return parts.join(" · ");
}

export function nextRunText(job: Job, now: number = Date.now()): string {
  if (!job.enabled || !job.next_run) return "—";
  return `${whenText(job.next_run, now)} (${untilTime(job.next_run, now)})`;
}

export function processStatusText(p: AgentProcess): string {
  if (p.status === "running") return "работает";
  if (p.status === "killed") return "остановлен";
  return p.exit_code === 0 || p.exit_code === null ? "завершён" : `завершён, код ${p.exit_code}`;
}

// ── the job form ─────────────────────────────────────────────────────

export type ScheduleKind = "interval" | "daily" | "weekly" | "cron";

export const SCHEDULE_KINDS: Array<{ id: ScheduleKind; label: string }> = [
  { id: "interval", label: "каждые N мин/ч" },
  { id: "daily", label: "каждый день в HH:MM" },
  { id: "weekly", label: "по дням недели в HH:MM" },
  { id: "cron", label: "cron" },
];

export type JobForm = {
  name: string;
  description: string;
  command: string;
  kind: ScheduleKind;
  intervalValue: string;
  intervalUnit: "m" | "h";
  time: string;
  /** 0 = Sunday … 6 = Saturday (cron numbering). */
  weekdays: number[];
  cron: string;
  timeout: string;
  enabled: boolean;
};

/** Form fields that can carry an error (server ``field`` names map onto them). */
export type FormField = "name" | "description" | "command" | "schedule" | "timeout" | "form";
export type FormErrors = Partial<Record<FormField, string>>;

export type JobPayload = {
  name?: string;
  description: string;
  command: string;
  every: string | null;
  cron: string | null;
  timeout: string | null;
  enabled: boolean;
};

export function emptyForm(): JobForm {
  return {
    name: "",
    description: "",
    command: "",
    kind: "interval",
    intervalValue: "30",
    intervalUnit: "m",
    time: "08:00",
    weekdays: [1],
    cron: "",
    timeout: "1h",
    enabled: true,
  };
}

/** The edit form for an existing job: the schedule in the simplest kind that fits. */
export function formFromJob(job: Job): JobForm {
  const form: JobForm = {
    ...emptyForm(),
    name: job.name,
    description: job.description,
    command: job.command,
    timeout: job.timeout ?? "0",
    enabled: job.enabled,
  };
  if (job.every_seconds) {
    const s = job.every_seconds;
    if (s % 3600 === 0) return { ...form, kind: "interval", intervalValue: String(s / 3600), intervalUnit: "h" };
    // Whole minutes; anything else ("90s") shows as a fraction to correct.
    return { ...form, kind: "interval", intervalValue: String(s / 60), intervalUnit: "m" };
  }
  const cron = job.cron ?? "";
  const parts = cron.trim().split(/\s+/);
  if (parts.length === 5) {
    const [min, hour, dom, mon, dow] = parts as [string, string, string, string, string];
    if (/^\d+$/.test(min) && /^\d+$/.test(hour) && dom === "*" && mon === "*" && Number(min) < 60 && Number(hour) < 24) {
      const time = `${pad(Number(hour))}:${pad(Number(min))}`;
      if (dow === "*") return { ...form, kind: "daily", time };
      const days = cronWeekdays(dow);
      if (days && days.length) return { ...form, kind: "weekly", time, weekdays: days };
    }
  }
  return { ...form, kind: "cron", cron };
}

const NAME_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/;
const DURATION_RE = /^\d+(\.\d+)?\s*(s|sec|m|min|h|hr|d|day|w)?s?$/i;
const TIME_RE = /^([01]?\d|2[0-3]):([0-5]\d)$/;

/** Validate the form like the server would; returns the payload or per-field errors. */
export function formToPayload(
  form: JobForm,
  { editing = false }: { editing?: boolean } = {},
): { payload: JobPayload; errors: null } | { payload: null; errors: FormErrors } {
  const errors: FormErrors = {};
  const name = form.name.trim();
  if (!editing) {
    if (!name) errors.name = "Укажите имя задачи.";
    else if (!NAME_RE.test(name))
      errors.name = "Имя — латиница, цифры, «-», «_» или «.», начинается с буквы или цифры.";
    else if (name.toLowerCase() === "scheduler") errors.name = "Это имя зарезервировано.";
  }
  const command = form.command.trim();
  if (!command) errors.command = "Укажите команду.";

  let every: string | null = null;
  let cron: string | null = null;
  const time = TIME_RE.exec(form.time.trim());
  switch (form.kind) {
    case "interval": {
      const n = Number(form.intervalValue);
      if (!Number.isInteger(n) || n < 1) errors.schedule = "Интервал — целое число больше нуля.";
      else every = `${n}${form.intervalUnit}`;
      break;
    }
    case "daily":
    case "weekly": {
      if (!time) {
        errors.schedule = "Время — в формате ЧЧ:ММ, например 07:30.";
        break;
      }
      const [h, m] = [Number(time[1]), Number(time[2])];
      if (form.kind === "daily") cron = `${m} ${h} * * *`;
      else if (form.weekdays.length === 0) errors.schedule = "Выберите хотя бы один день недели.";
      else cron = `${m} ${h} * * ${[...form.weekdays].sort((a, b) => a - b).join(",")}`;
      break;
    }
    case "cron": {
      const expr = form.cron.trim().replace(/\s+/g, " ");
      if (!expr) errors.schedule = "Укажите выражение cron, например «30 7 * * *».";
      else if (!expr.startsWith("@") && expr.split(" ").length !== 5)
        errors.schedule = "В cron пять полей: минута час день месяц день-недели.";
      else cron = expr;
      break;
    }
  }

  const timeout = form.timeout.trim();
  if (timeout && timeout !== "0" && !DURATION_RE.test(timeout))
    errors.timeout = "Тайм-аут — длительность вроде 30m, 2h или 0 (без ограничения).";

  if (Object.keys(errors).length) return { payload: null, errors };
  const payload: JobPayload = {
    description: form.description.trim(),
    command,
    every,
    cron,
    timeout: timeout || null,
    enabled: form.enabled,
  };
  if (!editing) payload.name = name;
  return { payload, errors: null };
}

/** Server error → the form field it belongs to (``every`` / ``cron`` → schedule). */
export function errorsFromApi(error: unknown): FormErrors {
  if (error instanceof BackgroundApiError) {
    if (error.code === "job_exists") return { name: "Задача с таким именем уже есть." };
    const field = error.field;
    if (field === "name" || field === "description" || field === "command" || field === "timeout")
      return { [field]: error.message };
    if (field === "every" || field === "cron") return { schedule: error.message };
    return { form: actionErrorText(error) };
  }
  return { form: error instanceof Error ? error.message : String(error) };
}

/** Create or update from the form: client checks first, then the server's. */
export async function submitJobForm(
  base: string,
  form: JobForm,
  editing: string | null,
): Promise<{ ok: true; job: Job } | { ok: false; errors: FormErrors }> {
  const checked = formToPayload(form, { editing: editing !== null });
  if (checked.errors) return { ok: false, errors: checked.errors };
  try {
    const job = editing ? await updateJob(base, editing, checked.payload) : await createJob(base, checked.payload);
    return { ok: true, job };
  } catch (e) {
    return { ok: false, errors: errorsFromApi(e) };
  }
}

/** "1 задача и 2 процесса" for the indicator's tooltip. */
export function runningSummary(jobs: number, processes: number): string {
  const parts: string[] = [];
  if (jobs) parts.push(`${jobs} ${plural(jobs, "задача", "задачи", "задач")}`);
  if (processes) parts.push(`${processes} ${plural(processes, "процесс", "процесса", "процессов")}`);
  return parts.length ? `Работает: ${parts.join(" и ")}` : "Фоновых задач нет";
}
