import { OverlayPanel } from "./OverlayPanel";
import { useCallback, useEffect, useRef, useState, type ComponentProps, type ReactNode } from "react";
import { Button, Tabs } from "../design-system/primitives";
import {
  SCHEDULE_KINDS,
  WEEK_ORDER,
  WEEKDAY_LABELS,
  actionErrorText,
  emptyForm,
  fetchJobLog,
  fetchJobs,
  fetchProcessLog,
  fetchProcesses,
  formFromJob,
  humanCron,
  humanInterval,
  humanSchedule,
  jobAction,
  killProcess,
  lastRunText,
  nextRunText,
  processStatusText,
  setScheduler,
  statusPill,
  submitJobForm,
  whenText,
  type AgentProcess,
  type FormErrors,
  type Job,
  type JobAction,
  type JobForm,
  type JobsList,
  type LogTail,
  type SchedulerState,
  type ScheduleKind,
} from "../lib/backgroundApi";
import "./BackgroundTasks.css";

const POLL_MS = 3000;
const LOG_POLL_MS = 2500;

type Tab = "jobs" | "processes";

function errorText(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}

/** Lists ignore stale responses and pause scheduled reads while hidden. Log
 * tails keep polling while live and display each response as it arrives. */
function usePoll<T>(load: () => Promise<T>, intervalMs: number | null, log = false) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const loadRef = useRef(load);
  loadRef.current = load;
  const attempt = useRef(0);
  const generation = useRef(0);

  const refresh = useCallback(() => {
    const n = ++attempt.current;
    const scope = generation.current;
    const current = () => scope === generation.current && (log || n === attempt.current);
    return loadRef.current().then((value) => {
      if (!current()) return;
      setData(value);
      setError(null);
    }).catch((e: unknown) => {
      if (current()) setError(log ? actionErrorText(e) : errorText(e));
    });
  }, [log]);

  useEffect(() => {
    void refresh();
    const timer = intervalMs === null ? undefined : window.setInterval(() => {
      if (log || typeof document === "undefined" || !document.hidden) void refresh();
    }, intervalMs);
    return () => {
      generation.current += 1;
      if (timer !== undefined) window.clearInterval(timer);
    };
  }, [intervalMs, log, refresh]);

  return { data, error, refresh };
}

// ── shared pieces ────────────────────────────────────────────────────

export function Switch({
  checked,
  disabled,
  label,
  onChange,
}: {
  checked: boolean;
  disabled?: boolean;
  label: string;
  onChange: (value: boolean) => void;
}) {
  return (
    <label className={`bg-switch${disabled ? " disabled" : ""}`} title={label}>
      <input
        aria-label={label}
        checked={checked}
        disabled={disabled}
        onChange={(e) => onChange(e.target.checked)}
        role="switch"
        type="checkbox"
      />
      <span aria-hidden className="bg-switch-track" />
    </label>
  );
}

/** Tail of a log; re-read every few seconds while ``live``. */
function LogView({ load, live }: { load: () => Promise<LogTail>; live: boolean }) {
  const { data: text, error } = usePoll(() => load().then((tail) => tail.log), live ? LOG_POLL_MS : null, true);
  const preRef = useRef<HTMLPreElement | null>(null);

  useEffect(() => {
    const pre = preRef.current;
    if (pre) pre.scrollTop = pre.scrollHeight;
  }, [text]);

  if (error) return <div className="modal-error">Не удалось прочитать лог: {error}</div>;
  if (text === null) return <div className="news-hint bg-log-empty">Загрузка лога…</div>;
  if (!text.trim()) return <div className="news-hint bg-log-empty">Лог пуст.</div>;
  return (
    <pre className="bg-log" ref={preRef}>
      {text}
    </pre>
  );
}

// ── scheduled jobs ───────────────────────────────────────────────────

function SchedulerBanner({ base, state, onChanged }: { base: string; state: SchedulerState; onChanged: () => void }) {
  const { busy, error, run } = useBackgroundAction();
  const on = state.loaded;
  const minutes = Math.round((state.interval ?? 900) / 60);
  return (
    <div className={`bg-banner ${on ? "on" : "off"}`} role="status">
      <Switch checked={on} disabled={busy} label="Расписание" onChange={(value) => run(() => setScheduler(base, value).then(onChanged))} />
      <div className="bg-banner-text">
        <strong>{on ? "Расписание включено" : "Расписание выключено"}</strong>
        <span className="news-hint">
          {on
            ? `launchd проверяет задачи каждые ${minutes} мин; пропущенные во сне запуски догоняются при пробуждении.`
            : state.installed
              ? "Агент launchd установлен, но не загружен: задачи запускаются только вручную."
              : "Агент launchd не установлен: задачи запускаются только вручную."}
        </span>
        {error ? <span className="modal-error">{error}</span> : null}
      </div>
    </div>
  );
}

function FieldError({ message }: { message?: string }) {
  return message ? (
    <span className="bg-field-error" role="alert">
      {message}
    </span>
  ) : null;
}

/** Preview of what the form's schedule means, in words. */
export function schedulePreview(form: JobForm): string {
  switch (form.kind) {
    case "interval": {
      const n = Number(form.intervalValue);
      return Number.isInteger(n) && n > 0 ? humanInterval(n * (form.intervalUnit === "h" ? 3600 : 60)) : "";
    }
    case "daily":
    case "weekly": {
      const [h, m] = form.time.split(":").map(Number);
      if (h === undefined || m === undefined || Number.isNaN(h) || Number.isNaN(m)) return "";
      if (form.kind === "daily") return humanCron(`${m} ${h} * * *`);
      return form.weekdays.length ? humanCron(`${m} ${h} * * ${form.weekdays.join(",")}`) : "";
    }
    case "cron":
      return form.cron.trim() ? humanCron(form.cron) : "";
  }
}

/** The new / edit job form (controlled; errors come from the parent). */
function JobTextField({
  label, value, error, onChange, help, wide, inputClass = "", ...input
}: {
  label: string;
  value: string;
  error?: string;
  onChange: (value: string) => void;
  help?: string;
  wide?: boolean;
  inputClass?: string;
  disabled?: boolean;
  placeholder: string;
  spellCheck?: boolean;
}) {
  return (
    <label className={wide ? "field bg-span" : "field"}>
      <span className="field-label">{label}</span>
      <input
        {...input}
        aria-invalid={!!error}
        className={inputClass ? `field-input ${inputClass}` : "field-input"}
        onChange={(e) => onChange(e.target.value)}
        value={value}
      />
      {help && <span className="field-help">{help}</span>}
      <FieldError message={error} />
    </label>
  );
}

export function JobFormView({
  form,
  errors,
  busy,
  editing,
  onChange,
  onSubmit,
  onCancel,
}: {
  form: JobForm;
  errors: FormErrors;
  busy: boolean;
  editing: boolean;
  onChange: (patch: Partial<JobForm>) => void;
  onSubmit: () => void;
  onCancel: () => void;
}) {
  const textField = (
    key: "name" | "description" | "command" | "timeout",
    props: Omit<ComponentProps<typeof JobTextField>, "value" | "error" | "onChange">,
  ) => <JobTextField {...props} value={form[key]} error={errors[key]} onChange={(value) => onChange({ [key]: value })} />;
  const preview = schedulePreview(form);
  const toggleDay = (day: number) =>
    onChange({
      weekdays: form.weekdays.includes(day) ? form.weekdays.filter((d) => d !== day) : [...form.weekdays, day],
    });
  return (
    <form
      aria-label={editing ? `Изменить задачу ${form.name}` : "Новая задача"}
      className="bg-form"
      onSubmit={(e) => {
        e.preventDefault();
        onSubmit();
      }}
    >
      <div className="bg-form-title">{editing ? `Изменить «${form.name}»` : "Новая задача"}</div>
      <div className="bg-form-grid">
        {textField("name", {
          label: "Имя", disabled: editing, placeholder: "backup-notes", spellCheck: false, inputClass: "mono",
        })}
        {textField("description", { label: "Описание", placeholder: "Что делает задача" })}
        {textField("command", {
          label: "Команда",
          placeholder: "codeagents news fetch",
          spellCheck: false,
          inputClass: "mono",
          help: "Выполняется через /bin/sh в папке CodeAgents; «codeagents» в начале — из его окружения.",
          wide: true,
        })}
        <div className="field bg-span">
          <span className="field-label">Расписание</span>
          <div className="bg-schedule">
            <select
              aria-label="Тип расписания"
              className="news-select"
              onChange={(e) => onChange({ kind: e.target.value as ScheduleKind })}
              value={form.kind}
            >
              {SCHEDULE_KINDS.map((k) => (
                <option key={k.id} value={k.id}>
                  {k.label}
                </option>
              ))}
            </select>
            {form.kind === "interval" ? (
              <>
                <span className="news-hint">каждые</span>
                <input
                  aria-label="Интервал"
                  className="field-input bg-narrow"
                  min="1"
                  onChange={(e) => onChange({ intervalValue: e.target.value })}
                  type="number"
                  value={form.intervalValue}
                />
                <select
                  aria-label="Единица интервала"
                  className="news-select"
                  onChange={(e) => onChange({ intervalUnit: e.target.value as "m" | "h" })}
                  value={form.intervalUnit}
                >
                  <option value="m">мин</option>
                  <option value="h">ч</option>
                </select>
              </>
            ) : null}
            {form.kind === "weekly" ? (
              <span aria-label="Дни недели" className="bg-days" role="group">
                {WEEK_ORDER.map((day) => (
                  <button
                    aria-pressed={form.weekdays.includes(day)}
                    className={form.weekdays.includes(day) ? "active" : ""}
                    key={day}
                    onClick={() => toggleDay(day)}
                    type="button"
                  >
                    {WEEKDAY_LABELS[day]}
                  </button>
                ))}
              </span>
            ) : null}
            {form.kind === "daily" || form.kind === "weekly" ? (
              <>
                <span className="news-hint">в</span>
                <input
                  aria-label="Время"
                  className="field-input bg-narrow"
                  onChange={(e) => onChange({ time: e.target.value })}
                  type="time"
                  value={form.time}
                />
              </>
            ) : null}
            {form.kind === "cron" ? (
              <input
                aria-label="Выражение cron"
                className="field-input mono"
                onChange={(e) => onChange({ cron: e.target.value })}
                placeholder="30 7 * * *"
                spellCheck={false}
                value={form.cron}
              />
            ) : null}
          </div>
          {preview ? <span className="field-help">→ {preview}</span> : null}
          {form.kind === "cron" ? (
            <span className="field-help">минута час день месяц день-недели, местное время</span>
          ) : null}
          <FieldError message={errors.schedule} />
        </div>
        {textField("timeout", {
          label: "Тайм-аут",
          placeholder: "1h",
          spellCheck: false,
          inputClass: "mono bg-narrow",
          help: "например 20m или 2h; 0 — без ограничения",
        })}
        <label className="bg-check">
          <input checked={form.enabled} onChange={(e) => onChange({ enabled: e.target.checked })} type="checkbox" />
          включена (запускать по расписанию)
        </label>
      </div>
      {errors.form ? (
        <div className="modal-error" role="alert">
          {errors.form}
        </div>
      ) : null}
      <div className="bg-form-actions">
        <Button disabled={busy} onClick={onCancel} type="button" variant="ghost">
          Отмена
        </Button>
        <Button disabled={busy} type="submit" variant="primary">
          {editing ? "Сохранить" : "Создать задачу"}
        </Button>
      </div>
    </form>
  );
}

function JobFormPanel({
  base,
  job,
  onClose,
  onSaved,
}: {
  base: string;
  job: Job | null;
  onClose: () => void;
  onSaved: () => void;
}) {
  const Row = job ? "li" : "div";
  const [form, setForm] = useState<JobForm>(() => (job ? formFromJob(job) : emptyForm()));
  const [errors, setErrors] = useState<FormErrors>({});
  const [busy, setBusy] = useState(false);
  const submit = () => {
    setBusy(true);
    void submitJobForm(base, form, job?.name ?? null)
      .then((result) => {
        if (result.ok) {
          onClose();
          onSaved();
        } else {
          setErrors(result.errors);
        }
      })
      .finally(() => setBusy(false));
  };
  return (
    <Row className="bg-row editing">
      <JobFormView
        busy={busy}
        editing={!!job}
        errors={errors}
        form={form}
        onCancel={onClose}
        onChange={(patch) => {
          setForm((cur) => ({ ...cur, ...patch }));
          // An edited field's error is stale; the rest stay until the next submit.
          setErrors((cur) => {
            const next = { ...cur };
            for (const key of Object.keys(patch)) {
              const field = ["kind", "intervalValue", "intervalUnit", "time", "weekdays", "cron"].includes(key)
                ? "schedule"
                : key;
              delete next[field as keyof FormErrors];
            }
            return next;
          });
        }}
        onSubmit={submit}
      />
    </Row>
  );
}

type TaskRowState = { busy: boolean; logOpen: boolean; error: string | null; onToggleLog: () => void };

function TaskCell({ label, title, children }: { label: string; title?: string; children: ReactNode }) {
  return (
    <div className="bg-cell" title={title}>
      <span className="bg-label">{label}</span>
      {children}
    </div>
  );
}

function TaskRow({
  disabled, status, process, controls, confirmation, error, tail, children,
}: {
  disabled: boolean;
  status: string;
  process?: boolean;
  controls: ReactNode;
  confirmation?: ReactNode;
  error: string | null;
  tail?: ReactNode;
  children: ReactNode;
}) {
  return (
    <li className={`bg-row${disabled ? " disabled" : ""}`} data-status={status}>
      <div className={process ? "bg-row-main bg-proc" : "bg-row-main"}>{children}</div>
      {confirmation ?? <div className="bg-actions">{controls}</div>}
      {error ? <div className="modal-error" role="alert">{error}</div> : null}
      {tail}
    </li>
  );
}

function LogButton({ logOpen, onToggleLog }: Pick<TaskRowState, "logOpen" | "onToggleLog">) {
  return (
    <Button aria-expanded={logOpen} onClick={onToggleLog} variant="ghost">
      {logOpen ? "Скрыть лог" : "Лог"}
    </Button>
  );
}

function RunButton({ running, busy, onStop, onStart }: {
  running: boolean; busy: boolean; onStop: () => void; onStart?: () => void;
}) {
  const action = running ? onStop : onStart;
  return action ? (
    <Button disabled={busy} onClick={action} variant={running ? "danger" : undefined}>
      {running ? "Остановить" : "Запустить сейчас"}
    </Button>
  ) : null;
}

/** One job: what it is, when it runs, how it went, and its buttons. */
export function JobRowView({
  job,
  now,
  busy,
  confirmingDelete,
  logOpen,
  error,
  onAction,
  onEdit,
  onToggleLog,
  onConfirmDelete,
  children,
}: {
  job: Job;
  now: number;
  confirmingDelete: boolean;
  onAction: (action: JobAction) => void;
  onEdit: () => void;
  onConfirmDelete: (open: boolean) => void;
  children?: ReactNode;
} & TaskRowState) {
  const pill = statusPill(job);
  return (
    <TaskRow
      disabled={!job.enabled}
      status={job.status}
      error={error}
      confirmation={confirmingDelete ? (
        <div className="bg-confirm" role="alert">
          <span>
            Удалить задачу <strong>{job.name}</strong>? Её лог и история запусков тоже удалятся.
          </span>
          <Button disabled={busy} onClick={() => onConfirmDelete(false)} variant="ghost">
            Отмена
          </Button>
          <Button disabled={busy} onClick={() => onAction("delete")} variant="danger">
            Удалить
          </Button>
        </div>
      ) : undefined}
      controls={
        <>
          <Switch
            checked={job.enabled}
            disabled={busy}
            label={job.enabled ? "Выключить задачу" : "Включить задачу"}
            onChange={(on) => onAction(on ? "enable" : "disable")}
          />
          <RunButton running={job.running} busy={busy} onStop={() => onAction("stop")} onStart={() => onAction("run")} />
          <LogButton logOpen={logOpen} onToggleLog={onToggleLog} />
          <Button disabled={busy} onClick={onEdit} variant="ghost">
            Изменить
          </Button>
          <Button disabled={busy} onClick={() => onConfirmDelete(true)} variant="ghost">
            Удалить
          </Button>
          {job.running && job.pid ? <span className="news-hint">pid {job.pid}</span> : null}
        </>
      }
      tail={children}
    >
      <div className="bg-cell bg-name">
        <span className="bg-title">{job.name}</span>
        {job.description ? <span className="bg-desc">{job.description}</span> : null}
        <code className="bg-command" title={job.command}>
          {job.command}
        </code>
      </div>
      <TaskCell label="расписание" title={job.cron ? `cron ${job.cron}` : (job.every ?? "")}>
        {humanSchedule(job)}
      </TaskCell>
      <TaskCell label="статус">
        <span className={`bg-pill tone-${pill.tone}`} title={pill.title || undefined}>
          {pill.label}
        </span>
      </TaskCell>
      <TaskCell label="последний запуск" title={job.last_error ?? undefined}>
        {lastRunText(job, now)}
      </TaskCell>
      <TaskCell label="следующий">
        {nextRunText(job, now)}
      </TaskCell>
    </TaskRow>
  );
}

function useBackgroundAction(onChanged?: () => void) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const run = (action: () => Promise<unknown>) => {
    setBusy(true);
    setError(null);
    void action()
      .catch((e: unknown) => setError(actionErrorText(e)))
      .finally(() => {
        setBusy(false);
        onChanged?.();
      });
  };
  return { busy, error, run };
}

function useTaskControls(onChanged: () => void) {
  const [logOpen, setLogOpen] = useState(false);
  return {
    ...useBackgroundAction(onChanged),
    logOpen,
    openLog: () => setLogOpen(true),
    onToggleLog: () => setLogOpen((value) => !value),
  };
}

function JobItem({ base, job, now, onChanged }: { base: string; job: Job; now: number; onChanged: () => void }) {
  const { busy, error, run, logOpen, openLog, onToggleLog } = useTaskControls(onChanged);
  const [confirming, setConfirming] = useState(false);
  const [editing, setEditing] = useState(false);

  if (editing) {
    return <JobFormPanel base={base} job={job} onClose={() => setEditing(false)} onSaved={onChanged} />;
  }
  const act = (action: JobAction) => run(() => jobAction(base, action, job.name).then(() => {
    if (action === "delete") setConfirming(false);
    if (action === "run") openLog();
  }));
  return (
    <JobRowView
      busy={busy}
      confirmingDelete={confirming}
      error={error}
      job={job}
      logOpen={logOpen}
      now={now}
      onAction={act}
      onConfirmDelete={setConfirming}
      onEdit={() => setEditing(true)}
      onToggleLog={onToggleLog}
    >
      {logOpen ? <LogView live={job.running} load={() => fetchJobLog(base, job.name)} /> : null}
    </JobRowView>
  );
}

function TaskList<T>({ items, error, loadError, empty, render }: {
  items?: T[];
  error: string | null;
  loadError: string;
  empty: string;
  render: (item: T) => ReactNode;
}) {
  return (
    <>
      {error ? <div className="modal-error">{loadError}: {error}</div> : null}
      {items === undefined && !error ? <div className="modal-hint">Загрузка…</div> : null}
      {items?.length === 0 ? <div className="modal-hint">{empty}</div> : null}
      {items?.length ? <ul className="overlay-panel-list">{items.map(render)}</ul> : null}
    </>
  );
}

function JobsTab({
  base,
  data,
  error,
  refresh,
}: {
  base: string;
  data: JobsList | null;
  error: string | null;
  refresh: () => void;
}) {
  const [creating, setCreating] = useState(false);
  const now = Date.now();
  return (
    <section className="overlay-panel-section bg-section">
      {data ? <SchedulerBanner base={base} onChanged={refresh} state={data.launchd} /> : null}
      <div className="news-toolbar">
        <Button disabled={creating} onClick={() => setCreating(true)} variant="primary">
          Новая задача
        </Button>
        <span className="composer-spacer" />
        {data ? (
          <span className="news-hint" title={data.file}>
            Задачи хранятся в <code>{data.file}</code>
          </span>
        ) : null}
      </div>
      {creating ? <JobFormPanel base={base} job={null} onClose={() => setCreating(false)} onSaved={refresh} /> : null}
      <TaskList
        items={data?.jobs}
        error={error}
        loadError="Не удалось загрузить задачи"
        empty="Задач пока нет. Нажмите «Новая задача»."
        render={(job) => <JobItem base={base} job={job} key={job.name} now={now} onChanged={refresh} />}
      />
    </section>
  );
}

// ── agent processes ──────────────────────────────────────────────────

export function ProcessRowView({
  proc,
  now,
  busy,
  logOpen,
  error,
  onKill,
  onToggleLog,
  children,
}: {
  proc: AgentProcess;
  now: number;
  onKill: () => void;
  children?: ReactNode;
} & TaskRowState) {
  const tone = proc.running ? "running" : proc.status === "killed" ? "warn" : proc.exit_code ? "error" : "muted";
  return (
    <TaskRow
      process
      disabled={!proc.running}
      status={proc.status}
      error={error}
      controls={
        <>
          <LogButton logOpen={logOpen} onToggleLog={onToggleLog} />
          <RunButton running={proc.running} busy={busy} onStop={onKill} />
        </>
      }
      tail={children}
    >
      <div className="bg-cell bg-name">
        <code className="bg-command strong" title={proc.command}>
          {proc.command}
        </code>
        <span className="bg-desc" title={proc.cwd}>
          {proc.chat_title ? `чат «${proc.chat_title}»` : proc.chat_id ? `чат ${proc.chat_id}` : "без чата"} · {proc.id}
          {proc.running ? ` · pid ${proc.pid}` : ""}
        </span>
        {proc.last_line ? (
          <code className="bg-command" title={proc.last_line}>
            {proc.last_line}
          </code>
        ) : null}
      </div>
      <TaskCell label="статус">
        <span className={`bg-pill tone-${tone}`}>{processStatusText(proc)}</span>
      </TaskCell>
      <TaskCell label="порты">
        {proc.ports.length ? (
          <span className="bg-ports">
            {proc.ports.map((port) => (
              <a href={`http://localhost:${port}`} key={port} rel="noreferrer" target="_blank">
                localhost:{port}
              </a>
            ))}
          </span>
        ) : (
          "—"
        )}
      </TaskCell>
      <TaskCell label="запущен">
        {whenText(proc.started, now)}
      </TaskCell>
    </TaskRow>
  );
}

function ProcessItem({ base, proc, now, onChanged }: { base: string; proc: AgentProcess; now: number; onChanged: () => void }) {
  const { busy, error, run, logOpen, onToggleLog } = useTaskControls(onChanged);
  return (
    <ProcessRowView
      busy={busy}
      error={error}
      logOpen={logOpen}
      now={now}
      onKill={() => run(() => killProcess(base, proc.id))}
      onToggleLog={onToggleLog}
      proc={proc}
    >
      {logOpen ? <LogView live={proc.running} load={() => fetchProcessLog(base, proc.id)} /> : null}
    </ProcessRowView>
  );
}

function ProcessesTab({
  base,
  data,
  error,
  refresh,
}: {
  base: string;
  data: { processes: AgentProcess[] } | null;
  error: string | null;
  refresh: () => void;
}) {
  const now = Date.now();
  return (
    <section className="overlay-panel-section bg-section">
      <p className="modal-hint">
        Процессы, которые агенты запустили в фоне (bash с background: true) — dev-серверы, watcher’ы.
        Они останавливаются сами, когда чат удаляют или сервер закрывается.
      </p>
      <TaskList
        items={data?.processes}
        error={error}
        loadError="Не удалось загрузить процессы"
        empty="Сейчас агенты не держат фоновых процессов."
        render={(proc) => <ProcessItem base={base} key={proc.id} now={now} onChanged={refresh} proc={proc} />}
      />
    </section>
  );
}

// ── the panel ────────────────────────────────────────────────────────

/** «Фоновые задачи»: scheduled jobs (create / edit / run / stop / delete)
 *  and the agents' background processes (log / stop). */
export function BackgroundTasks({
  base,
  onClose,
  initialTab = "jobs",
}: {
  base: string;
  onClose: () => void;
  initialTab?: Tab;
}) {
  const [tab, setTab] = useState<Tab>(initialTab);
  const jobs = usePoll(() => fetchJobs(base), POLL_MS);
  const procs = usePoll(() => fetchProcesses(base), POLL_MS);

  const count = (n: number | undefined) => (n ? ` · ${n}` : "");
  return (
    <OverlayPanel
      label="Фоновые задачи"
      heading="Фоновые задачи"
      closeLabel="Закрыть"
      width="min(1040px, 100%)"
      height="min(88vh, 940px)"
      onClose={onClose}
      toolbar={
        <Tabs
          active={tab}
          onChange={(id) => setTab(id as Tab)}
          tabs={[
            { id: "jobs", label: `По расписанию${count(jobs.data?.running)}` },
            { id: "processes", label: `Процессы агентов${count(procs.data?.running)}` },
          ]}
        />
      }
    >
      {tab === "jobs" ? (
        <JobsTab base={base} data={jobs.data} error={jobs.error} refresh={() => void jobs.refresh()} />
      ) : (
        <ProcessesTab base={base} data={procs.data} error={procs.error} refresh={() => void procs.refresh()} />
      )}
    </OverlayPanel>
  );
}
