import { useCallback, useEffect, useRef, useState, type ReactNode } from "react";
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

/** Load now and every ``intervalMs`` while mounted (skipped while the page is hidden). */
function usePoll<T>(load: () => Promise<T>, intervalMs: number) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const loadRef = useRef(load);
  loadRef.current = load;
  const attempt = useRef(0);

  const refresh = useCallback(() => {
    const n = ++attempt.current;
    return loadRef
      .current()
      .then((value) => {
        if (n !== attempt.current) return;
        setData(value);
        setError(null);
      })
      .catch((e: unknown) => {
        if (n === attempt.current) setError(errorText(e));
      });
  }, []);

  useEffect(() => {
    void refresh();
    const timer = window.setInterval(() => {
      if (typeof document === "undefined" || !document.hidden) void refresh();
    }, intervalMs);
    return () => {
      attempt.current += 1;
      window.clearInterval(timer);
    };
  }, [intervalMs, refresh]);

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
  const [text, setText] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const preRef = useRef<HTMLPreElement | null>(null);
  const loadRef = useRef(load);
  loadRef.current = load;

  useEffect(() => {
    let cancelled = false;
    const read = () =>
      void loadRef
        .current()
        .then((tail) => {
          if (!cancelled) {
            setText(tail.log);
            setError(null);
          }
        })
        .catch((e: unknown) => !cancelled && setError(actionErrorText(e)));
    read();
    const timer = live ? window.setInterval(read, LOG_POLL_MS) : undefined;
    return () => {
      cancelled = true;
      if (timer) window.clearInterval(timer);
    };
  }, [live]);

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
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const on = state.loaded;
  const minutes = Math.round((state.interval ?? 900) / 60);
  const toggle = (value: boolean) => {
    setBusy(true);
    setError(null);
    void setScheduler(base, value)
      .then(onChanged)
      .catch((e: unknown) => setError(actionErrorText(e)))
      .finally(() => setBusy(false));
  };
  return (
    <div className={`bg-banner ${on ? "on" : "off"}`} role="status">
      <Switch checked={on} disabled={busy} label="Расписание" onChange={toggle} />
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
        <label className="field">
          <span className="field-label">Имя</span>
          <input
            aria-invalid={!!errors.name}
            className="field-input mono"
            disabled={editing}
            onChange={(e) => onChange({ name: e.target.value })}
            placeholder="backup-notes"
            spellCheck={false}
            value={form.name}
          />
          <FieldError message={errors.name} />
        </label>
        <label className="field">
          <span className="field-label">Описание</span>
          <input
            aria-invalid={!!errors.description}
            className="field-input"
            onChange={(e) => onChange({ description: e.target.value })}
            placeholder="Что делает задача"
            value={form.description}
          />
          <FieldError message={errors.description} />
        </label>
        <label className="field bg-span">
          <span className="field-label">Команда</span>
          <input
            aria-invalid={!!errors.command}
            className="field-input mono"
            onChange={(e) => onChange({ command: e.target.value })}
            placeholder="codeagents news fetch"
            spellCheck={false}
            value={form.command}
          />
          <span className="field-help">
            Выполняется через /bin/sh в папке CodeAgents; «codeagents» в начале — из его окружения.
          </span>
          <FieldError message={errors.command} />
        </label>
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
        <label className="field">
          <span className="field-label">Тайм-аут</span>
          <input
            aria-invalid={!!errors.timeout}
            className="field-input mono bg-narrow"
            onChange={(e) => onChange({ timeout: e.target.value })}
            placeholder="1h"
            spellCheck={false}
            value={form.timeout}
          />
          <span className="field-help">например 20m или 2h; 0 — без ограничения</span>
          <FieldError message={errors.timeout} />
        </label>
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
  onDone,
}: {
  base: string;
  /** The job to edit; null for a new one. */
  job: Job | null;
  onDone: (saved: boolean) => void;
}) {
  const [form, setForm] = useState<JobForm>(() => (job ? formFromJob(job) : emptyForm()));
  const [errors, setErrors] = useState<FormErrors>({});
  const [busy, setBusy] = useState(false);
  const submit = () => {
    setBusy(true);
    void submitJobForm(base, form, job?.name ?? null)
      .then((result) => {
        if (result.ok) onDone(true);
        else setErrors(result.errors);
      })
      .finally(() => setBusy(false));
  };
  return (
    <JobFormView
      busy={busy}
      editing={!!job}
      errors={errors}
      form={form}
      onCancel={() => onDone(false)}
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
  );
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
  busy: boolean;
  confirmingDelete: boolean;
  logOpen: boolean;
  error: string | null;
  onAction: (action: JobAction) => void;
  onEdit: () => void;
  onToggleLog: () => void;
  onConfirmDelete: (open: boolean) => void;
  children?: ReactNode;
}) {
  const pill = statusPill(job);
  return (
    <li className={`bg-row${job.enabled ? "" : " disabled"}`} data-status={job.status}>
      <div className="bg-row-main">
        <div className="bg-cell bg-name">
          <span className="bg-title">{job.name}</span>
          {job.description ? <span className="bg-desc">{job.description}</span> : null}
          <code className="bg-command" title={job.command}>
            {job.command}
          </code>
        </div>
        <div className="bg-cell" title={job.cron ? `cron ${job.cron}` : (job.every ?? "")}>
          <span className="bg-label">расписание</span>
          {humanSchedule(job)}
        </div>
        <div className="bg-cell">
          <span className="bg-label">статус</span>
          <span className={`bg-pill tone-${pill.tone}`} title={pill.title || undefined}>
            {pill.label}
          </span>
        </div>
        <div className="bg-cell" title={job.last_error ?? undefined}>
          <span className="bg-label">последний запуск</span>
          {lastRunText(job, now)}
        </div>
        <div className="bg-cell">
          <span className="bg-label">следующий</span>
          {nextRunText(job, now)}
        </div>
      </div>
      {confirmingDelete ? (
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
      ) : (
        <div className="bg-actions">
          <Switch
            checked={job.enabled}
            disabled={busy}
            label={job.enabled ? "Выключить задачу" : "Включить задачу"}
            onChange={(on) => onAction(on ? "enable" : "disable")}
          />
          {job.running ? (
            <Button disabled={busy} onClick={() => onAction("stop")} variant="danger">
              Остановить
            </Button>
          ) : (
            <Button disabled={busy} onClick={() => onAction("run")}>
              Запустить сейчас
            </Button>
          )}
          <Button aria-expanded={logOpen} onClick={onToggleLog} variant="ghost">
            {logOpen ? "Скрыть лог" : "Лог"}
          </Button>
          <Button disabled={busy} onClick={onEdit} variant="ghost">
            Изменить
          </Button>
          <Button disabled={busy} onClick={() => onConfirmDelete(true)} variant="ghost">
            Удалить
          </Button>
          {job.running && job.pid ? <span className="news-hint">pid {job.pid}</span> : null}
        </div>
      )}
      {error ? (
        <div className="modal-error" role="alert">
          {error}
        </div>
      ) : null}
      {children}
    </li>
  );
}

function JobItem({ base, job, now, onChanged }: { base: string; job: Job; now: number; onChanged: () => void }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [confirming, setConfirming] = useState(false);
  const [logOpen, setLogOpen] = useState(false);
  const [editing, setEditing] = useState(false);

  if (editing) {
    return (
      <li className="bg-row editing">
        <JobFormPanel
          base={base}
          job={job}
          onDone={(saved) => {
            setEditing(false);
            if (saved) onChanged();
          }}
        />
      </li>
    );
  }
  const act = (action: JobAction) => {
    setBusy(true);
    setError(null);
    void jobAction(base, action, job.name)
      .then(() => {
        if (action === "delete") setConfirming(false);
        if (action === "run") setLogOpen(true);
      })
      .catch((e: unknown) => setError(actionErrorText(e)))
      .finally(() => {
        setBusy(false);
        onChanged();
      });
  };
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
      onToggleLog={() => setLogOpen((v) => !v)}
    >
      {logOpen ? <LogView live={job.running} load={() => fetchJobLog(base, job.name)} /> : null}
    </JobRowView>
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
    <section className="bg-section">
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
      {creating ? (
        <div className="bg-row editing">
          <JobFormPanel
            base={base}
            job={null}
            onDone={(saved) => {
              setCreating(false);
              if (saved) refresh();
            }}
          />
        </div>
      ) : null}
      {error ? <div className="modal-error">Не удалось загрузить задачи: {error}</div> : null}
      {data === null && !error ? <div className="modal-hint">Загрузка…</div> : null}
      {data && data.jobs.length === 0 ? (
        <div className="modal-hint">Задач пока нет. Нажмите «Новая задача».</div>
      ) : null}
      {data && data.jobs.length > 0 ? (
        <ul className="bg-list">
          {data.jobs.map((job) => (
            <JobItem base={base} job={job} key={job.name} now={now} onChanged={refresh} />
          ))}
        </ul>
      ) : null}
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
  busy: boolean;
  logOpen: boolean;
  error: string | null;
  onKill: () => void;
  onToggleLog: () => void;
  children?: ReactNode;
}) {
  const tone = proc.running ? "running" : proc.status === "killed" ? "warn" : proc.exit_code ? "error" : "muted";
  return (
    <li className={`bg-row${proc.running ? "" : " disabled"}`} data-status={proc.status}>
      <div className="bg-row-main bg-proc">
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
        <div className="bg-cell">
          <span className="bg-label">статус</span>
          <span className={`bg-pill tone-${tone}`}>{processStatusText(proc)}</span>
        </div>
        <div className="bg-cell">
          <span className="bg-label">порты</span>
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
        </div>
        <div className="bg-cell">
          <span className="bg-label">запущен</span>
          {whenText(proc.started, now)}
        </div>
      </div>
      <div className="bg-actions">
        <Button aria-expanded={logOpen} onClick={onToggleLog} variant="ghost">
          {logOpen ? "Скрыть лог" : "Лог"}
        </Button>
        {proc.running ? (
          <Button disabled={busy} onClick={onKill} variant="danger">
            Остановить
          </Button>
        ) : null}
      </div>
      {error ? (
        <div className="modal-error" role="alert">
          {error}
        </div>
      ) : null}
      {children}
    </li>
  );
}

function ProcessItem({ base, proc, now, onChanged }: { base: string; proc: AgentProcess; now: number; onChanged: () => void }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [logOpen, setLogOpen] = useState(false);
  const kill = () => {
    setBusy(true);
    setError(null);
    void killProcess(base, proc.id)
      .catch((e: unknown) => setError(actionErrorText(e)))
      .finally(() => {
        setBusy(false);
        onChanged();
      });
  };
  return (
    <ProcessRowView
      busy={busy}
      error={error}
      logOpen={logOpen}
      now={now}
      onKill={kill}
      onToggleLog={() => setLogOpen((v) => !v)}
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
    <section className="bg-section">
      <p className="modal-hint">
        Процессы, которые агенты запустили в фоне (bash с background: true) — dev-серверы, watcher’ы.
        Они останавливаются сами, когда чат удаляют или сервер закрывается.
      </p>
      {error ? <div className="modal-error">Не удалось загрузить процессы: {error}</div> : null}
      {data === null && !error ? <div className="modal-hint">Загрузка…</div> : null}
      {data && data.processes.length === 0 ? (
        <div className="modal-hint">Сейчас агенты не держат фоновых процессов.</div>
      ) : null}
      {data && data.processes.length > 0 ? (
        <ul className="bg-list">
          {data.processes.map((proc) => (
            <ProcessItem base={base} key={proc.id} now={now} onChanged={refresh} proc={proc} />
          ))}
        </ul>
      ) : null}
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
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault();
        onCloseRef.current();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const count = (n: number | undefined) => (n ? ` · ${n}` : "");
  return (
    <div className="bg-backdrop" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div aria-label="Фоновые задачи" className="bg-panel" role="dialog">
        <header className="bg-header">
          <div className="bg-heading">Фоновые задачи</div>
          <Tabs
            active={tab}
            onChange={(id) => setTab(id as Tab)}
            tabs={[
              { id: "jobs", label: `По расписанию${count(jobs.data?.running)}` },
              { id: "processes", label: `Процессы агентов${count(procs.data?.running)}` },
            ]}
          />
          <span className="composer-spacer" />
          <button aria-label="Закрыть" className="plan-viewer-close" onClick={onClose} type="button">
            esc
          </button>
        </header>
        <div className="bg-body">
          {tab === "jobs" ? (
            <JobsTab base={base} data={jobs.data} error={jobs.error} refresh={() => void jobs.refresh()} />
          ) : (
            <ProcessesTab base={base} data={procs.data} error={procs.error} refresh={() => void procs.refresh()} />
          )}
        </div>
      </div>
    </div>
  );
}
