import { useCallback, useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { Button, StatusIcon, Tabs } from "../design-system/primitives";
import {
  FEED_RANGES,
  clusterMeta,
  deleteWatch,
  fetchClusters,
  fetchDigest,
  fetchJobs,
  fetchNewsStatus,
  fetchWatchlist,
  parseKeywords,
  relativeTime,
  saveWatch,
  startDigest,
  startFetch,
  untilTime,
  type ClustersPayload,
  type DigestInfo,
  type DigestListItem,
  type FeedRange,
  type JobsPayload,
  type NewsCluster,
  type NewsStatus,
  type WatchTopic,
} from "../lib/newsApi";
import "./NewsFeed.css";

type Tab = "stories" | "digest" | "topics" | "jobs";

const TABS: Array<{ id: Tab; label: string }> = [
  { id: "stories", label: "Сюжеты" },
  { id: "digest", label: "Дайджест" },
  { id: "topics", label: "Темы" },
  { id: "jobs", label: "Расписание" },
];

function errorText(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}

/** Wait for a background fetch / digest run started from this panel. */
function useBackgroundRun(base: string, kind: "fetch" | "digest", onDone: () => void) {
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const onDoneRef = useRef(onDone);
  onDoneRef.current = onDone;

  useEffect(() => {
    if (!running) return;
    let cancelled = false;
    const timer = window.setInterval(() => {
      void fetchNewsStatus(base)
        .then((status: NewsStatus) => {
          const run = status.background?.[kind];
          if (cancelled || !run || run.running) return;
          setRunning(false);
          if (run.ok === false) setError(run.error ?? "failed");
          onDoneRef.current();
        })
        .catch(() => undefined);
    }, 2000);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [base, kind, running]);

  const start = useCallback(
    (launch: () => Promise<{ started: boolean; running: boolean }>) => {
      setError(null);
      void launch()
        .then((r) => setRunning(r.running))
        .catch((e: unknown) => setError(errorText(e)));
    },
    [],
  );
  return { running, error, start };
}

function ClusterCard({ cluster }: { cluster: NewsCluster }) {
  const [open, setOpen] = useState(false);
  const lead = cluster.articles[0];
  return (
    <li className={`news-cluster${open ? " open" : ""}`}>
      <button className="news-cluster-head" onClick={() => setOpen((v) => !v)} type="button">
        <span className="news-cluster-title">{cluster.title}</span>
        <span className="news-cluster-meta">
          {clusterMeta(cluster)}
          {cluster.single_source ? <span className="news-badge warn">один источник</span> : null}
          {cluster.watch.map((topic) => (
            <span className="news-badge watch" key={topic}>
              {topic}
            </span>
          ))}
          <span className="news-time">{relativeTime(cluster.last_seen)}</span>
        </span>
        {!open && lead?.snippet ? <span className="news-snippet">{lead.snippet}</span> : null}
      </button>
      {open ? (
        <ul className="news-articles">
          {cluster.articles.map((a) => (
            <li key={a.id}>
              <span className="news-publisher">{a.publisher}</span>
              <a href={a.url} rel="noreferrer" target="_blank">
                {a.title}
              </a>
              {a.wire_copy_of ? <span className="news-badge">копия</span> : null}
              {a.discussion ? (
                <a className="news-discussion" href={a.discussion} rel="noreferrer" target="_blank">
                  обсуждение
                </a>
              ) : null}
              <span className="news-time">{relativeTime(a.published)}</span>
            </li>
          ))}
        </ul>
      ) : null}
    </li>
  );
}

function StoriesTab({ base }: { base: string }) {
  const [range, setRange] = useState<FeedRange>("24h");
  const [data, setData] = useState<ClustersPayload | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(() => {
    setError(null);
    void fetchClusters(base, range)
      .then(setData)
      .catch((e: unknown) => setError(errorText(e)));
  }, [base, range]);
  useEffect(load, [load]);
  const fetchRun = useBackgroundRun(base, "fetch", load);

  return (
    <section className="news-section">
      <div className="news-toolbar">
        <Tabs active={range} onChange={(id) => setRange(id as FeedRange)} tabs={FEED_RANGES} />
        <span className="composer-spacer" />
        {data ? (
          <span className="news-hint">
            {data.clusters.length} сюжетов · {data.articles} статей
          </span>
        ) : null}
        <Button disabled={fetchRun.running} onClick={() => fetchRun.start(() => startFetch(base))}>
          {fetchRun.running ? "Собираем…" : "Обновить ленту"}
        </Button>
      </div>
      {error || fetchRun.error ? <div className="modal-error">{error ?? fetchRun.error}</div> : null}
      {data === null && !error ? <div className="modal-hint">Загрузка…</div> : null}
      {data && data.clusters.length === 0 ? (
        <div className="modal-hint">
          Пока пусто. Нажмите «Обновить ленту» или выполните <code>codeagents news fetch</code>.
        </div>
      ) : null}
      {data && data.clusters.length > 0 ? (
        <ul className="news-clusters">
          {data.clusters.map((c) => (
            <ClusterCard cluster={c} key={c.id} />
          ))}
        </ul>
      ) : null}
    </section>
  );
}

function DigestTab({ base }: { base: string }) {
  const [period, setPeriod] = useState<"day" | "week">("day");
  const [date, setDate] = useState<string>("");
  const [digest, setDigest] = useState<DigestInfo | null | undefined>(undefined);
  const [available, setAvailable] = useState<DigestListItem[]>([]);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(() => {
    setError(null);
    void fetchDigest(base, period, date || undefined)
      .then((r) => {
        setDigest(r.digest);
        setAvailable(r.available);
      })
      .catch((e: unknown) => setError(errorText(e)));
  }, [base, period, date]);
  useEffect(load, [load]);
  const run = useBackgroundRun(base, "digest", load);
  const dates = available.filter((d) => d.period === period);

  return (
    <section className="news-section">
      <div className="news-toolbar">
        <Tabs
          active={period}
          onChange={(id) => {
            setPeriod(id as "day" | "week");
            setDate("");
          }}
          tabs={[
            { id: "day", label: "День" },
            { id: "week", label: "Неделя" },
          ]}
        />
        <select
          aria-label="Дата дайджеста"
          className="news-select"
          onChange={(e) => setDate(e.target.value)}
          value={date}
        >
          <option value="">сегодня</option>
          {dates.map((d) => (
            <option key={d.key} value={d.date}>
              {d.date}
            </option>
          ))}
        </select>
        <span className="composer-spacer" />
        <Button disabled={run.running} onClick={() => run.start(() => startDigest(base, period))}>
          {run.running ? "Пишем дайджест…" : "Собрать сейчас"}
        </Button>
      </div>
      {error || run.error ? <div className="modal-error">{error ?? run.error}</div> : null}
      {digest === undefined && !error ? <div className="modal-hint">Загрузка…</div> : null}
      {digest === null ? (
        <div className="modal-hint">
          Дайджеста за этот день ещё нет. Он собирается по расписанию в 07:30, или нажмите «Собрать
          сейчас» (модель general, несколько минут).
        </div>
      ) : null}
      {digest ? (
        <div className="news-digest md">
          <ReactMarkdown
            components={{
              a: ({ href, children }) => (
                <a href={href} rel="noreferrer" target="_blank">
                  {children}
                </a>
              ),
            }}
            remarkPlugins={[remarkGfm]}
          >
            {digest.markdown}
          </ReactMarkdown>
        </div>
      ) : null}
    </section>
  );
}

function TopicsTab({ base }: { base: string }) {
  const [topics, setTopics] = useState<WatchTopic[] | null>(null);
  const [file, setFile] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [name, setName] = useState("");
  const [keywords, setKeywords] = useState("");
  const [threshold, setThreshold] = useState("0.6");
  const [notify, setNotify] = useState(true);
  const [busy, setBusy] = useState(false);

  const load = useCallback(() => {
    void fetchWatchlist(base)
      .then((list) => {
        setTopics(list.topics);
        setFile(list.file);
      })
      .catch((e: unknown) => setError(errorText(e)));
  }, [base]);
  useEffect(load, [load]);

  const edit = (t: WatchTopic) => {
    setName(t.name);
    setKeywords(t.keywords.join(", "));
    setThreshold(String(t.threshold));
    setNotify(t.notify);
  };

  const submit = () => {
    const value = Number(threshold);
    if (!name.trim()) return setError("Укажите название темы");
    if (!(value > 0 && value <= 1)) return setError("Порог — число от 0 до 1");
    setBusy(true);
    setError(null);
    void saveWatch(base, { name: name.trim(), keywords: parseKeywords(keywords), threshold: value, notify })
      .then(() => {
        setName("");
        setKeywords("");
        load();
      })
      .catch((e: unknown) => setError(errorText(e)))
      .finally(() => setBusy(false));
  };

  return (
    <section className="news-section">
      <p className="modal-hint">
        Новые статьи по этим темам поднимаются выше в ленте и дайджесте; с уведомлением приходит
        системное оповещение (и ntfy, если настроен). Совпадение — ключевое слово в тексте или
        смысловая близость не ниже порога.
        {file ? (
          <>
            {" "}
            Темы хранятся в <code>{file}</code>.
          </>
        ) : null}
      </p>
      {error ? <div className="modal-error">{error}</div> : null}
      {topics && topics.length === 0 ? <div className="modal-hint">Тем пока нет.</div> : null}
      {topics && topics.length > 0 ? (
        <ul className="news-topics">
          {topics.map((t) => (
            <li className="news-topic" key={t.name}>
              <button className="news-topic-name" onClick={() => edit(t)} type="button">
                {t.name}
              </button>
              <span className="news-topic-keywords">
                {t.keywords.length ? t.keywords.join(", ") : "только по смыслу"}
              </span>
              <span className="news-hint">
                порог {t.threshold}
                {t.notify ? "" : " · без уведомлений"}
              </span>
              <Button
                onClick={() => void deleteWatch(base, t.name).then(load, (e: unknown) => setError(errorText(e)))}
                variant="ghost"
              >
                Удалить
              </Button>
            </li>
          ))}
        </ul>
      ) : null}
      <form
        className="news-topic-form"
        onSubmit={(e) => {
          e.preventDefault();
          submit();
        }}
      >
        <input
          aria-label="Название темы"
          className="field-input"
          onChange={(e) => setName(e.target.value)}
          placeholder="Тема, например «Роботы»"
          value={name}
        />
        <input
          aria-label="Ключевые слова"
          className="field-input"
          onChange={(e) => setKeywords(e.target.value)}
          placeholder="Ключевые слова через запятую: humanoid, Unitree, робот"
          value={keywords}
        />
        <div className="field-row">
          <label className="news-inline">
            порог
            <input
              className="field-input news-threshold"
              max="1"
              min="0.1"
              onChange={(e) => setThreshold(e.target.value)}
              step="0.05"
              type="number"
              value={threshold}
            />
          </label>
          <label className="news-inline">
            <input checked={notify} onChange={(e) => setNotify(e.target.checked)} type="checkbox" />
            уведомлять
          </label>
          <span className="composer-spacer" />
          <Button disabled={busy} type="submit" variant="primary">
            Сохранить тему
          </Button>
        </div>
      </form>
    </section>
  );
}

function JobsTab({ base }: { base: string }) {
  const [data, setData] = useState<JobsPayload | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    void fetchJobs(base)
      .then(setData)
      .catch((e: unknown) => setError(errorText(e)));
  }, [base]);

  const statusIcon = (s: string | null, running: boolean) =>
    running ? "running" : s === "ok" ? "done" : s === "failed" || s === "timeout" ? "error" : "muted";

  return (
    <section className="news-section">
      {error ? <div className="modal-error">{error}</div> : null}
      {data ? (
        <>
          <p className="modal-hint">
            {data.launchd.loaded
              ? `Планировщик запущен (launchd, каждые ${Math.round((data.launchd.interval ?? 900) / 60)} мин).`
              : data.launchd.installed
                ? "Агент launchd установлен, но не загружен."
                : "Планировщик не установлен: выполните "}
            {!data.launchd.loaded && !data.launchd.installed ? <code>codeagents jobs install</code> : null}
            {" "}Задачи — в <code>registry/jobs.toml</code>.
          </p>
          <table className="news-jobs">
            <thead>
              <tr>
                <th>задача</th>
                <th>расписание</th>
                <th>последний запуск</th>
                <th>следующий</th>
              </tr>
            </thead>
            <tbody>
              {data.jobs.map((j) => (
                <tr className={j.enabled ? "" : "disabled"} key={j.name} title={j.command}>
                  <td>
                    <StatusIcon label={j.last_status ?? "never"} status={statusIcon(j.last_status, j.running)} />{" "}
                    {j.name}
                    {j.description ? <div className="news-hint">{j.description}</div> : null}
                  </td>
                  <td>{j.enabled ? j.schedule : "выключена"}</td>
                  <td>
                    {j.last_started ? relativeTime(j.last_started) : "—"}
                    {j.last_status && j.last_status !== "ok" ? ` · ${j.last_status}` : ""}
                  </td>
                  <td>{j.enabled ? untilTime(j.next_run) : "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </>
      ) : null}
    </section>
  );
}

/** «Лента»: today's story clusters, the digest, the watchlist and job status. */
export function NewsFeed({ base, onClose }: { base: string; onClose: () => void }) {
  const [tab, setTab] = useState<Tab>("stories");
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

  return (
    <div className="news-backdrop" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div aria-label="Лента новостей" className="news-panel" role="dialog">
        <header className="news-header">
          <div className="news-heading">Лента</div>
          <Tabs active={tab} onChange={(id) => setTab(id as Tab)} tabs={TABS} />
          <span className="composer-spacer" />
          <button aria-label="Закрыть ленту" className="plan-viewer-close" onClick={onClose} type="button">
            esc
          </button>
        </header>
        <div className="news-body">
          {tab === "stories" ? <StoriesTab base={base} /> : null}
          {tab === "digest" ? <DigestTab base={base} /> : null}
          {tab === "topics" ? <TopicsTab base={base} /> : null}
          {tab === "jobs" ? <JobsTab base={base} /> : null}
        </div>
      </div>
    </div>
  );
}
