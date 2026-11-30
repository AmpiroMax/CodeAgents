import {
  createContext,
  memo,
  useContext,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";
import ReactMarkdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";
import { StatusIcon } from "../design-system/primitives";
import { formatDuration } from "../lib/audio";
import { parseFileRef, type FileRef } from "../lib/embed";
import { toolArgumentPreview } from "../lib/fileToolPreview";
import { isSlowNotice, slowNoticeText } from "../lib/runInsights";
import { fileWriteResult, summarizeToolArgs } from "../lib/toolPresentation";
import type { AudioRef, TimelineItem } from "../lib/timeline";
import { WorkspaceImage } from "./WorkspaceImage";
import { remarkWorkspaceImageSpaces, workspaceImagePath, type FetchWorkspaceImage } from "../lib/workspaceImage";
import { ToolImage } from "./ToolImage";
import { toolImageRef, type FetchToolImage } from "../lib/toolImage";
import { useScrollFollow } from "../hooks/useScrollFollow";
import { EditReviewControls } from "./EditReviewControls";
import { IconWave } from "./Icons";
import { TranscriptBlock, TranscriptEditContext, type TranscriptEditApi } from "./TranscriptEditor";
import "./ChatTimeline.css";

const PIN_TOP_OFFSET_PX = 12;

/** When set (embedded in VS Code / Cursor), file references in markdown and
 *  tool cards become buttons that ask the host to open the file. */
const OpenFileContext = createContext<((ref: FileRef) => void) | null>(null);

export type AudioSrcFor = (attachmentId: string, opts?: { wav?: boolean }) => string;

/** Playback URL of a chat attachment (``GET /chats/{id}/attachments/{aid}``). */
const AudioSrcContext = createContext<AudioSrcFor | null>(null);

const FetchImageContext = createContext<FetchToolImage | null>(null);

type ImagePreview = { path: string; label: string };
const WorkspaceImageContext = createContext<{
  fetchImage: FetchWorkspaceImage | null;
  open: (preview: ImagePreview) => void;
}>({ fetchImage: null, open: () => {} });

function WorkspaceImagePreview({ preview, fetchImage, onClose }: {
  preview: ImagePreview;
  fetchImage: FetchWorkspaceImage;
  onClose: () => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    dialog.current?.showModal();
  }, []);
  return (
    <dialog ref={dialog} className="workspace-image-preview" aria-label={preview.label} onClose={onClose}
      onKeyDown={(event) => event.stopPropagation()}>
      <div className="workspace-image-preview-header">
        <span>{preview.label}</span>
        <form method="dialog"><button type="submit">Close</button></form>
      </div>
      <WorkspaceImage path={preview.path} alt={preview.label} fetchImage={fetchImage} />
    </dialog>
  );
}

function AudioClip({ clip, messageIndex }: { clip: AudioRef; messageIndex?: number }) {
  const srcFor = useContext(AudioSrcContext);
  // The original upload first; if the browser can't decode it (AIFF in
  // Chrome, …) fall back to the server's 16 kHz WAV copy.
  const [useWav, setUseWav] = useState(false);
  const original = clip.attachmentId && srcFor ? srcFor(clip.attachmentId) : "";
  const wav = clip.attachmentId && srcFor ? srcFor(clip.attachmentId, { wav: true }) : "";
  const src = useWav ? wav : original;
  const duration = formatDuration(clip.durationS);
  return (
    <div className="audio-clip">
      <div className="audio-clip-meta">
        <IconWave size={13} />
        <span className="audio-clip-name" title={clip.name}>
          {clip.name}
        </span>
        {duration ? <span className="audio-clip-duration">{duration}</span> : null}
      </div>
      {src ? (
        // The server honours Range requests, so seeking works in WebKit too.
        <audio
          controls
          onError={() => {
            if (!useWav && wav && wav !== original) setUseWav(true);
          }}
          preload="metadata"
          src={src}
        >
          <a href={src}>{clip.name}</a>
        </audio>
      ) : null}
      <TranscriptBlock clip={clip} messageIndex={messageIndex} />
    </div>
  );
}

function FileRefButton({ fileRef, children }: { fileRef: FileRef; children: ReactNode }) {
  const open = useContext(OpenFileContext);
  if (!open) return <>{children}</>;
  return (
    <button
      className="file-ref"
      onClick={(e) => {
        e.preventDefault();
        open(fileRef);
      }}
      title={`Open ${fileRef.path}${fileRef.line ? `:${fileRef.line}` : ""} in the editor`}
      type="button"
    >
      {children}
    </button>
  );
}

function textOf(children: ReactNode): string {
  if (typeof children === "string" || typeof children === "number") return String(children);
  if (Array.isArray(children)) return children.map(textOf).join("");
  return "";
}

const MARKDOWN_LINKS: Components = {
  img({ src, alt, title }) {
    const { fetchImage } = useContext(WorkspaceImageContext);
    const path = typeof src === "string" ? workspaceImagePath(src, false) : null;
    if (path) return <WorkspaceImage path={path} alt={alt ?? ""} fetchImage={fetchImage} />;
    return typeof src === "string" && /^(?:https?:)?\/\//i.test(src)
      ? <img className="workspace-image" src={src} alt={alt} title={title} referrerPolicy="no-referrer" />
      : <span>{alt}</span>;
  },
  a({ href, children }) {
    const { open, fetchImage } = useContext(WorkspaceImageContext);
    const path = href ? workspaceImagePath(href) : null;
    if (path) {
      return (
        <button className="file-ref workspace-image-link" type="button" disabled={!fetchImage}
          onClick={(event) => open({ path, label: event.currentTarget.textContent || path })}>
          {children}
        </button>
      );
    }
    const ref = href ? parseFileRef(href) : null;
    if (ref) return <FileRefButton fileRef={ref}>{children}</FileRefButton>;
    return (
      <a href={href} rel="noreferrer" target="_blank">
        {children}
      </a>
    );
  },
};

const MARKDOWN_FILE_REFS: Components = {
  ...MARKDOWN_LINKS,
  code({ className, children }) {
    const text = textOf(children);
    const ref = !className && !text.includes("\n") ? parseFileRef(text) : null;
    if (ref) {
      return (
        <FileRefButton fileRef={ref}>
          <code>{children}</code>
        </FileRefButton>
      );
    }
    return <code className={className}>{children}</code>;
  },
};

function Markdown({ source }: { source: string }) {
  const open = useContext(OpenFileContext);
  return (
    <div className="md">
      <ReactMarkdown
        components={open ? MARKDOWN_FILE_REFS : MARKDOWN_LINKS}
        remarkPlugins={[remarkGfm, remarkWorkspaceImageSpaces]}
      >
        {source}
      </ReactMarkdown>
    </div>
  );
}

function lastUserMessageId(items: TimelineItem[]): string | null {
  for (let i = items.length - 1; i >= 0; i--) {
    const item = items[i];
    if (item.kind === "message" && item.role === "user") {
      return item.id;
    }
  }
  return null;
}

export function ChatTimeline({
  items,
  onApproveTool,
  onRejectTool,
  onOpenFile,
  audioSrc,
  fetchImage = null,
  fetchWorkspaceImage = null,
  emptyState,
  transcriptEdit = null,
  footer = null,
  awaitingModel = false,
}: {
  items: TimelineItem[];
  onApproveTool: (decisionId: string) => void;
  onRejectTool: (decisionId: string) => void;
  onOpenFile?: (ref: FileRef) => void;
  /** Playback URL for a recording of this chat. */
  audioSrc?: AudioSrcFor;
  fetchImage?: FetchToolImage | null;
  fetchWorkspaceImage?: FetchWorkspaceImage | null;
  emptyState?: ReactNode;
  /** Correcting voice transcripts («Исправить расшифровку»); ``null``
   *  while a run is active. */
  transcriptEdit?: Pick<TranscriptEditApi, "submit"> | null;
  /** Rendered after the last item (the stop banner). */
  footer?: ReactNode;
  awaitingModel?: boolean;
}) {
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const tailRef = useRef<HTMLDivElement | null>(null);
  const lastTurn = useRef({ id: null as string | null, count: 0 });
  const follow = useScrollFollow();

  useLayoutEffect(() => {
    const node = scrollRef.current;
    const tail = tailRef.current;
    if (!node || !tail) return;

    const id = lastUserMessageId(items);
    let pin = false;
    if (id !== lastTurn.current.id) {
      // The optimistic echo acquires a different DOM id when saved. Only a
      // new user turn should take control of the reader's viewport.
      const count = items.filter(item => item.kind === "message" && item.role === "user").length;
      pin = count > lastTurn.current.count && (lastTurn.current.count > 0 || items.length === 1);
      lastTurn.current = { id, count };
    }
    if (id && (pin || parseFloat(tail.style.height) > 0)) {
      const target = node.querySelector<HTMLElement>(`[data-message-id="${CSS.escape(id)}"]`);
      if (target) {
        const top = target.getBoundingClientRect().top - node.getBoundingClientRect().top + node.scrollTop;
        // Leave room for a new question at the top. The spacer disappears
        // as the answer grows, and costs no writes for the rest of the run.
        const contentEnd = tail.parentElement!.getBoundingClientRect().bottom - node.getBoundingClientRect().top + node.scrollTop;
        const height = Math.max(0, node.clientHeight - (contentEnd - tail.offsetHeight - top) - PIN_TOP_OFFSET_PX);
        tail.style.height = `${height}px`;
        if (pin) {
          follow.pin(node, top - PIN_TOP_OFFSET_PX);
          return;
        }
      }
    }
    follow.update(node);
  }, [items, follow]);

  const [imagePreview, setImagePreview] = useState<ImagePreview | null>(null);
  const imageContext = useMemo(
    () => ({ fetchImage: fetchWorkspaceImage, open: setImagePreview }),
    [fetchWorkspaceImage],
  );
  const openFile = useMemo(() => onOpenFile ?? null, [onOpenFile]);
  const srcFor = useMemo(() => audioSrc ?? null, [audioSrc]);
  const editApi = useMemo<TranscriptEditApi | null>(
    () =>
      transcriptEdit
        ? { dropsLater: (index: number) => hasItemsAfter(items, index), submit: transcriptEdit.submit }
        : null,
    [items, transcriptEdit],
  );
  return (
    <OpenFileContext.Provider value={openFile}>
      <AudioSrcContext.Provider value={srcFor}>
        <FetchImageContext.Provider value={fetchImage}>
        <WorkspaceImageContext.Provider value={imageContext}>
        <TranscriptEditContext.Provider value={editApi}>
        <div className="timeline" ref={scrollRef} onWheel={follow.onWheel} onScroll={follow.onScroll}>
          <div className="timeline-inner">
            {items.length === 0
              ? (emptyState ?? (
                  <div className="empty-timeline">
                    <div className="empty-title">Start a session</div>
                    <p>Ask CodeAgents to inspect, edit, test, or explain this workspace.</p>
                  </div>
                ))
              : null}
            {items.map((item) => (
              <TimelineEntry
                item={item}
                key={item.id}
                onApproveTool={onApproveTool}
                onRejectTool={onRejectTool}
              />
            ))}
            {awaitingModel && items.length > 0 && <ModelStreamActivity lastItem={items.at(-1)} />}
            {items.length > 0 ? footer : null}
            {/* Empty growth area beneath the chat: lets the pinned user message
                scroll to the top edge of the viewport on short conversations. */}
            <div className="timeline-tail" ref={tailRef} aria-hidden />
          </div>
        </div>
        </TranscriptEditContext.Provider>
        {imagePreview && fetchWorkspaceImage && (
          <WorkspaceImagePreview preview={imagePreview} fetchImage={fetchWorkspaceImage}
            onClose={() => setImagePreview(null)} />
        )}
        </WorkspaceImageContext.Provider>
        </FetchImageContext.Provider>
      </AudioSrcContext.Provider>
    </OpenFileContext.Provider>
  );
}

/** Whether anything follows the stored message ``messageIndex`` in the
 *  timeline (a rerun of it would drop that). */
export function hasItemsAfter(items: TimelineItem[], messageIndex: number): boolean {
  const pos = items.findIndex((i) => i.kind === "message" && i.messageIndex === messageIndex);
  return pos >= 0 && pos < items.length - 1;
}

// Memoised: unchanged items keep their identity across live events, so
// only the rows that actually changed re-render (and re-parse markdown).
const TimelineEntry = memo(function TimelineEntry({
  item,
  onApproveTool,
  onRejectTool,
}: {
  item: TimelineItem;
  onApproveTool: (decisionId: string) => void;
  onRejectTool: (decisionId: string) => void;
}) {
  switch (item.kind) {
    case "message": {
      const isAssistant = item.role === "assistant";
      return (
        <article
          className={`timeline-message timeline-message-${item.role}`}
          data-message-id={item.id}
          data-mode={item.mode}
        >
          {item.text ? (
            isAssistant ? (
              <Markdown source={item.text} />
            ) : (
              <div className="message-body">{item.text}</div>
            )
          ) : item.audio?.length ? null : (
            <div className="message-body">(attachment only)</div>
          )}
          {item.audio?.length ? (
            <div className="message-audio">
              {item.audio.map((clip, i) => (
                <AudioClip
                  clip={clip}
                  key={`${clip.attachmentId ?? clip.name}-${i}`}
                  messageIndex={item.role === "user" ? item.messageIndex : undefined}
                />
              ))}
            </div>
          ) : null}
          {item.attachments.length > 0 ? (
            <div className="message-attachments">
              {item.attachments.map((attachment) => (
                <span key={attachment}>{attachment}</span>
              ))}
            </div>
          ) : null}
        </article>
      );
    }
    case "assistant-live":
      return (
        <article className="timeline-message timeline-message-assistant live">
          <Markdown source={item.content} />
        </article>
      );
    case "thinking":
      return (
        <article className="thinking-block">
          <Markdown source={item.content} />
        </article>
      );
    case "tool":
      return (
        <ToolCard
          item={item}
          onApproveTool={onApproveTool}
          onRejectTool={onRejectTool}
        />
      );
    case "terminal":
      return (
        <article className="terminal-inline">
          <span>terminal {item.sessionId}</span>
          <pre>{item.chunk}</pre>
        </article>
      );
    case "model":
      return (
        <article className="notice-row" title={item.reason}>
          <StatusIcon status="muted" /> model: {item.model || "loading"}
          {item.auto ? " · auto" : ""}
          {item.reason ? <span className="model-route-reason"> — {item.reason}</span> : null}
        </article>
      );
    case "transcript":
      return (
        <article className="notice-row transcript-row" title={item.engine ? `speech-to-text: ${item.engine}` : undefined}>
          <StatusIcon status="muted" /> transcript: «{item.text}»
        </article>
      );
    case "notice":
      if (isSlowNotice(item.message)) {
        // Throttling / swap: worth noticing, not worth alarming.
        return (
          <article className="notice-row notice-slow" title={item.message}>
            <span aria-hidden className="slow-glyph">
              ◔
            </span>{" "}
            {slowNoticeText(item.message)}
          </article>
        );
      }
      return (
        <article className={`notice-row notice-${item.level}`}>
          <StatusIcon status={item.level === "error" ? "error" : "muted"} />{" "}
          {item.message}
        </article>
      );
    case "done":
      return (
        <article className="notice-row">
          <StatusIcon status="done" /> done {item.model ? `· ${item.model}` : ""}{" "}
          {item.stopReason ? `· ${item.stopReason}` : ""}
        </article>
      );
    case "error":
      return (
        <article className="notice-row notice-error">
          <StatusIcon status="error" /> {item.message}
        </article>
      );
  }
});

function ModelStreamActivity({ lastItem }: { lastItem: TimelineItem | undefined }) {
  const [quietSince, setQuietSince] = useState<number | null>(null);
  useEffect(() => {
    setQuietSince(null);
    if (lastItem?.kind === "tool" && lastItem.status === "running") return;
    const startedAt = Date.now();
    const timer = window.setTimeout(() => setQuietSince(startedAt), 2500);
    return () => window.clearTimeout(timer);
  }, [lastItem]);
  if (quietSince === null) return null;
  return (
    <div className="model-stream-activity" role="status">
      <span className="tool-spinner" aria-hidden="true" />
      <span>Ожидание данных от модели<ToolElapsed startedAt={quietSince} /></span>
    </div>
  );
}

function ToolCard({
  item,
  onApproveTool,
  onRejectTool,
}: {
  item: Extract<TimelineItem, { kind: "tool" }>;
  onApproveTool: (decisionId: string) => void;
  onRejectTool: (decisionId: string) => void;
}) {
  const fetchImage = useContext(FetchImageContext);
  const image = item.status === "done" ? toolImageRef(item.name, item.output) : null;
  const isRunning = item.status === "running";
  const generating = isRunning && item.args === "";
  const fullArgs = item.args || item.deltas || "";
  const writeResult = fileWriteResult(item.name, item.output);
  const needsTarget = writeResult?.needsTarget === true;
  const summary = generating ? "" : writeResult?.path ?? summarizeToolArgs(item.name, fullArgs);
  const liveArgs = generating ? toolArgumentPreview(item.name, item.deltas) : null;
  const preview = liveArgs?.text.slice(-6000);
  const previewRef = useRef<HTMLPreElement | null>(null);
  const follow = useScrollFollow();
  useLayoutEffect(() => {
    if (previewRef.current) follow.update(previewRef.current);
  }, [preview, follow]);
  return (
    <article className={`tool-card tool-card-${item.status}`}>
      <div className="tool-tree">
        <span className="tree-glyph">└─</span>
        {isRunning ? <span aria-hidden="true" className="tool-spinner" />
          : !needsTarget && <StatusIcon status={item.status} />}
        <strong className="tool-name">{item.name}</strong>
        {summary && <ToolSummary summary={summary} writtenPath={writeResult?.path} link={!needsTarget} />}
        <span className="tool-meta">
          {generating ? "Генерация вызова" : needsTarget ? "Выбор файла" : item.status}
          {item.startedAt > 0 && (isRunning || item.completedAt !== undefined) ? (
            <ToolElapsed startedAt={item.startedAt} completedAt={item.completedAt} />
          ) : null}
        </span>
      </div>
      {preview ? (
        <pre ref={previewRef} onScroll={follow.onScroll} onWheel={follow.onWheel} aria-label={liveArgs?.label} className="tool-live-source">{preview}</pre>
      ) : null}
      {!generating && fullArgs && fullArgs !== summary ? (
        <details className="tool-details">
          <summary>arguments</summary>
          <pre className="tool-input">{fullArgs}</pre>
        </details>
      ) : null}
      {item.warning ? <div className="tool-warning">{item.warning}</div> : null}
      {image && fetchImage ? (
        <ToolImage key={`${image.id}:${image.mime}`} image={image} fetchImage={fetchImage} />
      ) : item.output ? <pre className="tool-output">{item.output}</pre> : null}
      {item.diff ? <DiffCard diff={item.diff} /> : null}
      {item.status === "pending" && item.decisionId ? (
        <div className="tool-actions">
          <button onClick={() => onRejectTool(item.decisionId!)} type="button">
            Reject
          </button>
          <button onClick={() => onApproveTool(item.decisionId!)} type="button">
            Approve
          </button>
        </div>
      ) : null}
    </article>
  );
}

function ToolElapsed({ startedAt, completedAt }: { startedAt: number; completedAt?: number }) {
  const [now, setNow] = useState(Date.now);
  useEffect(() => {
    if (completedAt !== undefined) return;
    const id = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(id);
  }, [completedAt]);
  const seconds = Math.max(0, Math.floor(((completedAt ?? now) - startedAt) / 1000));
  return <> · {seconds}s</>;
}

function ToolSummary({ summary, writtenPath, link }: { summary: string; writtenPath?: string; link: boolean }) {
  const open = useContext(OpenFileContext);
  const ref = open && link ? (writtenPath ? { path: writtenPath } : parseFileRef(summary)) : null;
  if (ref) {
    return (
      <span className="tool-summary">
        <FileRefButton fileRef={ref}>{summary}</FileRefButton>
      </span>
    );
  }
  return <span className="tool-summary">{summary}</span>;
}

function DiffCard({ diff }: { diff: NonNullable<Extract<TimelineItem, { kind: "tool" }>["diff"]> }) {
  return (
    <div className="diff-card">
      <div className="diff-header">
        <span>{diff.path ? `diff · ${diff.path}` : "diff"}</span>
        <span>
          +{diff.added} -{diff.removed}
        </span>
      </div>
      <pre>
        {diff.preview.map((line, i) => (
          <div
            className={
              line.startsWith("+")
                ? "diff-add"
                : line.startsWith("-")
                  ? "diff-del"
                  : "diff-meta"
            }
            key={i}
          >
            {line}
          </div>
        ))}
      </pre>
      <EditReviewControls editId={diff.editId} />
    </div>
  );
}
