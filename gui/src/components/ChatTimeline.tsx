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
import { isSlowNotice, slowNoticeText } from "../lib/runInsights";
import { summarizeToolArgs, type AudioRef, type TimelineItem } from "../lib/timeline";
import { EditReviewControls } from "./EditReviewControls";
import { IconWave } from "./Icons";
import { TranscriptBlock, TranscriptEditContext, type TranscriptEditApi } from "./TranscriptEditor";

const STICK_THRESHOLD_PX = 80;
const PIN_TOP_OFFSET_PX = 12;

/** When set (embedded in VS Code / Cursor), file references in markdown and
 *  tool cards become buttons that ask the host to open the file. */
const OpenFileContext = createContext<((ref: FileRef) => void) | null>(null);

export type AudioSrcFor = (attachmentId: string, opts?: { wav?: boolean }) => string;

/** Playback URL of a chat attachment (``GET /chats/{id}/attachments/{aid}``). */
const AudioSrcContext = createContext<AudioSrcFor | null>(null);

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
  a({ href, children }) {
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
        remarkPlugins={[remarkGfm]}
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
  emptyState,
  transcriptEdit = null,
  footer = null,
}: {
  items: TimelineItem[];
  onApproveTool: (decisionId: string) => void;
  onRejectTool: (decisionId: string) => void;
  onOpenFile?: (ref: FileRef) => void;
  /** Playback URL for a recording of this chat. */
  audioSrc?: AudioSrcFor;
  emptyState?: ReactNode;
  /** Correcting voice transcripts («Исправить расшифровку»); ``null``
   *  while a run is active. */
  transcriptEdit?: Pick<TranscriptEditApi, "submit"> | null;
  /** Rendered after the last item (the stop banner). */
  footer?: ReactNode;
}) {
  const scrollRef = useRef<HTMLDivElement | null>(null);
  // Spacer at the very bottom of the timeline. We size it imperatively so
  // that, after a new user message arrives, there's always enough room
  // *below* that message for it to scroll up to the viewport's top edge —
  // even when the chat is short. Without this spacer, ``scrollHeight ==
  // clientHeight`` and our pin computation clamps to 0 (no movement).
  const tailRef = useRef<HTMLDivElement | null>(null);
  // When the user opens a chat from history we want the bottom in view; when
  // they send a new message we instead pin that message to the TOP of the
  // viewport (Cursor-style), so the assistant's response grows downward into
  // an empty area and the user can naturally scroll up to re-read context.
  const stickBottomRef = useRef(true);
  const pinnedUserIdRef = useRef<string | null>(null);

  useEffect(() => {
    const node = scrollRef.current;
    if (!node) {
      return;
    }
    const onWheel = (event: WheelEvent) => {
      if (event.deltaY < 0) {
        stickBottomRef.current = false;
      } else {
        const distanceFromBottom =
          node.scrollHeight - node.scrollTop - node.clientHeight;
        stickBottomRef.current = distanceFromBottom <= STICK_THRESHOLD_PX;
      }
    };
    const onScroll = () => {
      const distanceFromBottom =
        node.scrollHeight - node.scrollTop - node.clientHeight;
      stickBottomRef.current = distanceFromBottom <= STICK_THRESHOLD_PX;
    };
    node.addEventListener("wheel", onWheel, { passive: true });
    node.addEventListener("scroll", onScroll, { passive: true });
    return () => {
      node.removeEventListener("wheel", onWheel);
      node.removeEventListener("scroll", onScroll);
    };
  }, []);

  useLayoutEffect(() => {
    const node = scrollRef.current;
    if (!node) {
      return;
    }
    const lastUserId = lastUserMessageId(items);
    const isNewPin = !!lastUserId && lastUserId !== pinnedUserIdRef.current;

    // Recompute the spacer on every items change while a user message is
    // pinned. The spacer height is "viewport − everything-below-the-pin"
    // (clamped to ≥0) so the pin can always be at the top.
    const sizeTail = () => {
      const tail = tailRef.current;
      if (!tail) return;
      const target = lastUserId
        ? node.querySelector<HTMLElement>(
            `[data-message-id="${CSS.escape(lastUserId)}"]`,
          )
        : null;
      if (!target) {
        tail.style.height = "0px";
        return;
      }
      const tRect = target.getBoundingClientRect();
      const cRect = node.getBoundingClientRect();
      const distFromTopOfPin = tRect.top - cRect.top + node.scrollTop;
      const totalContent = node.scrollHeight - tail.offsetHeight;
      const belowPin = totalContent - distFromTopOfPin - target.offsetHeight;
      const want = node.clientHeight - target.offsetHeight - belowPin - PIN_TOP_OFFSET_PX;
      tail.style.height = `${Math.max(0, want)}px`;
    };

    if (isNewPin) {
      pinnedUserIdRef.current = lastUserId;
      stickBottomRef.current = false;
    }

    sizeTail();

    if (isNewPin) {
      const target = node.querySelector<HTMLElement>(
        `[data-message-id="${CSS.escape(lastUserId!)}"]`,
      );
      if (target) {
        const apply = () => {
          sizeTail();
          const tRect = target.getBoundingClientRect();
          const cRect = node.getBoundingClientRect();
          const targetTop = node.scrollTop + (tRect.top - cRect.top);
          const max = node.scrollHeight - node.clientHeight;
          node.scrollTo({
            top: Math.min(max, Math.max(0, targetTop - PIN_TOP_OFFSET_PX)),
            behavior: "auto",
          });
        };
        apply();
        requestAnimationFrame(apply);
        return;
      }
    }
    if (stickBottomRef.current) {
      node.scrollTop = node.scrollHeight;
    }
  }, [items]);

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
        <TranscriptEditContext.Provider value={editApi}>
        <div className="timeline" ref={scrollRef}>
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
            {items.length > 0 ? footer : null}
            {/* Empty growth area beneath the chat: lets the pinned user message
                scroll to the top edge of the viewport on short conversations. */}
            <div className="timeline-tail" ref={tailRef} aria-hidden />
          </div>
        </div>
        </TranscriptEditContext.Provider>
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

function ToolCard({
  item,
  onApproveTool,
  onRejectTool,
}: {
  item: Extract<TimelineItem, { kind: "tool" }>;
  onApproveTool: (decisionId: string) => void;
  onRejectTool: (decisionId: string) => void;
}) {
  const isRunning = item.status === "running";
  // Persisted tools come from saved chats with ``startedAt: 0`` (we don't
  // know the original wall-clock). Showing ``Date.now() / 1000 sec`` would
  // print a 10-digit unix timestamp, so suppress elapsed in that case.
  const elapsedKnown = item.startedAt > 0;
  const elapsed = elapsedKnown
    ? Math.max(
        0,
        Math.round(((item.completedAt ?? Date.now()) - item.startedAt) / 1000),
      )
    : null;
  const summary = summarizeToolArgs(item.name, item.args || item.deltas);
  const fullArgs = item.deltas || item.args || "";
  return (
    <article className={`tool-card tool-card-${item.status}`}>
      <div className="tool-tree">
        <span className="tree-glyph">└─</span>
        <StatusIcon
          status={
            item.status === "done"
              ? "done"
              : item.status === "pending"
                ? "pending"
                : item.status === "error"
                  ? "error"
                  : "running"
          }
        />
        <strong className="tool-name">{item.name}</strong>
        {summary ? <ToolSummary summary={summary} /> : null}
        <span className="tool-meta">
          {isRunning ? "running" : item.status}
          {elapsed !== null ? ` · ${elapsed}s` : null}
        </span>
      </div>
      {fullArgs && fullArgs !== summary ? (
        <details className="tool-details">
          <summary>arguments</summary>
          <pre className="tool-input">{fullArgs}</pre>
        </details>
      ) : null}
      {item.warning ? <div className="tool-warning">{item.warning}</div> : null}
      {item.output ? <pre className="tool-output">{item.output}</pre> : null}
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

function ToolSummary({ summary }: { summary: string }) {
  const open = useContext(OpenFileContext);
  const ref = open ? parseFileRef(summary) : null;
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
