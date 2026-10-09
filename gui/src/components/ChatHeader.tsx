import type { CSSProperties } from "react";
import type { InferenceModel } from "../lib/api";
import { MODE_COLORS } from "../lib/modeColors";
import type { ConnectionState } from "../lib/runStore";
import { SESSION_MODES, type SessionMode } from "../lib/sessionsApi";
import { IconPlus, IconSidebar, IconStop } from "./Icons";

export function ChatHeader({
  title,
  projectName,
  projectPath,
  cwd,
  mode,
  model,
  models,
  running,
  awaiting,
  connection,
  showSidebarToggle,
  onToggleSidebar,
  onModeChange,
  onModelChange,
  onStop,
  onRename,
  onNewChat,
}: {
  title: string;
  projectName: string | null;
  projectPath: string | null;
  /** The agent's current directory, when it differs from the project root. */
  cwd: string | null;
  mode: SessionMode;
  model: string;
  models: InferenceModel[];
  running: boolean;
  awaiting: boolean;
  connection: ConnectionState;
  showSidebarToggle: boolean;
  onToggleSidebar: () => void;
  onModeChange: (mode: SessionMode) => void;
  onModelChange: (model: string) => void;
  onStop: () => void;
  onRename: (() => void) | null;
  /** Shown when there is no sidebar (embedded in an editor). */
  onNewChat: (() => void) | null;
}) {
  const modelKnown = !model || models.some((m) => (m.runtime_model || m.key) === model);
  return (
    <header className="chat-header">
      <div className="chat-header-main">
        {showSidebarToggle ? (
          <button
            aria-label="Show sidebar"
            className="icon-button"
            onClick={onToggleSidebar}
            title="Show sidebar (⌘B)"
            type="button"
          >
            <IconSidebar />
          </button>
        ) : null}
        <div className="chat-header-titles">
          <h1
            className={`chat-header-title${onRename ? " editable" : ""}`}
            onDoubleClick={onRename ?? undefined}
            title={onRename ? `${title} — double-click to rename` : title}
          >
            {title}
          </h1>
          {projectName ? (
            <div
              className="chat-header-path"
              title={
                cwd && cwd !== projectPath
                  ? `${projectPath ?? ""}\nagent cwd: ${cwd}`
                  : (projectPath ?? undefined)
              }
            >
              <span className="chat-header-project">{projectName}</span>
              {projectPath ? <span className="chat-header-root">{projectPath}</span> : null}
            </div>
          ) : null}
        </div>
      </div>
      <div className="chat-header-controls">
        {onNewChat ? (
          <button
            aria-label="New chat"
            className="icon-button"
            onClick={onNewChat}
            title="New chat (⌘N)"
            type="button"
          >
            <IconPlus />
          </button>
        ) : null}
        {connection === "reconnecting" ? (
          <span className="conn-note" title="Lost the event stream; reconnecting">
            reconnecting…
          </span>
        ) : null}
        <div aria-label="Mode" className="mode-switch" role="radiogroup">
          {SESSION_MODES.map((m) => (
            <button
              aria-checked={m === mode}
              className={m === mode ? "active" : ""}
              data-mode={m}
              key={m}
              onClick={() => onModeChange(m)}
              role="radio"
              style={{ "--mode-accent": MODE_COLORS[m] } as CSSProperties}
              title={`${m} mode (Tab cycles)`}
              type="button"
            >
              {m}
            </button>
          ))}
        </div>
        <select
          aria-label="Model"
          className="model-select"
          onChange={(e) => onModelChange(e.target.value)}
          title="Model for the next message"
          value={model}
        >
          <option value="">default model</option>
          {!modelKnown ? <option value={model}>{model}</option> : null}
          {models.map((m) => {
            const id = m.runtime_model || m.key;
            return (
              <option key={`${m.key}-${id}`} value={id}>
                {m.display_name || id}
              </option>
            );
          })}
        </select>
        {running ? (
          <button
            className={`stop-button${awaiting ? " awaiting" : ""}`}
            onClick={onStop}
            title="Cancel the run (Esc)"
            type="button"
          >
            <IconStop size={12} />
            <span>Stop</span>
          </button>
        ) : null}
      </div>
    </header>
  );
}
