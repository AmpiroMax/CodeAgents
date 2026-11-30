import type { CSSProperties, ReactNode } from "react";
import { normalizePermissionLevel, PERMISSION_LABELS, type PermissionLevel } from "../lib/agentPermissions";
import { MODE_COLORS } from "../lib/modeColors";
import type { ModelGroup } from "../lib/models";
import type { ConnectionState } from "../lib/runStore";
import { MODE_LABELS, SESSION_MODES, type SessionMode } from "../lib/sessionModes";
import { IconPlus, IconSidebar, IconStop } from "./Icons";
import { DockChatMenu } from "./DockLayout";
import { ModelPicker } from "./ModelPicker";
import { ReasoningPicker, type ReasoningPickerProps } from "./ReasoningPicker";

export function ChatHeader({
  title,
  projectName,
  projectPath,
  cwd,
  mode,
  model,
  modelGroups,
  reasoning,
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
  previewOpen = false,
  onTogglePreview = null,
  extraControls = null,
  selectedPermission = "default",
  activePermissionLevel,
  onPermissionChange,
  permissionSaving = false,
  modelPickerOpenRequest = 0,
  runtimeBase,
}: {
  title: string;
  projectName: string | null;
  projectPath: string | null;
  /** The agent's current directory, when it differs from the project root. */
  cwd: string | null;
  mode: SessionMode;
  model: string;
  /** Models by provider (see ``buildModelGroups``). */
  modelGroups: ModelGroup[];
  reasoning?: ReasoningPickerProps | null;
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
  /** Page preview side panel (see PreviewPanel). */
  previewOpen?: boolean;
  onTogglePreview?: (() => void) | null;
  /** Extra items at the start of the controls (the background-tasks indicator). */
  extraControls?: ReactNode;
  selectedPermission?: PermissionLevel;
  activePermissionLevel?: PermissionLevel;
  permissionSaving?: boolean;
  onPermissionChange?: (level: PermissionLevel) => void;
  /** Bump to open the model picker (stop banner → «Сменить модель»). */
  modelPickerOpenRequest?: number;
  runtimeBase?: string;
}) {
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
        <div className="dock-grip chat-dock-grip" title="Drag Chat">
          <span className="dock-grip-dots" aria-hidden="true">⠿</span>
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
        <DockChatMenu />
      </div>
      <div className="chat-header-controls">
        {extraControls}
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
        {onTogglePreview ? (
          <button
            aria-label={previewOpen ? "Hide page preview" : "Preview page"}
            aria-pressed={previewOpen}
            className={`icon-button${previewOpen ? " active" : ""}`}
            onClick={onTogglePreview}
            title={previewOpen ? "Hide page preview" : "Preview the project's HTML page"}
            type="button"
          >
            <svg aria-hidden fill="none" height="15" stroke="currentColor" strokeWidth="1.4" viewBox="0 0 16 16" width="15">
              <rect height="11" rx="1.5" width="13" x="1.5" y="2.5" />
              <path d="M1.5 5.5h13M9.5 5.5v8" />
            </svg>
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
              title={`${MODE_LABELS[m]} mode (Tab cycles)`}
              type="button"
            >
              {MODE_LABELS[m]}
            </button>
          ))}
        </div>
        {mode === "agent" && onPermissionChange ? (
          <select
            aria-label="Agent permissions"
            disabled={permissionSaving}
            className={`agent-permissions${(activePermissionLevel ?? selectedPermission) === "full_access" ? " is-full-access" : ""}`}
            onChange={(event) => onPermissionChange(normalizePermissionLevel(event.currentTarget.value))}
            title="Applies immediately to the current Agent run and future messages in this chat. Minimal asks for each tool call. Full access asks before file removal and recognized destructive commands."
            value={activePermissionLevel ?? selectedPermission}
          >
            {Object.entries(PERMISSION_LABELS).map(([level, label]) => (
              <option key={level} value={level}>{label}</option>
            ))}
          </select>
        ) : null}
        {activePermissionLevel ? (
          <span className="current-permissions">Current run · {PERMISSION_LABELS[activePermissionLevel]}</span>
        ) : null}
        <ModelPicker
          groups={modelGroups}
          onChange={onModelChange}
          openRequest={modelPickerOpenRequest}
          runtimeBase={runtimeBase}
          value={model}
        />
        {reasoning ? <ReasoningPicker {...reasoning} /> : null}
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
