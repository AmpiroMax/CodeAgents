import type { Project } from "../lib/sessionsApi";

/** What the timeline shows before the first message. */
export function EmptyState({
  hasChat,
  chatLoaded,
  project,
  onNewProject,
}: {
  hasChat: boolean;
  chatLoaded: boolean;
  project: Project | null;
  /** null hides the button (e.g. when embedded). */
  onNewProject: (() => void) | null;
}) {
  if (hasChat) {
    return (
      <div className="empty-timeline">
        <div className="empty-title">{chatLoaded ? "No messages yet" : "Loading…"}</div>
      </div>
    );
  }
  return (
    <div className="empty-timeline">
      <div className="empty-title">
        {project ? `New chat in ${project.name}` : "New chat"}
      </div>
      {project ? (
        <p>
          The agent works in <code>{project.root}</code>. Start several chats to run agents on
          different tasks in parallel.
        </p>
      ) : (
        <p>Your first message creates a working folder in <code>~/Documents/CodeAgents/</code>.</p>
      )}
      {!project && onNewProject ? (
        <button className="ca-button" onClick={onNewProject} type="button">
          Choose a project folder…
        </button>
      ) : null}
    </div>
  );
}
