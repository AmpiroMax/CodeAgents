import type { Project } from "../lib/sessionsApi";

/** What the timeline shows before the first message. */
export function EmptyState({
  hasChat,
  chatLoaded,
  project,
  noProjects,
  onNewProject,
}: {
  hasChat: boolean;
  chatLoaded: boolean;
  project: Project | null;
  noProjects: boolean;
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
        {project ? `New chat in ${project.name}` : noProjects ? "Welcome" : "New chat"}
      </div>
      {project ? (
        <p>
          The agent works in <code>{project.root}</code>. Start several chats to run agents on
          different tasks in parallel.
        </p>
      ) : noProjects ? (
        <p>Create a project — a working folder — and start chatting. Each chat runs its own agent.</p>
      ) : null}
      {noProjects && onNewProject ? (
        <button className="ca-button ca-button-primary" onClick={onNewProject} type="button">
          New project
        </button>
      ) : null}
    </div>
  );
}
