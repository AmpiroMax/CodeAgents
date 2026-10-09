import { useCallback, useRef, type MouseEvent as ReactMouseEvent, type PointerEvent } from "react";
import type { Project } from "../lib/sessionsApi";
import { relativeTime, type SidebarChat, type SidebarGroup } from "../lib/sidebar";
import type { MenuItem, MenuRequest } from "./ContextMenu";
import { versionLabel } from "./StatusBar";
import { IconChevron, IconFolder, IconMore, IconPlus, IconSearch, IconSidebar } from "./Icons";

export const SIDEBAR_MIN = 200;
export const SIDEBAR_MAX = 480;
export const SIDEBAR_DEFAULT = 260;

export function clampSidebarWidth(width: number): number {
  if (!Number.isFinite(width)) return SIDEBAR_DEFAULT;
  return Math.round(Math.min(SIDEBAR_MAX, Math.max(SIDEBAR_MIN, width)));
}

export type SidebarProps = {
  groups: SidebarGroup[];
  width: number;
  loaded: boolean;
  error: string | null;
  connected: boolean;
  healthOk: boolean | null;
  serverVersion: string;
  draftProjectId: string | null;
  onResize: (width: number) => void;
  onCollapse: () => void;
  onToggleGroup: (key: string) => void;
  onSelectChat: (chat: SidebarChat) => void;
  onNewChat: (projectId: string) => void;
  onNewProject: () => void;
  onOpenPalette: () => void;
  onOpenMenu: (menu: MenuRequest) => void;
  chatMenuItems: (chat: SidebarChat) => MenuItem[];
  projectMenuItems: (project: Project) => MenuItem[];
};

function ChatStatus({ chat }: { chat: SidebarChat }) {
  switch (chat.status) {
    case "running":
      return <span aria-label="running" className="chat-status spinner" role="img" />;
    case "awaiting_approval":
      return (
        <span aria-label="awaiting approval" className="chat-status approval" role="img" title="Waiting for your approval">
          !
        </span>
      );
    case "error":
      return <span aria-label="error" className="chat-status dot error" role="img" title="Last run failed" />;
    default:
      return chat.unseen ? (
        <span aria-label="new activity" className="chat-status dot unseen" role="img" title="Finished while you were away" />
      ) : (
        <span aria-hidden className="chat-status dot idle" />
      );
  }
}

export function Sidebar(props: SidebarProps) {
  const {
    groups,
    width,
    onResize,
    onOpenMenu,
    chatMenuItems,
    projectMenuItems,
  } = props;
  const drag = useRef<{ startX: number; startWidth: number } | null>(null);

  const onPointerDown = (event: PointerEvent<HTMLDivElement>) => {
    drag.current = { startX: event.clientX, startWidth: width };
    event.currentTarget.setPointerCapture(event.pointerId);
    document.body.classList.add("resizing");
  };
  const onPointerMove = (event: PointerEvent<HTMLDivElement>) => {
    if (!drag.current) return;
    onResize(clampSidebarWidth(drag.current.startWidth + event.clientX - drag.current.startX));
  };
  const onPointerUp = (event: PointerEvent<HTMLDivElement>) => {
    drag.current = null;
    event.currentTarget.releasePointerCapture(event.pointerId);
    document.body.classList.remove("resizing");
  };

  const openMenuAt = useCallback(
    (event: ReactMouseEvent, items: MenuItem[]) => {
      event.preventDefault();
      event.stopPropagation();
      const target = event.currentTarget as HTMLElement;
      if (event.type === "contextmenu") {
        onOpenMenu({ x: event.clientX, y: event.clientY, items });
      } else {
        const r = target.getBoundingClientRect();
        onOpenMenu({ x: r.left, y: r.bottom + 4, items });
      }
    },
    [onOpenMenu],
  );

  return (
    <aside className="sidebar" style={{ width }}>
      <div className="sidebar-top">
        <div className="sidebar-brand">
          <span className="brand-mark" aria-hidden>
            ◆
          </span>
          <span className="brand-name">CodeAgents</span>
        </div>
        <button
          aria-label="Search and commands"
          className="icon-button"
          onClick={props.onOpenPalette}
          title="Commands (⌘K)"
          type="button"
        >
          <IconSearch />
        </button>
        <button
          aria-label="Hide sidebar"
          className="icon-button"
          onClick={props.onCollapse}
          title="Hide sidebar (⌘B)"
          type="button"
        >
          <IconSidebar />
        </button>
      </div>

      <button className="sidebar-new-project" onClick={props.onNewProject} type="button">
        <IconPlus size={14} />
        <span>New project</span>
      </button>

      <nav aria-label="Projects" className="sidebar-scroll">
        {props.error && groups.length === 0 ? (
          <div className="sidebar-empty error">Can't load projects: {props.error}</div>
        ) : null}
        {props.loaded && !props.error && groups.length === 0 ? (
          <div className="sidebar-empty">No projects yet. Create one to start a chat.</div>
        ) : null}
        {groups.map((group) => {
          const project = group.project;
          return (
            <section className="project-group" key={group.key}>
              <div
                className={`project-header${
                  project && props.draftProjectId === project.id ? " drafting" : ""
                }`}
                onContextMenu={project ? (e) => openMenuAt(e, projectMenuItems(project)) : undefined}
                title={group.root || group.name}
              >
                <button
                  aria-expanded={!group.collapsed}
                  className="project-toggle"
                  onClick={() => props.onToggleGroup(group.key)}
                  type="button"
                >
                  <IconChevron className={`chevron${group.collapsed ? "" : " open"}`} size={12} />
                  <IconFolder className="project-icon" size={14} />
                  <span className="project-name">{group.name}</span>
                  {group.collapsed && group.running + group.awaiting > 0 ? (
                    <span className="project-activity" title={`${group.running} running · ${group.awaiting} awaiting approval`}>
                      {group.awaiting > 0 ? (
                        <span className="chat-status approval">!</span>
                      ) : (
                        <span className="chat-status spinner" />
                      )}
                    </span>
                  ) : null}
                </button>
                {project ? (
                  <span className="row-actions">
                    <button
                      aria-label={`New chat in ${group.name}`}
                      className="icon-button small"
                      onClick={() => props.onNewChat(project.id)}
                      title="New chat"
                      type="button"
                    >
                      <IconPlus size={14} />
                    </button>
                    <button
                      aria-label={`Project actions for ${group.name}`}
                      className="icon-button small"
                      onClick={(e) => openMenuAt(e, projectMenuItems(project))}
                      title="More"
                      type="button"
                    >
                      <IconMore size={14} />
                    </button>
                  </span>
                ) : null}
              </div>
              {group.collapsed ? null : (
                <ul className="chat-list">
                  {group.chats.map((chat) => (
                    <li key={chat.id}>
                      <div
                        aria-current={chat.active ? "page" : undefined}
                        className={`chat-row${chat.active ? " active" : ""}${
                          chat.unseen ? " unseen" : ""
                        }`}
                        data-mode={chat.mode}
                        onClick={() => props.onSelectChat(chat)}
                        onContextMenu={(e) => openMenuAt(e, chatMenuItems(chat))}
                        onKeyDown={(e) => {
                          if (e.key === "Enter" || e.key === " ") {
                            e.preventDefault();
                            props.onSelectChat(chat);
                          }
                        }}
                        role="button"
                        tabIndex={0}
                        title={chat.title || "Untitled chat"}
                      >
                        <ChatStatus chat={chat} />
                        <span className="chat-title">{chat.title || "Untitled chat"}</span>
                        {chat.inbox_unread > 0 ? (
                          <span
                            className="inbox-badge"
                            title={`${chat.inbox_unread} message(s) from other sessions waiting for the next run`}
                          >
                            {chat.inbox_unread}
                          </span>
                        ) : null}
                        <span className="chat-time">{relativeTime(chat.updated_at)}</span>
                        <button
                          aria-label="Chat actions"
                          className="icon-button small row-more"
                          onClick={(e) => openMenuAt(e, chatMenuItems(chat))}
                          type="button"
                        >
                          <IconMore size={14} />
                        </button>
                      </div>
                    </li>
                  ))}
                  {project && group.chats.length === 0 ? (
                    <li>
                      <button
                        className="chat-row new-chat-row"
                        onClick={() => props.onNewChat(project.id)}
                        type="button"
                      >
                        <IconPlus size={12} />
                        <span className="chat-title">New chat</span>
                      </button>
                    </li>
                  ) : null}
                </ul>
              )}
            </section>
          );
        })}
      </nav>

      <div className="sidebar-footer">
        <span
          className={`conn-dot${props.healthOk === false ? " off" : props.connected ? " on" : ""}`}
          title={
            props.healthOk === false
              ? "Backend offline"
              : props.connected
                ? "Live session updates connected"
                : "Connecting to session updates…"
          }
        />
        <span className="footer-text">
          {props.healthOk === false
            ? "backend offline"
            : props.serverVersion
              ? versionLabel(props.serverVersion)
              : "connecting…"}
        </span>
        <button className="footer-kbd" onClick={props.onOpenPalette} type="button">
          ⌘K
        </button>
      </div>

      <div
        aria-label="Resize sidebar"
        aria-orientation="vertical"
        className="sidebar-resizer"
        onDoubleClick={() => onResize(SIDEBAR_DEFAULT)}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        role="separator"
      />
    </aside>
  );
}
