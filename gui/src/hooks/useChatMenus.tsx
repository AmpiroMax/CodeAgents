import { useCallback } from "react";
import type { ConfirmRequest, PromptRequest } from "../components/ConfirmDialog";
import type { MenuItem } from "../components/ContextMenu";
import type { Project } from "../lib/sessionsApi";
import type { SidebarChat } from "../lib/sidebar";

export type ChatDialog =
  | { kind: "confirm"; request: ConfirmRequest }
  | { kind: "prompt"; request: PromptRequest }
  | { kind: "project" };

/**
 * Rename/delete flows for chats and projects (context menus, palette,
 * header) — all through in-app dialogs, never ``window.prompt/confirm``.
 */
export function useChatMenus(deps: {
  openDialog: (dialog: ChatDialog) => void;
  openChat: (chatId: string) => void;
  startDraft: (projectId: string | null) => void;
  renameChat: (chatId: string, title: string) => Promise<void>;
  deleteChat: (chatId: string) => Promise<void>;
  renameProject: (projectId: string, name: string) => Promise<void>;
  deleteProject: (projectId: string) => Promise<void>;
  /** Called after a chat was deleted (drop cached state, leave the view). */
  onChatDeleted: (chatId: string, projectId: string | null) => void;
  onProjectDeleted: (projectId: string) => void;
}) {
  const {
    openDialog,
    openChat,
    startDraft,
    renameChat,
    deleteChat,
    renameProject,
    deleteProject,
    onChatDeleted,
    onProjectDeleted,
  } = deps;

  const renameChatDialog = useCallback(
    (chatId: string, current: string) =>
      openDialog({
        kind: "prompt",
        request: {
          title: "Rename chat",
          initial: current,
          confirmLabel: "Rename",
          onSubmit: (value) => renameChat(chatId, value),
        },
      }),
    [openDialog, renameChat],
  );

  const deleteChatDialog = useCallback(
    (chatId: string, label: string, projectId: string | null) =>
      openDialog({
        kind: "confirm",
        request: {
          title: "Delete chat?",
          message: (
            <>
              <strong>{label || "Untitled chat"}</strong> and its history will be removed from disk.
            </>
          ),
          confirmLabel: "Delete",
          danger: true,
          onConfirm: async () => {
            await deleteChat(chatId);
            onChatDeleted(chatId, projectId);
          },
        },
      }),
    [deleteChat, onChatDeleted, openDialog],
  );

  const chatMenuItems = useCallback(
    (c: SidebarChat): MenuItem[] => [
      { id: "open", label: "Open", onSelect: () => openChat(c.id) },
      { id: "rename", label: "Rename…", onSelect: () => renameChatDialog(c.id, c.title) },
      {
        id: "delete",
        label: "Delete…",
        danger: true,
        onSelect: () => deleteChatDialog(c.id, c.title, c.project_id),
      },
    ],
    [deleteChatDialog, openChat, renameChatDialog],
  );

  const projectMenuItems = useCallback(
    (p: Project): MenuItem[] => [
      { id: "new-chat", label: "New chat", onSelect: () => startDraft(p.id) },
      {
        id: "rename",
        label: "Rename project…",
        onSelect: () =>
          openDialog({
            kind: "prompt",
            request: {
              title: "Rename project",
              initial: p.name,
              confirmLabel: "Rename",
              onSubmit: (value) => renameProject(p.id, value),
            },
          }),
      },
      {
        id: "delete",
        label: "Remove project…",
        danger: true,
        onSelect: () =>
          openDialog({
            kind: "confirm",
            request: {
              title: "Remove project?",
              message: (
                <>
                  <strong>{p.name}</strong> is removed from the sidebar. Its chats are kept under
                  “Other chats”; files in <code>{p.root}</code> are not touched.
                </>
              ),
              confirmLabel: "Remove",
              danger: true,
              onConfirm: async () => {
                await deleteProject(p.id);
                onProjectDeleted(p.id);
              },
            },
          }),
      },
    ],
    [deleteProject, onProjectDeleted, openDialog, renameProject, startDraft],
  );

  return { renameChatDialog, deleteChatDialog, chatMenuItems, projectMenuItems };
}
