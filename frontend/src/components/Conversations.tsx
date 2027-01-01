import { useQueryClient } from "@tanstack/react-query";
import { type FormEvent, type MouseEvent, useEffect, useId, useRef, useState } from "react";
import { Link, useMatch, useNavigate } from "react-router";

import { exchangesKey, lastChatKey } from "../api/chat";
import type { Conversation } from "../api/client";
import {
  conversationsKey,
  deleteConversation,
  useConversations,
  useRenameConversation,
} from "../api/conversations";
import { ConfirmDelete } from "./ConfirmDelete";
import { Alert, Button, Dialog, Field, Icon, IconButton } from "./ui";

/** Colours of the list on the green sidebar, and in the white sheet of narrow screens. */
const TONES = {
  dark: {
    row: "text-soft hover:bg-white/10 has-[:popover-open]:bg-white/10",
    open: "bg-white font-semibold text-ink",
    more: "text-soft",
    // The button takes no room until it is needed, so names get the whole row. Touch screens show it always.
    menu: "w-0 overflow-hidden group-hover:w-9 group-focus-within:w-9 group-has-[:popover-open]:w-9 [@media(hover:none)]:w-9",
  },
  light: {
    row: "hover:bg-pale has-[:popover-open]:bg-pale",
    open: "bg-mint font-semibold",
    more: "text-action",
    menu: "text-muted",
  },
};

type ListProps = {
  projectId: string;
  tone: keyof typeof TONES;
  /** Called when a chat is chosen. */
  onChoose?: () => void;
};

export function ConversationList({ projectId, tone, onChoose }: ListProps) {
  const conversations = useConversations(projectId);
  const chat = useMatch("/projects/:projectId/chat/:conversationId?");
  const openId = chat?.params.conversationId;
  const { row, open, more } = TONES[tone];

  return (
    <ul aria-label="Conversations" className="space-y-0.5">
      <li>
        <Link
          to={`/projects/${projectId}/chat`}
          onClick={onChoose}
          aria-current={chat && !openId ? "page" : undefined}
          className={`flex items-center gap-2 rounded-md px-2.5 py-1.5 ${chat && !openId ? open : row}`}
        >
          <Icon name="plus" />
          New chat
        </Link>
      </li>
      {conversations.items.map((conversation) => (
        <Row
          key={conversation.id}
          conversation={conversation}
          open={conversation.id === openId}
          tone={tone}
          onChoose={onChoose}
        />
      ))}
      {conversations.isError && (
        <li className="px-2.5 py-1.5">
          The conversations could not be loaded.{" "}
          <button type="button" className="underline" onClick={() => conversations.refetch()}>
            Try again
          </button>
        </li>
      )}
      {conversations.hasNextPage && (
        <li>
          <button
            type="button"
            className={`px-2.5 py-1.5 underline ${more}`}
            disabled={conversations.isFetchingNextPage}
            onClick={() => conversations.fetchNextPage()}
          >
            Show more
          </button>
        </li>
      )}
    </ul>
  );
}

type RowProps = {
  conversation: Conversation;
  open: boolean;
  tone: keyof typeof TONES;
  onChoose?: () => void;
};

function Row({ conversation, open, tone, onChoose }: RowProps) {
  const { id, project_id: projectId, title } = conversation;
  const colours = TONES[tone];
  const queryClient = useQueryClient();
  const navigate = useNavigate();
  const menuId = useId();
  const menu = useRef<HTMLDivElement>(null);
  const [editing, setEditing] = useState<"rename" | "delete" | null>(null);

  /** The menu is above the whole page, so the scrolling list cannot cut it off. */
  function placeMenu(event: MouseEvent<HTMLButtonElement>) {
    const button = event.currentTarget.getBoundingClientRect();
    const { style } = menu.current!;
    // Keeps 9rem by 6rem inside the window.
    style.left = `min(${button.left}px, 100vw - 10rem)`;
    style.top = `min(${button.bottom + 4}px, 100dvh - 7rem)`;
  }

  function choose(action: "rename" | "delete") {
    menu.current?.hidePopover();
    setEditing(action);
  }

  async function remove() {
    await deleteConversation(id);
    if (open) void navigate(`/projects/${projectId}/chat`, { replace: true });
    queryClient.removeQueries({ queryKey: lastChatKey(projectId) });
    queryClient.removeQueries({ queryKey: exchangesKey(id), type: "inactive" });
    await queryClient.invalidateQueries({ queryKey: conversationsKey(projectId) });
  }

  return (
    <li
      className={`group relative flex items-center rounded-md ${open ? colours.open : colours.row}`}
    >
      <Link
        to={`/projects/${projectId}/chat/${id}`}
        onClick={onChoose}
        aria-current={open ? "page" : undefined}
        title={title}
        dir="auto"
        className={`min-w-0 flex-1 truncate rounded-md px-2.5 ${tone === "dark" ? "py-1.5" : "py-2.5"}`}
      >
        {title}
      </Link>
      <IconButton
        icon="more"
        label={`Options for ${title}`}
        popoverTarget={menuId}
        onClick={placeMenu}
        className={open && tone === "dark" ? "" : colours.menu}
      />
      <div
        ref={menu}
        id={menuId}
        popover="auto"
        className="fixed inset-auto w-36 rounded-lg border border-line bg-white p-1 font-normal text-ink shadow-lg shadow-ink/20"
      >
        <MenuItem icon="edit" label="Rename" onClick={() => choose("rename")} />
        <MenuItem
          icon="trash"
          label="Delete"
          className="text-danger"
          onClick={() => choose("delete")}
        />
      </div>
      {editing === "rename" && (
        <Rename conversation={conversation} onClose={() => setEditing(null)} />
      )}
      {editing === "delete" && (
        <ConfirmDelete
          name="this conversation"
          kind="conversation"
          warning={`“${title}” and its answers will be deleted. Your files stay.`}
          onDelete={remove}
          onClose={() => setEditing(null)}
        />
      )}
    </li>
  );
}

type MenuItemProps = {
  icon: "edit" | "trash";
  label: string;
  className?: string;
  onClick: () => void;
};

function MenuItem({ icon, label, className = "", onClick }: MenuItemProps) {
  return (
    <button
      type="button"
      onClick={onClick}
      className={`flex w-full items-center gap-2.5 rounded-md px-2.5 py-2 hover:bg-pale focus-visible:-outline-offset-2 focus-visible:outline-action! ${className}`}
    >
      <Icon name={icon} />
      {label}
    </button>
  );
}

function Rename({ conversation, onClose }: { conversation: Conversation; onClose: () => void }) {
  const rename = useRenameConversation(conversation);

  function onSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const title = String(new FormData(event.currentTarget).get("title"));
    rename.mutate(title, { onSuccess: onClose });
  }

  return (
    <Dialog title="Rename conversation" onClose={onClose}>
      {(close) => (
        <form onSubmit={onSubmit} className="mt-5 space-y-5">
          {/* The pattern rejects a name made of spaces only. */}
          <Field
            label="Name"
            name="title"
            defaultValue={conversation.title}
            maxLength={200}
            pattern=".*\S.*"
            dir="auto"
            autoFocus
            required
          />
          {rename.isError && <Alert>{rename.error.message}</Alert>}
          <div className="flex justify-end gap-2">
            <Button variant="quiet" onClick={close}>
              Cancel
            </Button>
            <Button type="submit" disabled={rename.isPending}>
              Rename
            </Button>
          </div>
        </form>
      )}
    </Dialog>
  );
}

/** Narrow screens have no sidebar, so a button opens the list from below. */
export function ConversationSheet({ projectId }: { projectId: string }) {
  const [open, setOpen] = useState(false);
  return (
    <>
      <button
        type="button"
        onClick={() => setOpen(true)}
        className="flex items-center gap-1.5 rounded-md px-1 pt-1 pb-3 font-semibold text-action lg:hidden"
      >
        <Icon name="list" />
        Conversations
      </button>
      {open && <Sheet projectId={projectId} onClose={() => setOpen(false)} />}
    </>
  );
}

function Sheet({ projectId, onClose }: { projectId: string; onClose: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const close = () => dialog.current?.close();

  useEffect(() => dialog.current?.showModal(), []);

  return (
    <dialog
      ref={dialog}
      aria-label="Conversations"
      onClose={onClose}
      // A press on the backdrop lands on the dialog itself.
      onClick={(event) => event.target === event.currentTarget && close()}
      className="mt-auto mb-0 max-h-[75dvh] w-full max-w-none rounded-t-2xl text-ink backdrop:bg-ink/50"
    >
      <div className="px-4 pt-4 pb-6">
        <div className="mb-2 flex items-center justify-between">
          <h2 className="px-2.5 text-lg font-semibold">Conversations</h2>
          <IconButton icon="close" label="Close the conversations" onClick={close} />
        </div>
        <ConversationList projectId={projectId} tone="light" onChoose={close} />
      </div>
    </dialog>
  );
}
