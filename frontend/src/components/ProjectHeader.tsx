import type { ReactNode } from "react";
import { Link, useMatch } from "react-router";

import { useLastChat } from "../api/chat";
import type { Project } from "../api/client";
import { ConversationSheet } from "./Conversations";

type Props = { project: Project; children?: ReactNode };

/** The project's name and tabs, with the page's own actions beside the name. */
export function ProjectHeader({ project, children }: Props) {
  const inChat = useMatch("/projects/:projectId/chat/:conversationId?") !== null;
  const files = `/projects/${project.id}`;
  // Back to the chat that was open, even while it waits for its first answer.
  const chat = useLastChat(project.id);
  const tabs = [
    { label: "Files", to: files, state: null, open: !inChat },
    {
      label: "Chat",
      to: `${files}/chat${chat?.conversationId ? `/${chat.conversationId}` : ""}`,
      state: chat && { thread: chat.thread },
      open: inChat,
    },
  ];
  return (
    <header className="border-b border-line px-4 pt-5 sm:px-8 sm:pt-6">
      <title>{`${project.name} - Mini-RAG`}</title>
      <div className="flex min-h-11 flex-wrap items-center justify-between gap-x-6 gap-y-3">
        <div className="min-w-0">
          <h1 className="text-2xl font-bold tracking-tight wrap-anywhere">{project.name}</h1>
          {project.description && (
            <p className="text-muted wrap-anywhere">{project.description}</p>
          )}
        </div>
        {children}
      </div>
      <div className="mt-3 flex items-center justify-between">
        <nav aria-label="Project" className="flex gap-6">
          {tabs.map(({ label, to, state, open }) => (
            <Link
              key={label}
              to={to}
              state={state}
              aria-current={open ? "page" : undefined}
              className={`border-b-3 px-0.5 pt-1 pb-2.5 font-semibold ${open ? "border-action" : "border-transparent text-muted hover:text-ink"}`}
            >
              {label}
            </Link>
          ))}
        </nav>
        {inChat && <ConversationSheet projectId={project.id} />}
      </div>
    </header>
  );
}
