import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Link, Navigate, Outlet, useMatch } from "react-router";

import { api, unwrap } from "../api/client";
import { useProjects } from "../api/projects";
import { session, useToken } from "../session";
import { ConversationList } from "./Conversations";
import { NewProject } from "./NewProject";
import { IconButton, Logo } from "./ui";

const SIDEBAR_KEY = "mini-rag-sidebar";

/** What the closed sidebar hides: it leaves first, and comes back once there is room for it. */
function fade(open: boolean) {
  const motion = "transition-opacity ease-glide motion-reduce:transition-none";
  return `${motion} ${open ? "duration-300 delay-100" : "duration-150 lg:opacity-0"}`;
}

/** Every signed-in page: the projects beside it, then the page. */
export function Layout() {
  const token = useToken();
  const user = useQuery({
    queryKey: ["me"],
    queryFn: () => unwrap(api.GET("/api/v1/auth/me")),
    enabled: token !== null,
  });

  const [creating, setCreating] = useState(false);
  const [open, setOpen] = useState(() => localStorage.getItem(SIDEBAR_KEY) !== "closed");

  function toggle() {
    localStorage.setItem(SIDEBAR_KEY, open ? "closed" : "open");
    setOpen(!open);
  }

  if (!token) return <Navigate to="/sign-in" replace />;

  return (
    <div className="flex min-h-dvh flex-col lg:h-dvh lg:flex-row">
      <header
        className={`flex items-center gap-x-4 bg-forest px-4 py-3 text-white [&_:focus-visible]:outline-white lg:shrink-0 lg:flex-col lg:items-stretch lg:overflow-hidden lg:px-3.5 lg:pt-5 lg:pb-4 lg:transition-[width] lg:duration-350 lg:ease-glide motion-reduce:transition-none ${open ? "lg:w-64" : "lg:w-16"}`}
      >
        <Link to="/" className="rounded-md lg:hidden">
          <Logo />
        </Link>
        <div className="mb-4 flex items-center gap-2.5 max-lg:hidden">
          <SidebarToggle open={open} onClick={toggle} />
          {/* Out of reach while the closed sidebar hides it. */}
          <Link
            to="/"
            inert={!open}
            className={`rounded-md text-xl font-bold tracking-tight whitespace-nowrap ${fade(open)}`}
          >
            Mini-RAG
          </Link>
        </div>
        <ProjectNav open={open} onCreate={() => setCreating(true)} />
        <div className="ml-auto flex min-w-0 items-center gap-1 text-sm text-soft max-lg:flex-row-reverse lg:mt-auto lg:ml-0 lg:border-t lg:border-white/20 lg:pt-3">
          <IconButton
            icon="signOut"
            label="Sign out"
            className="hover:bg-white/10"
            onClick={session.end}
          />
          <span className={`truncate ${fade(open)}`}>{user.data?.email}</span>
        </div>
      </header>
      <div className="flex min-h-0 min-w-0 flex-1 flex-col">
        <Outlet />
      </div>
      {creating && <NewProject onClose={() => setCreating(false)} />}
    </div>
  );
}

function SidebarToggle({ open, onClick }: { open: boolean; onClick: () => void }) {
  const label = open ? "Close the sidebar" : "Open the sidebar";
  return (
    <button
      type="button"
      aria-label={label}
      aria-expanded={open}
      title={label}
      onClick={onClick}
      className="sidebar-mark size-9 shrink-0 rounded-[10px] border-2 border-white bg-action hover:bg-action-dark"
    >
      <svg viewBox="0 0 30 30" aria-hidden className="stroke-white stroke-[2.6] [stroke-linecap:round]">
        <path d="M8 9.5h14" />
        <path d="M8 15h14" />
        <path d="M8 20.5h8" />
      </svg>
    </button>
  );
}

function ProjectNav({ open, onCreate }: { open: boolean; onCreate: () => void }) {
  const projects = useProjects();
  const openId = useMatch("/projects/:projectId/*")?.params.projectId;
  const inChat = useMatch("/projects/:projectId/chat/:conversationId?") !== null;

  function look(id: string) {
    if (id !== openId) return "text-soft hover:bg-white/10";
    // In a chat, the white box marks the conversation below instead.
    return inChat ? "font-semibold hover:bg-white/10" : "bg-white font-semibold text-ink";
  }

  return (
    <nav
      aria-label="Projects"
      inert={!open}
      // A fixed width, so the names do not wrap while the sidebar moves.
      className={`hidden min-h-0 w-57 flex-1 flex-col lg:flex ${fade(open)}`}
    >
      <div className="mb-1.5 flex items-center justify-between pl-3 text-soft">
        <Link to="/" className="rounded-sm hover:underline">
          Projects
        </Link>
        <IconButton
          icon="plus"
          label="New project"
          className="hover:bg-white/10"
          onClick={onCreate}
        />
      </div>
      <ul className="-mx-1 min-h-0 space-y-0.5 overflow-y-auto p-1 [scrollbar-color:rgb(255_255_255/0.35)_transparent] [scrollbar-width:thin]">
        {projects.items.map(({ id, name }) => (
          <li key={id}>
            <Link
              to={`/projects/${id}`}
              aria-current={id === openId ? (inChat ? "true" : "page") : undefined}
              className={`block truncate rounded-md px-3 py-2 ${look(id)}`}
            >
              {name}
            </Link>
            {id === openId && (
              <div className="mt-1 mb-2 ml-3.5 border-l border-white/25 pl-2">
                <ConversationList projectId={id} tone="dark" />
              </div>
            )}
          </li>
        ))}
        {projects.hasNextPage && (
          <li>
            <button
              type="button"
              className="px-3 py-2 text-soft underline"
              onClick={() => projects.fetchNextPage()}
            >
              Show more
            </button>
          </li>
        )}
      </ul>
    </nav>
  );
}
