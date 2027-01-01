import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router";

import { type Project, api, unwrap } from "../api/client";
import { PROJECTS, useProjects } from "../api/projects";
import { ConfirmDelete } from "../components/ConfirmDelete";
import { NewProject } from "../components/NewProject";
import { Alert, Button, Icon, IconButton } from "../components/ui";

const DATE = new Intl.DateTimeFormat("en-GB", { day: "numeric", month: "short", year: "numeric" });

export function Projects() {
  const [creating, setCreating] = useState(false);
  const [deleting, setDeleting] = useState<Project | null>(null);
  const queryClient = useQueryClient();
  const projects = useProjects();

  return (
    <main className="lg:overflow-y-auto">
      <title>Projects - Mini-RAG</title>
      <div className="flex items-center justify-between gap-4 border-b border-line px-4 py-5 sm:px-8 sm:py-6">
        <h1 className="text-2xl font-bold tracking-tight">Projects</h1>
        <Button onClick={() => setCreating(true)}>
          <Icon name="plus" />
          New project
        </Button>
      </div>
      {projects.isPending && <p className="px-4 py-6 text-muted sm:px-8">Loading projects</p>}
      {projects.isError && (
        <div className="flex flex-wrap items-center justify-between gap-4 px-4 py-6 sm:px-8">
          <Alert>{projects.error.message}</Alert>
          <Button variant="quiet" onClick={() => projects.refetch()}>
            Try again
          </Button>
        </div>
      )}
      {projects.isSuccess && projects.items.length === 0 && (
        <p className="px-4 py-6 sm:px-8">
          You have no projects yet. Create one to group the files you want to ask about.
        </p>
      )}
      <ul>
        {projects.items.map((project) => (
          <li
            key={project.id}
            // The link covers the row, so the whole row opens the project.
            className="relative flex min-h-20 items-center gap-4 border-b border-line px-4 py-4 hover:bg-pale sm:px-8"
          >
            <div className="min-w-0 flex-1">
              <h2 className="text-lg font-semibold wrap-anywhere">
                <Link to={`/projects/${project.id}`} className="after:absolute after:inset-0">
                  {project.name}
                </Link>
              </h2>
              {project.description && (
                <p className="text-muted wrap-anywhere">{project.description}</p>
              )}
            </div>
            <span className="text-sm text-muted max-sm:hidden">
              Created {DATE.format(new Date(project.created_at))}
            </span>
            <IconButton
              icon="trash"
              label={`Delete ${project.name}`}
              className="relative -mr-2 text-muted hover:bg-desk hover:text-danger"
              onClick={() => setDeleting(project)}
            />
          </li>
        ))}
      </ul>
      {projects.hasNextPage && (
        <Button
          variant="quiet"
          className="m-4"
          disabled={projects.isFetchingNextPage}
          onClick={() => projects.fetchNextPage()}
        >
          Show more projects
        </Button>
      )}
      {creating && <NewProject onClose={() => setCreating(false)} />}
      {deleting && (
        <ConfirmDelete
          name={deleting.name}
          kind="project"
          warning="This permanently deletes the project with all its files and conversations."
          onDelete={async () => {
            await unwrap(
              api.DELETE("/api/v1/projects/{project_id}", {
                params: { path: { project_id: deleting.id } },
              }),
            );
            await queryClient.invalidateQueries({ queryKey: PROJECTS });
          }}
          onClose={() => setDeleting(null)}
        />
      )}
    </main>
  );
}
