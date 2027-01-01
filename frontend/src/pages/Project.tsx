import { useQuery } from "@tanstack/react-query";
import { Outlet, useOutletContext, useParams } from "react-router";

import { ApiError, type Project as ProjectData, api, unwrap } from "../api/client";
import { Alert } from "../components/ui";

/** Loads the project of the address for the page inside it. */
export function Project() {
  const { projectId = "" } = useParams();
  const project = useQuery({
    queryKey: ["project", projectId],
    queryFn: () =>
      unwrap(
        api.GET("/api/v1/projects/{project_id}", { params: { path: { project_id: projectId } } }),
      ),
  });

  if (project.isPending) return <p className="p-8 text-muted">Loading the project</p>;
  if (project.isError) {
    return (
      <main className="p-8">
        <Alert>{describe(project.error)}</Alert>
      </main>
    );
  }
  // The key drops what was typed or ticked in another project.
  return <Outlet key={projectId} context={project.data} />;
}

export const useProject = () => useOutletContext<ProjectData>();

function describe(error: Error) {
  const code = error instanceof ApiError ? error.code : undefined;
  // An address that is not a project id fails validation.
  const missing = code === "not_found" || code === "validation_error";
  return missing ? "This project does not exist, or it was deleted." : error.message;
}
