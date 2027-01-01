/** Processing files: split them into chunks, then make the chunks searchable. */
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect } from "react";

import { type Document, type Job, api, unwrap } from "./client";
import { usePages } from "./pages";
import type { components } from "./schema";

const POLL_MS = 1500;
export const SPLIT = "documents.process";
export const EMBED = "rag.embed";

export type ProcessRequest = components["schemas"]["ProjectProcessingRequest"];

export const documentsKey = (projectId: string) => ["project", projectId, "documents"];
const jobKey = (projectId: string) => ["project", projectId, "job"];

export function useDocuments(projectId: string) {
  return usePages(documentsKey(projectId), (offset) =>
    unwrap(
      api.GET("/api/v1/projects/{project_id}/documents", {
        params: { path: { project_id: projectId }, query: { offset, limit: 100 } },
      }),
    ),
  );
}

export function useProcessingDefaults() {
  return useQuery({
    queryKey: ["processing-defaults"],
    queryFn: () => unwrap(api.GET("/api/v1/processing/defaults")),
    staleTime: Infinity,
  });
}

export function isActive(job: Job | null | undefined) {
  return job?.status === "queued" || job?.status === "running";
}

/** The project's latest job, followed until it ends. */
export function useJob(projectId: string) {
  const queryClient = useQueryClient();
  const query = useQuery({
    queryKey: jobKey(projectId),
    queryFn: () =>
      unwrap<Job | null>(
        api.GET("/api/v1/projects/{project_id}/jobs/latest", {
          params: { path: { project_id: projectId } },
        }),
      ),
    refetchInterval: ({ state }) => (isActive(state.data) ? POLL_MS : false),
  });
  const { status, step } = query.data ?? {};
  // Each step changes the state of the files.
  useEffect(() => {
    void queryClient.invalidateQueries({ queryKey: documentsKey(projectId) });
  }, [queryClient, projectId, status, step]);
  return query;
}

function useStartJob<T>(projectId: string, start: (input: T) => Promise<Job>) {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: start,
    // Also after an error: a refused request can mean that another job is running.
    onSettled: () => queryClient.invalidateQueries({ queryKey: jobKey(projectId) }),
  });
}

function startProcessing(projectId: string, body: ProcessRequest) {
  return unwrap(
    api.POST("/api/v1/projects/{project_id}/index", {
      params: { path: { project_id: projectId } },
      body,
    }),
  );
}

export function useProcess(projectId: string) {
  return useStartJob(projectId, (body: ProcessRequest) => startProcessing(projectId, body));
}

/** Continue a failed job from the step that failed, with the same settings. */
export function useRetry(projectId: string) {
  return useStartJob(projectId, (job: Job) =>
    job.step === EMBED
      ? unwrap(
          api.POST("/api/v1/projects/{project_id}/embeddings", {
            params: { path: { project_id: projectId } },
          }),
        )
      : startProcessing(projectId, job.params[SPLIT] as ProcessRequest),
  );
}

export type FileState = "new" | "processing" | "ready" | "unsearchable" | "unreadable";

export function fileState(document: Document, job: Job | null | undefined): FileState {
  if (document.status === "failed") return "unreadable";
  const chosen = job?.params[SPLIT]?.document_ids as string[] | null | undefined;
  const inJob = !chosen || chosen.includes(document.id);
  if (isActive(job) && inJob) return "processing";
  if (document.status !== "processed") return "new";
  // Old jobs are deleted, so a project without one is taken as finished.
  const embedded = !job || (job.status === "done" && job.steps.includes(EMBED));
  return embedded || !inJob ? "ready" : "unsearchable";
}
