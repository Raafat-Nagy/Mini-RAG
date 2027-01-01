import { useMutation, useQueryClient } from "@tanstack/react-query";

import { api, unwrap } from "./client";
import { usePages } from "./pages";

export const PROJECTS = ["projects"];

export function useProjects() {
  return usePages(PROJECTS, (offset) =>
    unwrap(api.GET("/api/v1/projects", { params: { query: { offset } } })),
  );
}

export function useCreateProject() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (body: { name: string; description: string | null }) =>
      unwrap(api.POST("/api/v1/projects", { body })),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: PROJECTS }),
  });
}
