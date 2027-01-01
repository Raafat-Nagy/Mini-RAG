import { useMutation, useQueryClient } from "@tanstack/react-query";

import { type Conversation, api, unwrap } from "./client";
import { usePages } from "./pages";

export const conversationsKey = (projectId: string) => ["project", projectId, "conversations"];

/** The conversations of a project, the one with the latest answer first. */
export function useConversations(projectId: string) {
  return usePages(conversationsKey(projectId), (offset) =>
    unwrap(
      api.GET("/api/v1/projects/{project_id}/conversations", {
        params: { path: { project_id: projectId }, query: { offset } },
      }),
    ),
  );
}

export function useRenameConversation({ id, project_id }: Conversation) {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (title: string) =>
      unwrap(
        api.PATCH("/api/v1/conversations/{conversation_id}", {
          params: { path: { conversation_id: id } },
          body: { title },
        }),
      ),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: conversationsKey(project_id) }),
  });
}

export function deleteConversation(id: string) {
  return unwrap(
    api.DELETE("/api/v1/conversations/{conversation_id}", {
      params: { path: { conversation_id: id } },
    }),
  );
}
