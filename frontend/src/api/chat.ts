/** Asking questions, and the exchanges of the open conversation. */
import { type InfiniteData, skipToken, useQuery, useQueryClient } from "@tanstack/react-query";

import { ApiError, type Reply, api, readAnswer, unwrap } from "./client";
import { conversationsKey } from "./conversations";
import { type Page, usePages } from "./pages";

/** A saved exchange, or the question that waits for its answer or failed. */
export type Exchange = {
  id: string;
  question: string;
  /** What has been written of an answer that is not complete. */
  text?: string;
  reply?: Reply;
  error?: string;
};

const MAX_SOURCES = 5;

/** What only this tab knows about its chats; `main.tsx` keeps it until sign-out. */
export const LOCAL_CHAT = ["local-chat"];

export const exchangesKey = (conversationId: string) => ["exchanges", conversationId];

function useLocal<T>(queryKey: string[]) {
  return useQuery<T | null>({ queryKey, queryFn: skipToken }).data;
}

/** The chat page that was open last, for the way back to it from the files. */
export type LastChat = { conversationId?: string; thread: string };
export const lastChatKey = (projectId: string) => [...LOCAL_CHAT, projectId, "last"];
export const useLastChat = (projectId: string) => useLocal<LastChat>(lastChatKey(projectId));

/**
 * One open chat. `thread` names it before it has a conversation: the server creates that with the
 * first answer, and `conversationId` in the result tells its id.
 */
export function useChat(projectId: string, openId: string | undefined, thread: string) {
  const queryClient = useQueryClient();
  const createdKey = [...LOCAL_CHAT, projectId, "created", thread];
  const created = useLocal<string>(createdKey);
  const conversationId = openId ?? created ?? undefined;
  const unsavedKey = [...LOCAL_CHAT, projectId, "unsaved", conversationId ?? thread];
  const unsaved = useLocal<Exchange>(unsavedKey);

  const saved = usePages(
    exchangesKey(conversationId ?? ""),
    (offset) =>
      unwrap(
        api.GET("/api/v1/conversations/{conversation_id}/exchanges", {
          params: { path: { conversation_id: conversationId ?? "" }, query: { offset } },
        }),
      ),
    { enabled: conversationId !== undefined },
  );

  async function ask(question: string) {
    // A failed question keeps its id: the server may have saved the answer.
    const id = unsaved?.question === question ? unsaved.id : crypto.randomUUID();
    queryClient.setQueryData<Exchange>(unsavedKey, { id, question });
    // False after a sign-out, which clears the cache.
    const current = () => queryClient.getQueryData<Exchange>(unsavedKey)?.id === id;
    let text: string | undefined;
    try {
      const events = readAnswer(
        api.POST("/api/v1/projects/{project_id}/chat/stream", {
          params: { path: { project_id: projectId } },
          body: { id, message: question, conversation_id: conversationId, limit: MAX_SOURCES },
          parseAs: "stream",
        }),
      );
      for await (const event of events) {
        if (!current()) return;
        if (event.type === "done") {
          finish(event.exchange);
        } else {
          text = (text ?? "") + event.text;
          queryClient.setQueryData<Exchange>(unsavedKey, { id, question, text });
        }
      }
    } catch (cause) {
      if (!current()) return;
      const { code, message } = cause as ApiError;
      const unknown = code === "internal_error";
      const error = unknown ? "The answer could not be written. Check the API's log." : message;
      queryClient.setQueryData<Exchange>(unsavedKey, { id, question, text, error });
    }

    function finish(reply: Reply) {
      const key = exchangesKey(reply.conversation_id);
      queryClient.setQueryData<InfiniteData<Page<Reply>, number>>(key, (data) =>
        conversationId ? data && withReply(data, reply) : firstPage(reply),
      );
      queryClient.setQueryData(createdKey, reply.conversation_id);
      queryClient.setQueryData(unsavedKey, null);
      void queryClient.invalidateQueries({ queryKey: key });
      void queryClient.invalidateQueries({ queryKey: conversationsKey(projectId) });
    }
  }

  // The server sends the newest first.
  const exchanges: Exchange[] = saved.items
    .map((reply) => ({ id: reply.id, question: reply.question, reply }))
    .reverse();
  if (unsaved && !exchanges.some(({ id }) => id === unsaved.id)) exchanges.push(unsaved);

  const waiting = unsaved != null && !unsaved.error;
  return { conversationId, exchanges, saved, waiting, ask };
}

const firstPage = (reply: Reply) => ({
  pages: [{ items: [reply], total: 1, offset: 0 }],
  pageParams: [0],
});

function withReply({ pages, pageParams }: InfiniteData<Page<Reply>, number>, reply: Reply) {
  return {
    pageParams,
    pages: pages.map((page, index) => ({
      items: index === 0 ? [reply, ...page.items] : page.items,
      total: page.total + 1,
      offset: index === 0 ? 0 : page.offset + 1,
    })),
  };
}
