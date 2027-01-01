import createClient from "openapi-fetch";

import { session } from "../session";
import type { components, paths } from "./schema";

export type Project = components["schemas"]["ProjectData"];
export type Document = components["schemas"]["DocumentData"];
export type Job = components["schemas"]["JobData"];
export type Reply = components["schemas"]["ExchangeData"];
export type Conversation = components["schemas"]["ConversationData"];
export type Source = components["schemas"]["SearchHitData"];

type ChatEvent =
  | components["schemas"]["TextEvent"]
  | components["schemas"]["DoneEvent"]
  | components["schemas"]["ErrorEvent"];

export const api = createClient<paths>({ baseUrl: window.location.origin });

api.use({
  onRequest({ request }) {
    if (session.token) request.headers.set("Authorization", `Bearer ${session.token}`);
    return request;
  },
  onResponse({ request, response }) {
    // Ignore a late reply to a token that was already replaced.
    const current = `Bearer ${session.token}`;
    if (response.status === 401 && request.headers.get("Authorization") === current) {
      session.expire();
    }
  },
});

export class ApiError extends Error {
  constructor(
    message: string,
    readonly code?: string,
  ) {
    super(message);
  }
}

const UNREACHABLE = "The server did not respond. Check that it is running, then try again.";
const STOPPED = "The connection was lost before the answer ended. Ask again.";

type Result<T> = { data?: T; error?: unknown };

/** Return the body of a successful reply, or throw the API's error message. */
async function bodyOf<T>(request: Promise<Result<T>>): Promise<T> {
  let reply: Result<T>;
  try {
    reply = await request;
  } catch {
    throw new ApiError(UNREACHABLE);
  }
  if (reply.data) return reply.data;
  const body = reply.error as { message?: string; error?: { code?: string } } | undefined;
  throw new ApiError(body?.message ?? UNREACHABLE, body?.error?.code);
}

/** Return the payload inside the API's envelope. */
export async function unwrap<T>(
  request: Promise<Result<{ success: boolean; data?: T | null }>>,
): Promise<T> {
  return (await bodyOf(request)).data as T;
}

/** Read an answer while it is written. Leaving the loop early closes the connection. */
export async function* readAnswer(request: Promise<Result<ReadableStream | null>>) {
  const body = await bodyOf(request);
  if (!body) throw new ApiError(UNREACHABLE);
  const reader = body.pipeThrough(new TextDecoderStream()).getReader();
  let rest = "";
  try {
    while (true) {
      const { value, done } = await reader.read().catch(() => {
        throw new ApiError(STOPPED);
      });
      if (done) throw new ApiError(STOPPED);
      const events = (rest + value).split("\n\n");
      rest = events.pop() ?? "";
      for (const line of events) {
        const event = JSON.parse(line.slice("data: ".length)) as ChatEvent;
        if (event.type === "error") throw new ApiError(event.message, event.code);
        yield event;
        if (event.type === "done") return;
      }
    }
  } finally {
    void reader.cancel().catch(() => {});
  }
}
