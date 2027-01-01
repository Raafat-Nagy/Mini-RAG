import { useQueryClient } from "@tanstack/react-query";
import {
  type FormEvent,
  type KeyboardEvent,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
} from "react";
import { Link, useLocation, useNavigate, useParams } from "react-router";

import { type Exchange, type LastChat, lastChatKey, useChat } from "../api/chat";
import { ApiError, type Source } from "../api/client";
import { useDocuments } from "../api/processing";
import { ProjectHeader } from "../components/ProjectHeader";
import { Alert, Button, Icon, IconButton } from "../components/ui";
import { useProject } from "./Project";

/** The centred column that the conversation and the question box share. */
const COLUMN = "mx-auto w-full max-w-190";
/** Room for a scrollbar on both sides, so it never pushes the column off centre. */
const GUTTER = "lg:[scrollbar-gutter:stable_both-edges]";

/** The source panel takes the room the column leaves free, so opening it does not narrow the chat. */
const PANEL_WIDTH = "lg:w-[clamp(21.25rem,100cqw-52rem,35rem)]";

/** Every visit to "New chat" is a new thread, and keeps its name when it gets a conversation. */
export function Chat() {
  const { conversationId } = useParams();
  const { key, state } = useLocation();
  const thread = (state as { thread?: string } | null)?.thread ?? conversationId ?? key;
  return <Thread key={thread} thread={thread} openId={conversationId} />;
}

function Thread({ thread, openId }: { thread: string; openId: string | undefined }) {
  const project = useProject();
  const queryClient = useQueryClient();
  const navigate = useNavigate();
  const { conversationId, exchanges, saved, waiting, ask } = useChat(project.id, openId, thread);
  const documents = useDocuments(project.id);
  // The source stays while its panel closes, so the text does not vanish first.
  const [source, setSource] = useState<Source | null>(null);
  const [reading, setReading] = useState(false);
  const opener = useRef<HTMLElement>(null);
  const end = useRef<HTMLDivElement>(null);
  const last = exchanges.at(-1);
  const answered = Boolean(last?.reply ?? last?.error);
  const started = conversationId !== undefined || exchanges.length > 0;

  const missing = saved.isError && isMissing(saved.error);

  // The first answer created the conversation: give the page its address.
  useEffect(() => {
    if (openId || !conversationId) return;
    void navigate(`/projects/${project.id}/chat/${conversationId}`, {
      replace: true,
      state: { thread },
    });
  }, [navigate, project.id, openId, conversationId, thread]);

  useEffect(() => {
    queryClient.setQueryData<LastChat>(lastChatKey(project.id), { conversationId, thread });
  }, [queryClient, project.id, conversationId, thread]);

  // Show the new question, then follow its answer until the reader scrolls up.
  const following = useRef(true);
  useEffect(() => {
    following.current = true;
  }, [last?.id]);
  useEffect(() => {
    // Braces on purpose: newer browsers return a promise, which is not a cleanup function.
    if (following.current) end.current?.scrollIntoView({ block: "end" });
  }, [last?.id, last?.text, answered]);
  useEffect(() => {
    let top = 0;
    function onScroll({ target }: Event) {
      const page = document.documentElement;
      // The chat scrolls on wide screens, and the whole page on narrow ones.
      const box = target === document ? page : list.current?.parentElement;
      if (!box || (box !== page && box !== target)) return;
      const left = box.scrollHeight - box.scrollTop - box.clientHeight;
      // At the very end the browser itself moves up when the text gets shorter. On the
      // way down, near is enough: the end moves away while the answer grows.
      following.current = left < 2 || (box.scrollTop >= top && (following.current || left < 150));
      top = box.scrollTop;
    }
    document.addEventListener("scroll", onScroll, { capture: true, passive: true });
    return () => document.removeEventListener("scroll", onScroll, { capture: true });
  }, []);

  const list = useRef<HTMLOListElement>(null);
  // Opening a source narrows the chat, and the longer text would hide the end again.
  useEffect(() => {
    if (!list.current) return;
    const observer = new ResizeObserver(() => {
      if (following.current) end.current?.scrollIntoView({ block: "end" });
    });
    observer.observe(list.current);
    return () => observer.disconnect();
  }, []);

  // Earlier exchanges are added above; keep the one being read where it was.
  const reader = useRef<{ item: Element; top: number }>(null);
  const firstId = exchanges[0]?.id;
  useLayoutEffect(() => {
    if (!reader.current) return;
    const { item, top } = reader.current;
    reader.current = null;
    const moved = item.getBoundingClientRect().top - top;
    // The chat scrolls on wide screens, and the whole page on narrow ones.
    list.current?.parentElement?.scrollBy(0, moved);
    window.scrollBy(0, item.getBoundingClientRect().top - top);
  }, [firstId]);

  function showEarlier() {
    const item = list.current?.firstElementChild;
    if (item) reader.current = { item, top: item.getBoundingClientRect().top };
    void saved.fetchNextPage();
  }

  function send(question: string) {
    setReading(false);
    void ask(question);
  }

  /** Open a source, or close it when it is the open one. */
  function choose(item: Source, button: HTMLElement) {
    opener.current = button;
    setReading(!(reading && item === source));
    setSource(item);
  }

  return (
    <>
      <ProjectHeader project={project} />
      <div className="@container flex min-h-0 flex-1">
        <main className="flex min-w-0 flex-1 flex-col">
          <div
            className={`relative flex min-h-0 flex-1 flex-col px-4 py-7 [overflow-anchor:none] sm:px-8 lg:overflow-y-auto lg:px-5 ${GUTTER}`}
          >
            {!started && documents.isSuccess && (
              <Start
                projectId={project.id}
                ready={documents.items.some((document) => document.processing_run)}
              />
            )}
            {conversationId && saved.isPending && exchanges.length === 0 && (
              <p className={`${COLUMN} text-muted`}>Loading the conversation</p>
            )}
            {missing && (
              <div className={COLUMN}>
                <Alert>This conversation does not exist, or it was deleted.</Alert>
              </div>
            )}
            {saved.isError && !missing && (
              <div className={`${COLUMN} mb-6 flex flex-wrap items-center gap-3`}>
                <Alert>{saved.error.message}</Alert>
                <Button variant="quiet" onClick={() => saved.refetch()}>
                  Try again
                </Button>
              </div>
            )}
            {saved.hasNextPage && (
              <Button
                variant="quiet"
                className="mx-auto mb-6"
                disabled={saved.isFetchingNextPage}
                onClick={showEarlier}
              >
                Show earlier questions
              </Button>
            )}
            <ol ref={list} className={`${COLUMN} space-y-10`}>
              {exchanges.map((exchange) => (
                <li key={exchange.id}>
                  <Answer
                    exchange={exchange}
                    source={reading ? source : null}
                    onChoose={choose}
                    onRetry={waiting ? undefined : () => send(exchange.question)}
                  />
                </li>
              ))}
            </ol>
            {/* The margin keeps the end clear of the question box. */}
            <div ref={end} className="scroll-mb-28 lg:scroll-mb-7" />
          </div>
          {!missing && <Composer waiting={waiting} onSend={send} />}
          {/* Holds the question box mid-page until the first question, then lets it glide down. */}
          <div
            className={`transition-[flex-grow] duration-350 ease-glide motion-reduce:transition-none max-lg:hidden ${started ? "grow-0" : "grow-[1.3]"}`}
          />
        </main>
        <SourcePanel
          source={source}
          open={reading}
          onClose={() => {
            setReading(false);
            opener.current?.focus();
          }}
        />
      </div>
    </>
  );
}

function isMissing(error: Error) {
  const code = error instanceof ApiError ? error.code : undefined;
  // An address that is not an id fails validation.
  return code === "not_found" || code === "validation_error";
}

type SourcePanelProps = { source: Source | null; open: boolean; onClose: () => void };

/** The text of one source: beside the chat, or over its lower part on narrow screens. */
function SourcePanel({ source, open, onClose }: SourcePanelProps) {
  return (
    <aside
      aria-label="Source"
      inert={!open}
      className={`overflow-x-hidden overflow-y-auto border-line bg-pale duration-350 ease-glide motion-reduce:transition-none max-lg:fixed max-lg:inset-x-0 max-lg:bottom-0 max-lg:z-10 max-lg:max-h-[65dvh] max-lg:border-t max-lg:transition-transform lg:shrink-0 lg:transition-[width] ${open ? `${PANEL_WIDTH} lg:border-l` : "max-lg:translate-y-full lg:w-0"}`}
    >
      {source && (
        // The final width from the start, so the text does not wrap again while the panel moves.
        <div className={`px-6 py-6 ${PANEL_WIDTH}`}>
          <div className="flex items-start justify-between gap-3">
            <h2 className="text-lg font-semibold wrap-anywhere">{source.filename}</h2>
            <IconButton
              icon="close"
              label="Close the source"
              className="-mt-1 -mr-2 hover:bg-desk"
              onClick={onClose}
            />
          </div>
          {source.page && <p className="text-muted">Page {source.page}</p>}
          <p
            dir="auto"
            className="mt-4 rounded-lg border border-line bg-white p-4 whitespace-pre-wrap wrap-anywhere"
          >
            {source.content}
          </p>
        </div>
      )}
    </aside>
  );
}

function Start({ projectId, ready }: { projectId: string; ready: boolean }) {
  return (
    <div className={`${COLUMN} lg:mt-auto lg:text-center`}>
      <h2 className="text-xl font-bold tracking-tight lg:text-[1.75rem]">
        {ready ? "Ask about the files in this project" : "No files are ready yet"}
      </h2>
      {ready ? (
        <p className="mt-2 text-muted">
          Answers come only from your files, with the text they are based on.
        </p>
      ) : (
        <p className="mt-2">
          <Link to={`/projects/${projectId}`} className="font-semibold text-action underline">
            Upload and process files
          </Link>{" "}
          first, then ask about them here.
        </p>
      )}
    </div>
  );
}

/** Name each source by its file and page; parts of the same place are numbered. */
function sourceLabels(sources: Source[]) {
  const places = sources.map(({ filename, page }) => (page ? `${filename}, page ${page}` : filename));
  return places.map((place, index) => {
    const same = places.filter((other) => other === place).length;
    const number = places.slice(0, index + 1).filter((other) => other === place).length;
    return same > 1 ? `${place}, part ${number}` : place;
  });
}

type AnswerProps = {
  exchange: Exchange;
  /** The source that is open beside the chat. */
  source: Source | null;
  onChoose: (source: Source, button: HTMLElement) => void;
  onRetry: (() => void) | undefined;
};

function Answer({ exchange, source, onChoose, onRetry }: AnswerProps) {
  const { question, reply, error } = exchange;
  const text = reply?.answer ?? exchange.text;
  const labels = sourceLabels(reply?.sources ?? []);
  return (
    <>
      <div className="group flex items-center justify-end gap-1">
        <CopyButton
          text={question}
          label="Copy the question"
          className="opacity-0 group-hover:opacity-100 focus-visible:opacity-100 [@media(hover:none)]:opacity-100"
        />
        <p
          dir="auto"
          className="max-w-[85%] rounded-xl rounded-br-sm bg-desk px-4.5 py-3 whitespace-pre-wrap wrap-anywhere"
        >
          {question}
        </p>
      </div>
      {/* Busy until the end, so a screen reader reads the answer once and not in pieces. */}
      <div aria-live="polite" aria-busy={Boolean(text) && !reply && !error} className="mt-6">
        {!text && !error && <p className="text-muted">Searching your files</p>}
        {text && (
          <p
            dir="auto"
            className="text-[1.0625rem] leading-relaxed whitespace-pre-wrap wrap-anywhere"
          >
            {text}
          </p>
        )}
        {error && (
          <div className={`flex flex-wrap items-center gap-3 ${text ? "mt-4" : ""}`}>
            <Alert>{error}</Alert>
            <Button variant="quiet" disabled={!onRetry} onClick={onRetry}>
              Ask again
            </Button>
          </div>
        )}
      </div>
      {reply && (
        <CopyButton text={reply.answer} label="Copy the answer" className="mt-2 -ml-2" />
      )}
      {reply?.sources && reply.sources.length > 0 && (
        <section aria-label="Sources" className="mt-3">
          <h3 className="inline font-semibold">Sources</h3>
          <p className="ml-3 inline text-sm text-muted">
            Select one to read the text behind this answer
          </p>
          <ul className="mt-2 flex flex-wrap gap-2">
            {reply.sources.map((item, index) => (
              <li key={item.chunk_id}>
                <button
                  type="button"
                  aria-pressed={item === source}
                  onClick={(event) => onChoose(item, event.currentTarget)}
                  className={`flex items-center gap-2 rounded-md border px-3 py-1.5 text-left text-sm wrap-anywhere ${item === source ? "border-action bg-mint" : "border-edge hover:bg-pale"}`}
                >
                  <Icon name="file" />
                  {labels[index]}
                </button>
              </li>
            ))}
          </ul>
        </section>
      )}
    </>
  );
}

type CopyButtonProps = { text: string; label: string; className: string };

function CopyButton({ text, label, className }: CopyButtonProps) {
  const [result, setResult] = useState<"copied" | "failed" | null>(null);

  useEffect(() => {
    if (!result) return;
    const timer = setTimeout(() => setResult(null), 2500);
    return () => clearTimeout(timer);
  }, [result]);

  async function copy() {
    try {
      // Missing when the page is opened over plain HTTP from another machine.
      await navigator.clipboard.writeText(text);
      setResult("copied");
    } catch {
      setResult("failed");
    }
  }

  return (
    <>
      <IconButton
        icon={result === "copied" ? "check" : "copy"}
        label={label}
        onClick={copy}
        className={`text-muted hover:bg-desk ${className}`}
      />
      <span role="status" className="text-sm text-muted not-data-failed:sr-only" data-failed={result === "failed" || undefined}>
        {result === "copied" && "Copied"}
        {result === "failed" && "Could not copy. Select the text instead."}
      </span>
    </>
  );
}

function Composer({ waiting, onSend }: { waiting: boolean; onSend: (question: string) => void }) {
  const [text, setText] = useState("");
  const question = text.trim();

  function submit(event: FormEvent | KeyboardEvent) {
    event.preventDefault();
    if (!question || waiting) return;
    onSend(question);
    setText("");
  }

  return (
    <form
      onSubmit={submit}
      className={`sticky bottom-0 bg-white px-4 pt-2 pb-4 sm:px-8 lg:static lg:px-5 lg:shrink-0 lg:overflow-hidden lg:pb-6 ${GUTTER}`}
    >
      <div
        className={`${COLUMN} flex items-end gap-2 rounded-xl border-[1.5px] border-edge p-2 pl-4 has-[textarea:focus-visible]:outline-3 has-[textarea:focus-visible]:outline-offset-2 has-[textarea:focus-visible]:outline-action`}
      >
        <textarea
          aria-label="Your question"
          dir="auto"
          rows={1}
          maxLength={2000}
          placeholder="Ask about these files"
          value={text}
          onChange={(event) => setText(event.target.value)}
          onKeyDown={(event) => {
            // Enter also ends a word in some input methods.
            const enter = event.key === "Enter" && !event.nativeEvent.isComposing;
            if (enter && !event.shiftKey) submit(event);
          }}
          className="field-sizing-content max-h-40 min-w-0 flex-1 resize-none py-1.75 outline-none"
        />
        <IconButton
          type="submit"
          icon="send"
          label="Send"
          disabled={!question || waiting}
          className="bg-action text-white hover:bg-action-dark"
        />
      </div>
    </form>
  );
}
