import { useQueryClient } from "@tanstack/react-query";
import { useRef, useState } from "react";

import { type Document, type Job, api, unwrap } from "../api/client";
import {
  type FileState,
  documentsKey,
  fileState,
  isActive,
  useDocuments,
  useJob,
} from "../api/processing";
import { ConfirmDelete } from "../components/ConfirmDelete";
import { ProcessPanel } from "../components/ProcessPanel";
import { ProjectHeader } from "../components/ProjectHeader";
import { Alert, Button, Icon, IconButton } from "../components/ui";
import { useUpload } from "../components/useUpload";
import { useProject } from "./Project";

export function Files() {
  const project = useProject();
  const queryClient = useQueryClient();
  const picker = useRef<HTMLInputElement>(null);
  const [ticked, setTicked] = useState<ReadonlySet<string>>(new Set());
  const [deleting, setDeleting] = useState<Document | null>(null);
  const upload = useUpload(project.id);
  const job = useJob(project.id);
  const documents = useDocuments(project.id);
  const loadError = documents.error ?? job.error;
  const empty = documents.isSuccess && documents.items.length === 0;
  // A ticked file can be deleted in the meantime.
  const selected = documents.items.filter(({ id }) => ticked.has(id)).map(({ id }) => id);

  function tick(ids: string[], on: boolean) {
    const next = new Set(ticked);
    ids.forEach((id) => (on ? next.add(id) : next.delete(id)));
    setTicked(next);
  }

  return (
    <>
      <ProjectHeader project={project}>
        <input
          ref={picker}
          type="file"
          multiple
          accept=".pdf,.txt"
          hidden
          onChange={(event) => {
            upload.start(event.target.files);
            // Lets the same file be chosen again after a problem.
            event.target.value = "";
          }}
        />
        <Button
          variant="outline"
          disabled={upload.progress !== null}
          onClick={() => picker.current?.click()}
        >
          <Icon name="upload" />
          <span aria-live="polite">{upload.progress ?? "Upload files"}</span>
        </Button>
      </ProjectHeader>
      <div className="flex min-h-0 flex-1 flex-col xl:flex-row">
        <main className="min-w-0 flex-1 xl:overflow-y-auto">
          {upload.rejected.length > 0 && (
            <div role="alert" className="border-b border-line px-4 py-4 sm:px-8">
              <p className="font-semibold">These files were not uploaded:</p>
              <ul>
                {upload.rejected.map(({ name, reason }, index) => (
                  <li key={index} className="wrap-anywhere">
                    {name}: <span className="text-danger">{reason}</span>
                  </li>
                ))}
              </ul>
            </div>
          )}
          {documents.isPending && <p className="px-4 py-6 text-muted sm:px-8">Loading files</p>}
          {loadError && (
            <div className="flex flex-wrap items-center justify-between gap-4 px-4 py-4 sm:px-8">
              <Alert>{loadError.message}</Alert>
              <Button
                variant="quiet"
                onClick={() => {
                  void documents.refetch();
                  void job.refetch();
                }}
              >
                Try again
              </Button>
            </div>
          )}
          {documents.items.length > 0 && (
            <FileTable
              documents={documents.items}
              job={job.data}
              selected={selected}
              onTick={tick}
              onDelete={setDeleting}
            />
          )}
          {documents.hasNextPage && (
            <Button
              variant="quiet"
              className="mx-4 mt-3"
              disabled={documents.isFetchingNextPage}
              onClick={() => documents.fetchNextPage()}
            >
              Show more files
            </Button>
          )}
          {documents.isSuccess && (
            <button
              type="button"
              disabled={upload.progress !== null}
              onClick={() => picker.current?.click()}
              className={`m-4 block w-[calc(100%-2rem)] rounded-lg border-[1.5px] border-dashed px-4 text-center hover:bg-pale sm:mx-8 sm:my-6 sm:w-[calc(100%-4rem)] ${empty ? "py-20" : "py-5"} ${upload.dragging ? "border-action bg-mint" : "border-edge text-muted"}`}
            >
              {empty && (
                <span className="block text-lg font-semibold text-ink">
                  Add the files you want to ask about
                </span>
              )}
              <span className="font-semibold text-action underline">Choose files</span> or drop them
              anywhere on this page
              <span className="block text-sm">PDF or TXT</span>
            </button>
          )}
        </main>
        {documents.items.length > 0 && (
          <ProcessPanel
            projectId={project.id}
            job={job.data}
            selected={selected}
            total={documents.total}
            onStarted={() => setTicked(new Set())}
          />
        )}
      </div>
      {deleting && (
        <ConfirmDelete
          name={deleting.original_filename}
          kind="file"
          warning="This permanently deletes the file, and answers will no longer use it."
          onDelete={async () => {
            await unwrap(
              api.DELETE("/api/v1/documents/{document_id}", {
                params: { path: { document_id: deleting.id } },
              }),
            );
            await queryClient.invalidateQueries({ queryKey: documentsKey(project.id) });
          }}
          onClose={() => setDeleting(null)}
        />
      )}
    </>
  );
}

type FileTableProps = {
  documents: Document[];
  job: Job | null | undefined;
  selected: string[];
  onTick: (ids: string[], on: boolean) => void;
  onDelete: (document: Document) => void;
};

// Narrow screens show these values under the file's name instead.
const WIDE = "hidden px-2 md:table-cell";

function FileTable({ documents, job, selected, onTick, onDelete }: FileTableProps) {
  const everyId = documents.map(({ id }) => id);
  const busy = isActive(job);

  return (
    <table className="w-full text-left">
      <thead className="text-sm text-muted">
        <tr className="h-11 border-b border-line [&>th]:font-normal [&>th]:whitespace-nowrap">
          <th className="w-11 pl-4 sm:w-15 sm:pl-8">
            <Tick
              label="Select all files"
              checked={selected.length === documents.length}
              partly={selected.length > 0 && selected.length < documents.length}
              disabled={busy}
              onChange={(on) => onTick(everyId, on)}
            />
          </th>
          <th className="px-2">Name</th>
          <th className={WIDE}>File size</th>
          <th className={WIDE}>Chunks</th>
          <th className={WIDE}>Chunk size / overlap</th>
          <th className="px-2">Status</th>
          <th className="w-13 pr-2 sm:w-17 sm:pr-6">
            <span className="sr-only">Actions</span>
          </th>
        </tr>
      </thead>
      <tbody>
        {documents.map((document) => {
          const { id, original_filename: name, processing_run: run } = document;
          const state = fileState(document, job);
          const checked = selected.includes(id);
          const size = formatSize(document.size_bytes);
          const settings = run && `${run.chunk_size} / ${run.chunk_overlap}`;
          return (
            <tr key={id} className={`h-16 border-b border-line ${checked ? "bg-pale" : ""}`}>
              <td className="pl-4 sm:pl-8">
                <Tick
                  label={`Select ${name}`}
                  checked={checked}
                  disabled={busy}
                  onChange={(on) => onTick([id], on)}
                />
              </td>
              <td className="px-2 py-2.5">
                <p className="font-semibold wrap-anywhere">{name}</p>
                {state === "unreadable" && (
                  <p className="text-sm text-muted">
                    Upload a version that contains text, not scanned pages.
                  </p>
                )}
                <p className="text-sm text-muted md:hidden">
                  {size}
                  {run && `, ${run.chunk_count} chunks, ${settings}`}
                </p>
              </td>
              <td className={`${WIDE} whitespace-nowrap text-muted`}>{size}</td>
              <td className={WIDE}>{run?.chunk_count}</td>
              <td className={`${WIDE} text-muted`}>{settings}</td>
              <td className="px-2">
                <Status state={state} />
              </td>
              <td className="pr-2 sm:pr-6">
                <IconButton
                  icon="trash"
                  label={`Delete ${name}`}
                  className="text-muted hover:bg-desk hover:text-danger"
                  // The worker may be reading this file.
                  disabled={job?.status === "running"}
                  onClick={() => onDelete(document)}
                />
              </td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

type TickProps = {
  label: string;
  checked: boolean;
  partly?: boolean;
  disabled: boolean;
  onChange: (on: boolean) => void;
};

function Tick({ label, checked, partly = false, disabled, onChange }: TickProps) {
  return (
    <input
      type="checkbox"
      aria-label={label}
      checked={checked}
      disabled={disabled}
      ref={(input) => {
        if (input) input.indeterminate = partly;
      }}
      onChange={(event) => onChange(event.target.checked)}
      className="block size-4.5 accent-action"
    />
  );
}

const STATES: Record<FileState, { label: string; text: string; dot: string }> = {
  new: {
    label: "Not processed",
    text: "text-muted",
    dot: "rounded-full inset-ring-2 inset-ring-edge",
  },
  processing: {
    label: "Processing",
    text: "",
    dot: "rounded-full bg-action motion-safe:animate-pulse",
  },
  ready: { label: "Ready", text: "", dot: "rounded-full bg-action" },
  unsearchable: {
    label: "Not searchable yet",
    text: "text-muted",
    dot: "rounded-full inset-ring-2 inset-ring-edge",
  },
  unreadable: { label: "No readable text", text: "text-danger", dot: "rounded-xs bg-danger" },
};

function Status({ state }: { state: FileState }) {
  const { label, text, dot } = STATES[state];
  return (
    <span className={`flex items-center gap-2 font-semibold sm:whitespace-nowrap ${text}`}>
      <span className={`size-2.25 shrink-0 ${dot}`} />
      {label}
    </span>
  );
}

function formatSize(bytes: number) {
  const [value, unit] = bytes < 1e6 ? [bytes / 1e3, "KB"] : [bytes / 1e6, "MB"];
  return `${value < 10 ? Math.max(value, 0.1).toFixed(1) : Math.round(value)} ${unit}`;
}
