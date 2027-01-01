import { type FormEvent, type ReactNode, useEffect, useState } from "react";

import type { Job } from "../api/client";
import {
  EMBED,
  type ProcessRequest,
  SPLIT,
  isActive,
  useProcess,
  useProcessingDefaults,
  useRetry,
} from "../api/processing";
import { Alert, Button, Field } from "./ui";

const STEPS = [
  { task: SPLIT, label: "Split into chunks" },
  { task: EMBED, label: "Make searchable" },
];
const SLOW_START_MS = 20_000;
const MODES = [
  {
    value: "pending",
    label: "Only what changed",
    hint: "Skips files already processed with these settings",
  },
  { value: "all", label: "Everything again", hint: "Replaces the existing chunks" },
];

type Props = {
  projectId: string;
  job: Job | null | undefined;
  /** The ids of the ticked files. */
  selected: string[];
  total: number;
  onStarted: () => void;
};

/** The settings for processing files, or the progress of the job that is running. */
export function ProcessPanel({ job, ...form }: Props) {
  const finished = job?.status === "done" ? job : null;
  const previous = finished?.params[SPLIT] as ProcessRequest | undefined;
  return (
    <aside
      aria-label="Processing"
      className="shrink-0 border-line bg-pale px-4 py-6 max-xl:border-t sm:px-6 xl:w-77 xl:overflow-y-auto xl:border-l"
    >
      {job && isActive(job) ? (
        <Progress job={job} />
      ) : (
        <>
          {job?.status === "failed" && <Failure job={job} />}
          <Settings {...form} previous={previous} />
        </>
      )}
    </aside>
  );
}

type SettingsProps = Omit<Props, "job"> & { previous: ProcessRequest | undefined };

function Settings({ projectId, selected, total, onStarted, previous }: SettingsProps) {
  const { data: defaults } = useProcessingDefaults();
  const process = useProcess(projectId);
  const [size, setSize] = useState<string>();
  const [everyFile, setEveryFile] = useState(false);
  const useSelection = selected.length > 0 && !everyFile;
  const count = useSelection ? selected.length : total;
  const files = count === 1 ? "1 file" : `${count} files`;
  // Start from the last settings that worked, so that new files get the same ones.
  const chunkSize = size ?? String(previous?.chunk_size ?? defaults?.chunk_size ?? "");
  const overlap = previous?.chunk_overlap ?? defaults?.chunk_overlap;

  function onSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    process.mutate(
      {
        mode: form.get("mode") as ProcessRequest["mode"],
        chunk_size: Number(form.get("chunk_size")),
        chunk_overlap: Number(form.get("chunk_overlap")),
        document_ids: useSelection ? selected : null,
      },
      { onSuccess: onStarted },
    );
  }

  return (
    <form onSubmit={onSubmit}>
      <h2 className="text-lg font-semibold">Process files</h2>
      <div role="group" aria-label="Files" className="mt-3 mb-5 flex rounded-lg bg-desk p-1">
        <Choice on={useSelection} disabled={!selected.length} onClick={() => setEveryFile(false)}>
          {selected.length} selected
        </Choice>
        <Choice on={!useSelection} onClick={() => setEveryFile(true)}>
          All {total}
        </Choice>
      </div>
      <div className="grid grid-cols-2 gap-3">
        <Field
          label="Chunk size"
          name="chunk_size"
          type="number"
          min={1}
          value={chunkSize}
          onChange={(event) => setSize(event.target.value)}
          required
        />
        <Field
          // Starts again once the value is known.
          key={overlap}
          label="Overlap"
          name="chunk_overlap"
          type="number"
          min={0}
          max={chunkSize ? Number(chunkSize) - 1 : undefined}
          defaultValue={overlap}
          required
        />
      </div>
      <p className="mt-1.5 text-sm text-muted">In characters</p>
      <fieldset className="mt-5">
        <legend className="mb-1 font-semibold">Mode</legend>
        {MODES.map(({ value, label, hint }) => (
          <label key={value} className="flex cursor-pointer gap-3 py-1.5">
            <input
              type="radio"
              name="mode"
              value={value}
              defaultChecked={value === "pending"}
              className="mt-1 size-4 shrink-0 accent-action"
            />
            <span>
              {label}
              <span className="block text-sm text-muted">{hint}</span>
            </span>
          </label>
        ))}
      </fieldset>
      {process.isError && <Alert>{process.error.message}</Alert>}
      <Button type="submit" className="mt-5 w-full" disabled={process.isPending || total === 0}>
        Process {files}
      </Button>
    </form>
  );
}

type ChoiceProps = { on: boolean; disabled?: boolean; onClick: () => void; children: ReactNode };

function Choice({ on, disabled, onClick, children }: ChoiceProps) {
  return (
    <button
      type="button"
      aria-pressed={on}
      disabled={disabled}
      onClick={onClick}
      className={`flex-1 rounded-md px-2 py-1.5 font-semibold ${on ? "bg-white" : "text-muted"}`}
    >
      {children}
    </button>
  );
}

function Failure({ job }: { job: Job }) {
  const retry = useRetry(job.project_id);
  return (
    <section className="mb-6 border-b border-line pb-6">
      <h2 className="text-lg font-semibold">Processing did not finish</h2>
      <Alert>{retry.error?.message ?? job.error_message}</Alert>
      {job.error_message?.startsWith("The job failed") && (
        <p className="mt-1 text-sm text-muted">
          If it fails again, the log of the background worker shows the reason.
        </p>
      )}
      <Button
        variant="outline"
        className="mt-4 w-full"
        disabled={retry.isPending}
        onClick={() => retry.mutate(job)}
      >
        Try again
      </Button>
    </section>
  );
}

function Progress({ job }: { job: Job }) {
  const steps = STEPS.filter(({ task }) => job.steps.includes(task));
  const finished = steps.filter(({ task }) => task in job.result).length;
  const queued = job.status === "queued";
  const [slow, setSlow] = useState(false);

  // A queued job does not change, so only a timer can tell that it waits too long.
  useEffect(() => {
    if (!queued) return;
    const left = Date.parse(job.created_at) + SLOW_START_MS - Date.now();
    const timer = setTimeout(() => setSlow(true), Math.max(left, 0));
    return () => {
      clearTimeout(timer);
      setSlow(false);
    };
  }, [queued, job.created_at]);

  return (
    <>
      <h2 className="text-lg font-semibold">Processing files</h2>
      <p className="text-muted">You can leave this page.</p>
      <progress
        aria-label="Finished steps"
        value={finished}
        max={steps.length}
        className="mt-4 mb-1 block h-2 w-full overflow-hidden rounded bg-desk [&::-moz-progress-bar]:bg-action [&::-webkit-progress-bar]:bg-desk [&::-webkit-progress-value]:bg-action"
      />
      <ol aria-live="polite" className="divide-y divide-line">
        {steps.map(({ task, label }, index) => (
          <li key={task} className="flex justify-between gap-4 py-3.5">
            <span>{label}</span>
            <span className="font-semibold">
              {index < finished
                ? "Done"
                : task === job.step && job.status === "running"
                  ? "Running"
                  : "Waiting"}
            </span>
          </li>
        ))}
      </ol>
      {slow && (
        <p role="status" className="mt-2 text-sm">
          This is taking longer than usual. If it does not move, check that the background worker is
          running.
        </p>
      )}
    </>
  );
}
