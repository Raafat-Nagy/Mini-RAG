import type { FormEvent } from "react";
import { useNavigate } from "react-router";

import { useCreateProject } from "../api/projects";
import { Alert, Button, Dialog, Field } from "./ui";

/** Creates a project, then opens its files. */
export function NewProject({ onClose }: { onClose: () => void }) {
  const navigate = useNavigate();
  const create = useCreateProject();

  function onSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    create.mutate(
      {
        name: String(form.get("name")),
        description: String(form.get("description")).trim() || null,
      },
      {
        onSuccess: ({ id }) => {
          onClose();
          void navigate(`/projects/${id}`);
        },
      },
    );
  }

  return (
    <Dialog title="New project" onClose={onClose}>
      {(close) => (
        <form onSubmit={onSubmit} className="mt-5 space-y-5">
          {/* The pattern rejects a name made of spaces only. */}
          <Field label="Name" name="name" maxLength={200} pattern=".*\S.*" autoFocus required />
          <Field label="Description (optional)" name="description" maxLength={2000} />
          {create.isError && <Alert>{create.error.message}</Alert>}
          <div className="flex justify-end gap-2">
            <Button variant="quiet" onClick={close}>
              Cancel
            </Button>
            <Button type="submit" disabled={create.isPending}>
              Create project
            </Button>
          </div>
        </form>
      )}
    </Dialog>
  );
}
