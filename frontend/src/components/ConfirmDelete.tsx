import { useMutation } from "@tanstack/react-query";

import { Alert, Button, Dialog } from "./ui";

type Props = {
  name: string;
  kind: "project" | "file" | "conversation";
  warning: string;
  /** Deletes the item and refreshes the list that shows it. */
  onDelete: () => Promise<unknown>;
  onClose: () => void;
};

export function ConfirmDelete({ name, kind, warning, onDelete, onClose }: Props) {
  const remove = useMutation({ mutationFn: onDelete, onSuccess: onClose });

  return (
    <Dialog title={`Delete ${name}?`} onClose={onClose}>
      {(close) => (
        <>
          <p className="mt-2 mb-6">{warning}</p>
          {remove.isError && <Alert>{remove.error.message}</Alert>}
          <div className="mt-4 flex justify-end gap-2">
            <Button variant="quiet" onClick={close}>
              Keep {kind}
            </Button>
            <Button variant="danger" disabled={remove.isPending} onClick={() => remove.mutate()}>
              Delete {kind}
            </Button>
          </div>
        </>
      )}
    </Dialog>
  );
}
