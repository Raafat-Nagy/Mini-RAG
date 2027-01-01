import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useEffect, useEffectEvent, useState } from "react";

import { ApiError, api, unwrap } from "../api/client";
import { documentsKey } from "../api/processing";

type Rejected = { name: string; reason: string };

const REASONS: Record<string, string> = {
  file_too_large: "This file is larger than the server allows.",
  unsupported_file_type: "Only PDF and TXT files can be used.",
};

function uploadFile(projectId: string, file: File) {
  return unwrap(
    api.POST("/api/v1/documents/upload", {
      // The generated type describes the file as text.
      body: { project_id: projectId, file: file as unknown as string },
      bodySerializer() {
        const form = new FormData();
        form.set("project_id", projectId);
        form.set("file", file);
        return form;
      },
    }),
  );
}

/** Upload files chosen with a button or dropped anywhere on the page. */
export function useUpload(projectId: string) {
  const queryClient = useQueryClient();
  const [position, setPosition] = useState(0);
  const [dragging, setDragging] = useState(false);

  const upload = useMutation({
    // One file at a time, so one bad file does not stop the others.
    async mutationFn(files: File[]) {
      const rejected: Rejected[] = [];
      for (const [index, file] of files.entries()) {
        setPosition(index + 1);
        try {
          await uploadFile(projectId, file);
        } catch (error) {
          const { code = "", message } = error as ApiError;
          rejected.push({ name: file.name, reason: REASONS[code] ?? message });
        }
      }
      return rejected;
    },
    onSuccess: () => queryClient.invalidateQueries({ queryKey: documentsKey(projectId) }),
  });

  function start(list: FileList | null | undefined) {
    const files = [...(list ?? [])];
    if (files.length > 0 && !upload.isPending) upload.mutate(files);
  }

  const onDrag = useEffectEvent((event: DragEvent) => {
    if (!event.dataTransfer?.types.includes("Files")) return;
    // Without this the browser leaves the page to open the dropped file.
    event.preventDefault();
    // Leaving the window has no related element; leaving a child element has one.
    setDragging(event.type === "dragover" || (event.type === "dragleave" && !!event.relatedTarget));
    if (event.type === "drop") start(event.dataTransfer.files);
  });

  useEffect(() => {
    const listener = (event: DragEvent) => onDrag(event);
    const types = ["dragover", "dragleave", "drop"] as const;
    types.forEach((type) => window.addEventListener(type, listener));
    return () => types.forEach((type) => window.removeEventListener(type, listener));
  }, []);

  return {
    start,
    dragging,
    rejected: upload.data ?? [],
    progress: upload.isPending ? `Uploading ${position} of ${upload.variables.length}` : null,
  };
}
