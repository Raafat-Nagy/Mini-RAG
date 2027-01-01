import { type ComponentProps, type ReactNode, useEffect, useId, useRef } from "react";
import { createPortal } from "react-dom";

const VARIANTS = {
  primary: "bg-action text-white hover:bg-action-dark",
  outline: "bg-white text-action inset-ring-[1.5px] inset-ring-action hover:bg-pale",
  quiet: "text-action hover:bg-desk",
  danger: "bg-danger text-white hover:brightness-90",
};

type ButtonProps = ComponentProps<"button"> & { variant?: keyof typeof VARIANTS };

export function Button({ variant = "primary", className = "", ...props }: ButtonProps) {
  return (
    <button
      type="button"
      className={`inline-flex items-center justify-center gap-2 rounded-md px-4 py-2 font-semibold disabled:opacity-60 ${VARIANTS[variant]} ${className}`}
      {...props}
    />
  );
}

type FieldProps = ComponentProps<"input"> & { label: string; hint?: string };

export function Field({ label, hint, className = "", ...props }: FieldProps) {
  return (
    <label className={`block ${className}`}>
      <span className="mb-1.5 block font-semibold">{label}</span>
      <input
        className="w-full rounded-md border-[1.5px] border-edge bg-white px-3 py-2"
        {...props}
      />
      {hint && <span className="mt-1.5 block text-sm text-muted">{hint}</span>}
    </label>
  );
}

export function Alert({ children }: { children: ReactNode }) {
  return (
    <p role="alert" className="font-medium text-danger">
      {children}
    </p>
  );
}

const ICONS = {
  plus: "M12 5v14M5 12h14",
  upload: "M12 16V4M7 9l5-5 5 5M4 20h16",
  trash: "M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13",
  send: "M4 12h15M13 6l6 6-6 6",
  signOut: "M10 4H5v16h5M15 8l4 4-4 4M9 12h10",
  close: "M6 6l12 12M18 6L6 18",
  more: "M4.4 12a.6.6 0 1 0 1.2 0a.6.6 0 1 0-1.2 0M11.4 12a.6.6 0 1 0 1.2 0a.6.6 0 1 0-1.2 0M18.4 12a.6.6 0 1 0 1.2 0a.6.6 0 1 0-1.2 0",
  edit: "M4 20h4L19 9l-4-4L4 16zM13 7l4 4",
  copy: "M9 9h11v11H9zM15 9V4H4v11h5",
  check: "M5 12.5l4.5 4.5L19 7.5",
  list: "M4 7h16M4 12h16M4 17h10",
  file: "M6 3h8l4 4v14H6zM9 11h6M9 15h6",
};

export function Icon({ name }: { name: keyof typeof ICONS }) {
  return (
    <svg
      viewBox="0 0 24 24"
      aria-hidden
      className="size-4.5 shrink-0 fill-none stroke-current stroke-[1.8] [stroke-linecap:round] [stroke-linejoin:round]"
    >
      <path d={ICONS[name]} />
    </svg>
  );
}

type IconButtonProps = ComponentProps<"button"> & { icon: keyof typeof ICONS; label: string };

/** A button that shows only an icon; the label is for screen readers and the tooltip. */
export function IconButton({ icon, label, className = "", ...props }: IconButtonProps) {
  return (
    <button
      type="button"
      aria-label={label}
      title={label}
      className={`grid size-9 shrink-0 place-items-center rounded-md disabled:opacity-40 ${className}`}
      {...props}
    >
      <Icon name={icon} />
    </button>
  );
}

export function Logo() {
  return (
    <span className="flex items-center gap-2.5 text-xl font-bold tracking-tight">
      <img src="/favicon.svg" alt="" className="size-8 rounded-lg ring-2 ring-white" />
      Mini-RAG
    </span>
  );
}

type DialogProps = {
  title: string;
  onClose: () => void;
  /** Receives the function that closes the dialog. */
  children: (close: () => void) => ReactNode;
};

export function Dialog({ title, onClose, children }: DialogProps) {
  const dialog = useRef<HTMLDialogElement>(null);
  const titleId = useId();

  useEffect(() => dialog.current?.showModal(), []);

  // Outside the page's own elements, whose colours it would inherit.
  return createPortal(
    <dialog
      ref={dialog}
      onClose={onClose}
      aria-labelledby={titleId}
      className="m-auto w-[min(28rem,calc(100vw-2rem))] rounded-lg p-7 text-ink backdrop:bg-ink/50"
    >
      <h2 id={titleId} className="text-xl font-bold wrap-anywhere">
        {title}
      </h2>
      {children(() => dialog.current?.close())}
    </dialog>,
    document.body,
  );
}
