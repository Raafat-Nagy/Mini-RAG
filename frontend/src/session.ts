/** The access token of this browser tab. Closing the tab signs the user out. */
import { useSyncExternalStore } from "react";

const KEY = "mini-rag-token";
const listeners = new Set<() => void>();
let token = sessionStorage.getItem(KEY);
let expired = false;

function set(next: string | null, isExpired = false) {
  token = next;
  expired = isExpired;
  if (next) sessionStorage.setItem(KEY, next);
  else sessionStorage.removeItem(KEY);
  listeners.forEach((notify) => notify());
}

export const session = {
  get token() {
    return token;
  },
  get expired() {
    return expired;
  },
  start: (accessToken: string) => set(accessToken),
  end: () => set(null),
  expire: () => set(null, true),
};

function subscribe(notify: () => void) {
  listeners.add(notify);
  return () => listeners.delete(notify);
}

export function useToken() {
  return useSyncExternalStore(subscribe, () => token);
}

export function onSessionEnd(action: () => void) {
  subscribe(() => {
    if (!token) action();
  });
}
