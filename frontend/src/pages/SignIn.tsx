import { useMutation } from "@tanstack/react-query";
import type { FormEvent } from "react";
import { Link, Navigate } from "react-router";

import { ApiError, api, unwrap } from "../api/client";
import layers from "../assets/layers.svg";
import { Alert, Button, Field, Logo } from "../components/ui";
import { session, useToken } from "../session";

type Credentials = { email: string; password: string };

async function signIn(body: Credentials) {
  const { access_token } = await unwrap(api.POST("/api/v1/auth/login", { body }));
  session.start(access_token);
}

async function createAccount(body: Credentials) {
  await unwrap(api.POST("/api/v1/auth/register", { body }));
  await signIn(body);
}

function describe(error: Error) {
  const invalid = error instanceof ApiError && error.code === "validation_error";
  return invalid ? "This email address is not valid. Check it and try again." : error.message;
}

export function SignIn({ newAccount = false }: { newAccount?: boolean }) {
  const submit = useMutation({ mutationFn: newAccount ? createAccount : signIn });

  if (useToken()) return <Navigate to="/" replace />;

  function onSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    submit.mutate({
      email: String(form.get("email")),
      password: String(form.get("password")),
    });
  }

  const action = newAccount ? "Create account" : "Sign in";
  return (
    <div className="grid min-h-dvh bg-white lg:grid-cols-[minmax(25rem,36%)_1fr]">
      <title>{`${action} - Mini-RAG`}</title>
      <main className="w-full max-w-100 place-self-center px-5 py-10">
        <Logo />
        <h1 className="mt-9 mb-6 text-3xl font-bold tracking-tight">{action}</h1>
        <form onSubmit={onSubmit} className="space-y-5">
          {session.expired && !submit.isError && (
            <p role="status">Your session ended. Sign in again to continue.</p>
          )}
          <Field label="Email" name="email" type="email" autoComplete="email" maxLength={320} required />
          <Field
            label="Password"
            name="password"
            type="password"
            autoComplete={newAccount ? "new-password" : "current-password"}
            hint={newAccount ? "Use at least 12 characters." : undefined}
            minLength={newAccount ? 12 : undefined}
            maxLength={128}
            required
          />
          {submit.isError && <Alert>{describe(submit.error)}</Alert>}
          <Button type="submit" className="w-full" disabled={submit.isPending}>
            {action}
          </Button>
        </form>
        <p className="mt-5 text-muted">
          {newAccount ? "Already have an account? " : "New here? "}
          <Link
            to={newAccount ? "/sign-in" : "/create-account"}
            className="font-semibold text-action hover:underline"
          >
            {newAccount ? "Sign in" : "Create an account"}
          </Link>
        </p>
      </main>
      <div className="hidden place-items-center bg-forest bg-radial from-[#2f8069] via-forest via-50% to-[#0d3029] p-12 lg:grid">
        <img src={layers} alt="" className="max-h-[calc(100dvh-6rem)] w-full max-w-155" />
      </div>
    </div>
  );
}
