import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter, Navigate, Route, Routes } from "react-router";

import { LOCAL_CHAT } from "./api/chat";
import { ApiError } from "./api/client";
import { Layout } from "./components/Layout";
import "./index.css";
import { Chat } from "./pages/Chat";
import { Files } from "./pages/Files";
import { Project } from "./pages/Project";
import { Projects } from "./pages/Projects";
import { SignIn } from "./pages/SignIn";
import { onSessionEnd } from "./session";

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      // The API answered, so asking again would give the same error.
      retry: (failures, error) => failures < 1 && !(error instanceof ApiError && error.code),
    },
  },
});
// Nothing can load these again.
queryClient.setQueryDefaults(LOCAL_CHAT, { gcTime: Infinity, staleTime: Infinity });
// The next user of this tab must not see the previous user's data.
onSessionEnd(() => queryClient.clear());

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <QueryClientProvider client={queryClient}>
      <BrowserRouter>
        <Routes>
          <Route path="/sign-in" element={<SignIn key="sign-in" />} />
          <Route path="/create-account" element={<SignIn key="create-account" newAccount />} />
          <Route element={<Layout />}>
            <Route index element={<Projects />} />
            <Route path="projects/:projectId" element={<Project />}>
              <Route index element={<Files />} />
              <Route path="chat/:conversationId?" element={<Chat />} />
            </Route>
          </Route>
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </BrowserRouter>
    </QueryClientProvider>
  </StrictMode>,
);
