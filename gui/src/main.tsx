import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import App from "./App";
import "./App.css";
import { defaultApiBase } from "./lib/api";
import { installAuthFetch } from "./lib/auth";
import { createHttpSessionsApi } from "./lib/sessionsApi";

async function start() {
  const base = defaultApiBase();
  installAuthFetch(base);
  const query = new URLSearchParams(window.location.search);
  const params = { chatId: query.get("chat")?.trim() || null, projectId: query.get("project")?.trim() || null };
  const mock = ["1", "true"].includes(query.get("mock")?.trim().toLowerCase() ?? "") || import.meta.env.VITE_MOCK === "1";
  const api = mock
    ? (await import("./lib/sessionsMock")).createMockSessionsApi({ autoRun: true, seed: true, managedLlama: true })
    : createHttpSessionsApi(base);
  createRoot(document.getElementById("root")!).render(
    <StrictMode>
      <App api={api} base={base} params={params} mock={mock} />
    </StrictMode>,
  );
}

void start();
