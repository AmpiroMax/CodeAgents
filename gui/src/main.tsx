import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import App from "./App";
import "./App.css";
import { defaultApiBase } from "./lib/api";
import { installAuthFetch } from "./lib/auth";

// Every API request carries the token the server put into this page.
installAuthFetch(defaultApiBase());

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
