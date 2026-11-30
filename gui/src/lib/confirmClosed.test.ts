import { createElement, createRef } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import { Composer } from "../components/Composer";
import { DECISION_CLOSED_NOTE, DecisionClosedError, confirmTool } from "./api";
import { MockSessionsApi } from "./sessionsMock";

afterEach(() => vi.unstubAllGlobals());

const reply = (status: number, body: unknown) =>
  vi.fn(async () => new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } }));

describe("POST /chat/confirm after the prompt closed", () => {
  it("410 decision_closed → DecisionClosedError with the reason", async () => {
    vi.stubGlobal(
      "fetch",
      reply(410, { error: "decision_closed", status: "expired", message: "The approval prompt expired." }),
    );
    const err = await confirmTool("", "d1", true, false).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(DecisionClosedError);
    expect(err).toMatchObject({ reason: "expired", message: "The approval prompt expired." });

    vi.stubGlobal("fetch", reply(410, { error: "decision_closed", status: "cancelled" }));
    await expect(confirmTool("", "d1", false, false)).rejects.toMatchObject({ reason: "cancelled" });
  });

  it("404 decision_not_found → DecisionClosedError; other failures stay errors", async () => {
    vi.stubGlobal("fetch", reply(404, { error: "decision_not_found", message: "unknown decision" }));
    await expect(confirmTool("", "d2", true, false)).rejects.toMatchObject({
      name: "DecisionClosedError",
      reason: "not_found",
    });
    vi.stubGlobal("fetch", reply(500, { error: "boom" }));
    const err = await confirmTool("", "d3", true, false).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(Error);
    expect(err).not.toBeInstanceOf(DecisionClosedError);
  });

  it("the mock answers an unknown decision the same way", async () => {
    await expect(new MockSessionsApi().confirmTool("nope", true)).rejects.toBeInstanceOf(DecisionClosedError);
  });

  it("the composer shows the note quietly (not as an error)", () => {
    const props = {
      input: "",
      files: [],
      audioClips: [],
      error: null as string | null,
      canSend: false,
      running: false,
      mode: "agent",
      inputRef: createRef<HTMLTextAreaElement>(),
      voice: null,
      voiceNote: null,
      onInputChange: vi.fn(),
      onFilesChange: vi.fn(),
      onAddAudio: vi.fn(),
      onRemoveAudio: vi.fn(),
      onSend: vi.fn(),
      onSendAfter: vi.fn(),
      onStop: vi.fn(),
      onDismissError: vi.fn(),
      notice: DECISION_CLOSED_NOTE,
    };
    const html = renderToStaticMarkup(createElement(Composer, props));
    expect(html).toContain('<div class="composer-notice" role="status">Запрос уже неактуален</div>');
    expect(html).not.toContain("composer-error");
    // A real error wins over the note.
    const withError = renderToStaticMarkup(createElement(Composer, { ...props, error: "offline" }));
    expect(withError).toContain("composer-error");
    expect(withError).not.toContain("composer-notice");
  });
});
