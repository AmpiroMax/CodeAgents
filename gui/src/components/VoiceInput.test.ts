import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { MicControls, RecordingStrip, type VoiceControls } from "./VoiceInput";

const unavailable = { canListen: false, hint: "Choose a model with the mic glyph." };
const voice: VoiceControls = {
  support: { available: true },
  state: { phase: "idle" },
  elapsed: 0,
  decision: { canListen: true, hint: "The model listens to voice messages." },
  onStart: vi.fn(),
  onStop: vi.fn(),
  onCancel: vi.fn(),
};

describe("native voice controls", () => {
  it("offers a single mic action for supported models", () => {
    const html = renderToStaticMarkup(createElement(MicControls, { voice, disabled: false }));
    expect(html.match(/<button\b/g)).toHaveLength(1);
    expect(html).toContain('aria-label="Record a voice message"');
    expect(html).not.toContain('disabled=""');
  });

  it("disables a new recording without native audio support", () => {
    const html = renderToStaticMarkup(createElement(MicControls, {
      voice: { ...voice, decision: unavailable },
      disabled: false,
    }));
    expect(html).toContain('disabled=""');
    expect(html).toContain(unavailable.hint);
  });

  it("keeps stop and cancel available if the model changes mid-recording", () => {
    const recording: VoiceControls = {
      ...voice, state: { phase: "recording", startedAt: 0 }, elapsed: 2000, decision: unavailable,
    };
    const mic = renderToStaticMarkup(createElement(MicControls, { voice: recording, disabled: true }));
    const strip = renderToStaticMarkup(createElement(RecordingStrip, { voice: recording }));
    expect(mic).toContain('aria-label="Stop recording"');
    expect(mic).not.toContain('disabled=""');
    expect(strip).toContain("Recording a voice message");
    expect(strip).toContain(">Send</button>");
    expect(strip).toContain('aria-label="Cancel recording"');
  });
});
