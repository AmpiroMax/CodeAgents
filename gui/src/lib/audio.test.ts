import { describe, expect, it } from "vitest";
import {
  IDLE_RECORDER,
  MIN_RECORDING_MS,
  TOO_SHORT_MESSAGE,
  audioMimeOf,
  baseMime,
  blobToDataUrl,
  bytesToBase64,
  decideAudio,
  describeMicError,
  elapsedMs,
  extensionForMime,
  findAudioRow,
  formatClock,
  formatDuration,
  isAudioFile,
  isCapturing,
  isDataUrl,
  micSupport,
  pickRecorderMime,
  recorderReducer,
  recordingFilename,
  splitDataUrl,
  type AudioModelRow,
  type RecorderEvent,
  type RecorderState,
} from "./audio";

function run(events: RecorderEvent[], from: RecorderState = IDLE_RECORDER): RecorderState {
  return events.reduce(recorderReducer, from);
}

describe("recorderReducer", () => {
  it("goes idle → requesting → recording → processing → idle", () => {
    let s = recorderReducer(IDLE_RECORDER, { type: "start" });
    expect(s).toEqual({ phase: "requesting" });
    expect(isCapturing(s)).toBe(true);
    s = recorderReducer(s, { type: "granted", at: 1000 });
    expect(s).toEqual({ phase: "recording", startedAt: 1000 });
    expect(elapsedMs(s, 4200)).toBe(3200);
    s = recorderReducer(s, { type: "stop", at: 8000 });
    expect(s).toEqual({ phase: "processing", durationMs: 7000 });
    expect(isCapturing(s)).toBe(false);
    expect(elapsedMs(s, 99999)).toBe(7000);
    expect(recorderReducer(s, { type: "done" })).toEqual(IDLE_RECORDER);
  });

  it("rejects recordings shorter than the server minimum", () => {
    const s = run([
      { type: "start" },
      { type: "granted", at: 0 },
      { type: "stop", at: MIN_RECORDING_MS - 1 },
    ]);
    expect(s).toEqual({ phase: "error", message: TOO_SHORT_MESSAGE });
    expect(
      run([{ type: "start" }, { type: "granted", at: 0 }, { type: "stop", at: MIN_RECORDING_MS }]),
    ).toMatchObject({ phase: "processing" });
  });

  it("cancels from any active phase", () => {
    for (const events of [
      [{ type: "start" }],
      [{ type: "start" }, { type: "granted", at: 0 }],
      [{ type: "start" }, { type: "granted", at: 0 }, { type: "stop", at: 900 }],
    ] as RecorderEvent[][]) {
      expect(run([...events, { type: "cancel" }])).toEqual(IDLE_RECORDER);
    }
    expect(recorderReducer(IDLE_RECORDER, { type: "cancel" })).toBe(IDLE_RECORDER);
  });

  it("surfaces permission and processing failures, then dismisses", () => {
    const denied = run([{ type: "start" }, { type: "denied", message: "nope" }]);
    expect(denied).toEqual({ phase: "error", message: "nope" });
    expect(recorderReducer(denied, { type: "dismiss" })).toEqual(IDLE_RECORDER);
    // A new recording may start straight from the error state.
    expect(recorderReducer(denied, { type: "start" })).toEqual({
      phase: "requesting",
    });
    const failed = run([
      { type: "start" },
      { type: "granted", at: 0 },
      { type: "stop", at: 3000 },
      { type: "failed", message: "503" },
    ]);
    expect(failed).toEqual({ phase: "error", message: "503" });
  });

  it("ignores events that make no sense in the current phase", () => {
    const recording = run([{ type: "start" }, { type: "granted", at: 5 }]);
    for (const ev of [
      { type: "start" },
      { type: "granted", at: 99 },
      { type: "done" },
      { type: "dismiss" },
    ] as RecorderEvent[]) {
      expect(recorderReducer(recording, ev)).toBe(recording);
    }
    expect(recorderReducer(IDLE_RECORDER, { type: "stop", at: 10 })).toBe(IDLE_RECORDER);
    expect(recorderReducer(IDLE_RECORDER, { type: "granted", at: 10 })).toBe(IDLE_RECORDER);
  });
});

describe("formatting", () => {
  it("formats the recording clock", () => {
    expect(formatClock(0)).toBe("0:00");
    expect(formatClock(7300)).toBe("0:07");
    expect(formatClock(83_000)).toBe("1:23");
    expect(formatClock(3_725_000)).toBe("1:02:05");
    expect(formatClock(-5)).toBe("0:00");
  });

  it("formats clip durations", () => {
    expect(formatDuration(null)).toBeNull();
    expect(formatDuration(0)).toBeNull();
    expect(formatDuration(Number.NaN)).toBeNull();
    expect(formatDuration(2.44)).toBe("2.4 s");
    expect(formatDuration(75)).toBe("1:15");
  });
});

describe("MIME and files", () => {
  it("prefers webm/opus, falls back to Safari's mp4, else lets the browser pick", () => {
    expect(pickRecorderMime(() => true)).toBe("audio/webm;codecs=opus");
    expect(pickRecorderMime((m) => m === "audio/mp4")).toBe("audio/mp4");
    expect(pickRecorderMime(() => false)).toBe("");
    expect(
      pickRecorderMime((m) => {
        if (m.includes("webm")) throw new Error("bad");
        return true;
      }),
    ).toBe("audio/mp4");
  });

  it("maps MIME types to extensions and names recordings", () => {
    expect(baseMime("audio/webm;codecs=opus")).toBe("audio/webm");
    expect(extensionForMime("audio/webm;codecs=opus")).toBe("webm");
    expect(extensionForMime("audio/mp4")).toBe("m4a");
    expect(extensionForMime("audio/ogg; codecs=opus")).toBe("ogg");
    expect(extensionForMime("")).toBe("webm");
    expect(recordingFilename("audio/mp4", new Date(2026, 9, 10, 1, 2, 3))).toBe("voice-2026-10-10-010203.m4a");
  });

  it("tells audio files from other attachments", () => {
    expect(isAudioFile({ name: "q.m4a", type: "audio/x-m4a" })).toBe(true);
    expect(isAudioFile({ name: "q.aiff", type: "" })).toBe(true);
    expect(isAudioFile({ name: "voice.webm", type: "video/webm" })).toBe(true);
    expect(isAudioFile({ name: "clip.mp4", type: "video/mp4" })).toBe(false);
    expect(isAudioFile({ name: "notes.md", type: "text/markdown" })).toBe(false);
    expect(isAudioFile({ name: "photo.png", type: "image/png" })).toBe(false);
    expect(audioMimeOf({ name: "voice.webm", type: "video/webm" })).toBe("audio/webm");
    expect(audioMimeOf({ name: "q.aiff", type: "" })).toBe("audio/aiff");
    expect(audioMimeOf({ name: "x.wav", type: "audio/wav" })).toBe("audio/wav");
  });
});

describe("base64 / data URLs", () => {
  it("encodes bytes like btoa", () => {
    const naive = (b: Uint8Array) => btoa(Array.from(b, (c) => String.fromCharCode(c)).join(""));
    const bytes = new Uint8Array([0, 1, 2, 250, 255, 104, 105]);
    expect(bytesToBase64(bytes)).toBe("AAEC+v9oaQ==");
    // Larger than one chunk.
    const big = new Uint8Array(70_000).map((_, i) => i % 251);
    expect(bytesToBase64(big)).toBe(naive(big));
  });

  it("turns a Blob into a data URL the server accepts", async () => {
    const blob = new Blob([new Uint8Array([82, 73, 70, 70])], { type: "audio/webm;codecs=opus" });
    const url = await blobToDataUrl(blob);
    expect(url).toBe("data:audio/webm;codecs=opus;base64,UklGRg==");
    expect(isDataUrl(url)).toBe(true);
    expect(splitDataUrl(url)).toEqual({ mime: "audio/webm", base64: "UklGRg==" });
    expect(await blobToDataUrl(blob, "audio/webm")).toBe("data:audio/webm;base64,UklGRg==");
    expect(await blobToDataUrl(new Blob([]))).toBe("data:application/octet-stream;base64,");
  });

  it("rejects things that aren't base64 data URLs", () => {
    expect(splitDataUrl("UklGRg==")).toBeNull();
    expect(splitDataUrl("data:text/plain,hello")).toBeNull();
    expect(isDataUrl("data:text/plain,hello")).toBe(false);
  });
});

const row = (name: string, can: boolean, key = name): AudioModelRow => ({
  key,
  name,
  provider: "default",
  can_listen: can,
  max_clip_s: can ? 30 : null,
  source: "test",
});

describe("decideAudio", () => {
  const models = [row("gemma4:31b", false, "general"), row("gemma4:e4b", true, "listen")];

  it("allows voice messages when the selected model can listen", () => {
    expect(decideAudio("gemma4:e4b", models[1]!)).toEqual({
      canListen: true, hint: "gemma4:e4b listens to voice messages (in 30 s windows).",
    });
  });

  it("requires confirmed native audio support", () => {
    expect(decideAudio("gemma4:31b", models[0]!)).toMatchObject({
      canListen: false, hint: expect.stringContaining("Choose a model with the mic glyph"),
    });
    expect(decideAudio("auto", null)).toMatchObject({
      canListen: false, hint: expect.stringContaining("Audio support is unconfirmed"),
    });
  });

  it("finds a model's row by key or runtime name", () => {
    expect(findAudioRow(models, "listen")?.name).toBe("gemma4:e4b");
    expect(findAudioRow(models, "gemma4:31b")?.key).toBe("general");
    expect(findAudioRow(models, "")).toBeNull();
    expect(findAudioRow(models, "nope")).toBeNull();
  });
});

describe("microphone availability", () => {
  const ok = {
    hasGetUserMedia: true,
    hasMediaRecorder: true,
    secureContext: true,
    policyAllows: null,
  };

  it("is available in a normal secure page", () => {
    expect(micSupport(ok)).toEqual({ available: true });
  });

  it("requires microphone APIs, permission policy and a secure context", () => {
    const noApi = micSupport({ ...ok, hasGetUserMedia: false });
    expect(noApi.available).toBe(false);
    if (!noApi.available) expect(noApi.reason).toContain("in this browser");
    expect(micSupport({ ...ok, policyAllows: false }).available).toBe(false);
    expect(micSupport({ ...ok, hasMediaRecorder: false }).available).toBe(false);
    expect(micSupport({ ...ok, secureContext: false }).available).toBe(false);
  });

  it("classifies getUserMedia errors", () => {
    expect(describeMicError("NotAllowedError", "Permission denied").blocked).toBe(true);
    expect(describeMicError("NotFoundError", "").blocked).toBe(false);
    expect(describeMicError("NotReadableError", "").message).toContain("busy");
    expect(describeMicError("Weird", "boom").message).toContain("boom");
  });
});
