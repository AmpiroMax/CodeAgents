import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  IDLE_RECORDER,
  MAX_RECORDING_MS,
  baseMime,
  describeMicError,
  elapsedMs,
  isCapturing,
  micSupport,
  pickRecorderMime,
  recorderReducer,
  recordingFilename,
  type MicSupport,
  type RecorderEvent,
  type RecorderState,
  type VoiceMode,
} from "../lib/audio";

/** A finished recording, handed to ``onClip``. */
export type RecordedClip = {
  blob: Blob;
  /** Container type without codec parameters (``audio/webm``, ``audio/mp4``). */
  mime: string;
  filename: string;
  durationMs: number;
  mode: VoiceMode;
};

export type VoiceRecorder = {
  state: RecorderState;
  support: MicSupport;
  /** Milliseconds recorded so far (ticks while recording). */
  elapsed: number;
  start: (mode: VoiceMode) => void;
  /** Finish and hand the clip to ``onClip``. */
  stop: () => void;
  /** Discard the recording (or ignore a pending upload/transcription). */
  cancel: () => void;
  dismissError: () => void;
};

type FeaturePolicyDocument = Document & {
  featurePolicy?: { allowsFeature?: (feature: string) => boolean };
};

function detectMic(embedded: boolean): MicSupport {
  if (typeof window === "undefined" || typeof navigator === "undefined") {
    return { available: false, reason: "No microphone outside a browser." };
  }
  let policyAllows: boolean | null = null;
  try {
    const fp = (document as FeaturePolicyDocument).featurePolicy;
    if (fp && typeof fp.allowsFeature === "function") policyAllows = fp.allowsFeature("microphone");
  } catch {
    policyAllows = null;
  }
  return micSupport({
    hasGetUserMedia: typeof navigator.mediaDevices?.getUserMedia === "function",
    hasMediaRecorder: typeof MediaRecorder !== "undefined",
    secureContext: window.isSecureContext !== false,
    policyAllows,
    embedded,
  });
}

function releaseStream(stream: MediaStream | null): void {
  stream?.getTracks().forEach((t) => t.stop());
}

/**
 * Microphone recording for the composer (MediaRecorder; webm/opus where
 * supported, mp4/aac in Safari/WKWebView). The phases come from the pure
 * ``recorderReducer``; this hook owns the stream, the recorder and the
 * timer. While recording, Enter stops and Esc cancels (captured before the
 * composer and the global shortcuts see them).
 */
export function useVoiceRecorder(opts: {
  embedded: boolean;
  onClip: (clip: RecordedClip) => Promise<void>;
}): VoiceRecorder {
  const [state, setState] = useState<RecorderState>(IDLE_RECORDER);
  const stateRef = useRef<RecorderState>(IDLE_RECORDER);
  const [blockedReason, setBlockedReason] = useState<string | null>(null);
  const [now, setNow] = useState(() => Date.now());
  const onClipRef = useRef(opts.onClip);
  onClipRef.current = opts.onClip;
  const streamRef = useRef<MediaStream | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  /** Bumped on every start/cancel; late callbacks of an older attempt are ignored. */
  const attemptRef = useRef(0);

  const baseSupport = useMemo(() => detectMic(opts.embedded), [opts.embedded]);
  const support = useMemo<MicSupport>(
    () => (blockedReason ? { available: false, reason: blockedReason } : baseSupport),
    [baseSupport, blockedReason],
  );

  const transition = useCallback((event: RecorderEvent): RecorderState => {
    const next = recorderReducer(stateRef.current, event);
    if (next !== stateRef.current) {
      stateRef.current = next;
      setState(next);
    }
    return next;
  }, []);

  const discard = useCallback(() => {
    const rec = recorderRef.current;
    recorderRef.current = null;
    if (rec) {
      rec.ondataavailable = null;
      rec.onstop = null;
      if (rec.state !== "inactive") {
        try {
          rec.stop();
        } catch {
          // already stopped
        }
      }
    }
    releaseStream(streamRef.current);
    streamRef.current = null;
    chunksRef.current = [];
  }, []);

  const start = useCallback(
    (mode: VoiceMode) => {
      if (!support.available) return;
      const cur = stateRef.current;
      if (cur.phase !== "idle" && cur.phase !== "error") return;
      transition({ type: "start", mode });
      const attempt = ++attemptRef.current;
      const constraints: MediaStreamConstraints = {
        audio: { echoCancellation: true, noiseSuppression: true, channelCount: 1 },
      };
      navigator.mediaDevices
        .getUserMedia(constraints)
        .then((stream) => {
          if (attempt !== attemptRef.current) {
            releaseStream(stream);
            return;
          }
          const wanted = pickRecorderMime((m) => MediaRecorder.isTypeSupported(m));
          const recorder = wanted ? new MediaRecorder(stream, { mimeType: wanted }) : new MediaRecorder(stream);
          streamRef.current = stream;
          recorderRef.current = recorder;
          chunksRef.current = [];
          recorder.ondataavailable = (e: BlobEvent) => {
            if (e.data && e.data.size > 0) chunksRef.current.push(e.data);
          };
          recorder.start(1000);
          const at = Date.now();
          setNow(at);
          transition({ type: "granted", at });
        })
        .catch((err: unknown) => {
          if (attempt !== attemptRef.current) return;
          const name = err instanceof Error ? err.name : "";
          const message = err instanceof Error ? err.message : String(err);
          const described = describeMicError(name, message);
          if (described.blocked) setBlockedReason(described.message);
          transition({ type: "denied", message: described.message });
        });
    },
    [support.available, transition],
  );

  const stop = useCallback(() => {
    const cur = stateRef.current;
    if (cur.phase === "requesting") {
      attemptRef.current += 1;
      transition({ type: "cancel" });
      return;
    }
    if (cur.phase !== "recording") return;
    const next = transition({ type: "stop", at: Date.now() });
    const recorder = recorderRef.current;
    if (next.phase !== "processing" || !recorder) {
      discard(); // too short
      return;
    }
    const attempt = attemptRef.current;
    const mode = next.mode;
    const durationMs = next.durationMs;
    recorder.onstop = () => {
      const type = baseMime(recorder.mimeType) || "audio/webm";
      const blob = new Blob(chunksRef.current, { type });
      recorderRef.current = null;
      releaseStream(streamRef.current);
      streamRef.current = null;
      chunksRef.current = [];
      if (attempt !== attemptRef.current) return;
      const clip: RecordedClip = {
        blob,
        mime: type,
        filename: recordingFilename(type, new Date()),
        durationMs,
        mode,
      };
      onClipRef.current(clip).then(
        () => {
          if (attempt === attemptRef.current) transition({ type: "done" });
        },
        (err: unknown) => {
          if (attempt === attemptRef.current) {
            transition({ type: "failed", message: err instanceof Error ? err.message : String(err) });
          }
        },
      );
    };
    try {
      recorder.stop();
    } catch (err) {
      discard();
      transition({ type: "failed", message: err instanceof Error ? err.message : String(err) });
    }
  }, [discard, transition]);

  const cancel = useCallback(() => {
    attemptRef.current += 1;
    discard();
    transition({ type: "cancel" });
  }, [discard, transition]);

  const dismissError = useCallback(() => {
    transition({ type: "dismiss" });
  }, [transition]);

  // Timer while recording; auto-stop at the server's limit.
  const recording = state.phase === "recording";
  useEffect(() => {
    if (!recording) return;
    const handle = window.setInterval(() => {
      const t = Date.now();
      setNow(t);
      if (elapsedMs(stateRef.current, t) >= MAX_RECORDING_MS) stop();
    }, 250);
    return () => window.clearInterval(handle);
  }, [recording, stop]);

  // Enter stops, Esc cancels — before the textarea or global shortcuts react.
  const capturing = isCapturing(state);
  useEffect(() => {
    if (!capturing) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.isComposing) return;
      if (event.key === "Enter" && !event.shiftKey && !event.altKey && !event.metaKey && !event.ctrlKey) {
        event.preventDefault();
        event.stopPropagation();
        stop();
      } else if (event.key === "Escape") {
        event.preventDefault();
        event.stopPropagation();
        cancel();
      }
    };
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
  }, [cancel, capturing, stop]);

  // Never leave the microphone open.
  useEffect(
    () => () => {
      attemptRef.current += 1;
      discard();
    },
    [discard],
  );

  return { state, support, elapsed: elapsedMs(state, now), start, stop, cancel, dismissError };
}

/** Duration of an audio file (metadata only), or ``null``. */
export function probeAudioDuration(file: Blob): Promise<number | null> {
  return new Promise((resolve) => {
    if (typeof document === "undefined") {
      resolve(null);
      return;
    }
    const url = URL.createObjectURL(file);
    const audio = document.createElement("audio");
    let settled = false;
    const finish = (value: number | null) => {
      if (settled) return;
      settled = true;
      URL.revokeObjectURL(url);
      audio.removeAttribute("src");
      resolve(value);
    };
    audio.preload = "metadata";
    audio.onloadedmetadata = () =>
      finish(Number.isFinite(audio.duration) && audio.duration > 0 ? audio.duration : null);
    audio.onerror = () => finish(null);
    window.setTimeout(() => finish(null), 5000);
    audio.src = url;
  });
}
