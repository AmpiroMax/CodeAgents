import { describe, expect, it } from "vitest";
import { dictationModel } from "./audio";

describe("dictationModel", () => {
  it("prefers the server's speech-to-text engine", () => {
    expect(dictationModel({ selected: "gemma4:e4b", canListen: true, hasStt: true })).toBeNull();
  });

  it("uses a selected model that can listen when there is no STT engine", () => {
    expect(dictationModel({ selected: "gemma4:e4b", canListen: true, hasStt: false })).toBe("gemma4:e4b");
  });

  it("lets the server pick otherwise", () => {
    expect(dictationModel({ selected: "qwen3:32b", canListen: false, hasStt: false })).toBeNull();
    expect(dictationModel({ selected: "x", canListen: null, hasStt: false })).toBeNull();
    expect(dictationModel({ selected: "", canListen: true, hasStt: false })).toBeNull();
  });
});
