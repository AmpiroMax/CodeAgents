import { describe, expect, it } from "vitest";
import { ApiError, type RunEvent } from "./sessionsApi";
import { MockSessionsApi } from "./sessionsMock";

async function collect(it: AsyncIterable<RunEvent>): Promise<RunEvent[]> {
  const out: RunEvent[] = [];
  for await (const ev of it) out.push(ev);
  return out;
}

describe("MockSessionsApi — audio", () => {
  it("stores uploads, plays them back and sends them as audio content", async () => {
    const api = new MockSessionsApi();
    const project = (await api.listProjects())[0]!;
    const chat = await api.createChat(project.id);
    const att = await api.uploadAttachment(chat.id, {
      content_base64: `data:audio/webm;codecs=opus;base64,${"A".repeat(4000)}`,
      filename: "voice.webm",
    });
    expect(att).toMatchObject({ kind: "audio", name: "voice.webm", mime: "audio/webm" });
    expect(att.attachment_id).toMatch(/^a_[0-9a-z]{12}$/);
    expect(att.duration_s).toBeGreaterThan(0);
    expect(api.attachmentUrl(chat.id, att.attachment_id)).toMatch(/^data:audio\/webm;base64,/);
    expect(api.attachmentUrl("other", att.attachment_id)).toBe("");

    await api.sendMessage(chat.id, { text: "", attachments: [att.attachment_id] });
    const loaded = await api.loadChat(chat.id);
    expect(loaded.messages.at(-1)?.content).toEqual([
      expect.objectContaining({ type: "audio", attachment_id: att.attachment_id, name: "voice.webm" }),
    ]);
    api.endRun(chat.id);
    const events = await collect(api.events(chat.id, 0, new AbortController().signal));
    expect(events[0]).toMatchObject({ type: "run_start", user_text: "", attachments: [att] });
  });

  it("rejects unknown attachments and non-audio uploads like the server", async () => {
    const api = new MockSessionsApi();
    const project = (await api.listProjects())[0]!;
    const chat = await api.createChat(project.id);
    await expect(api.sendMessage(chat.id, { text: "", attachments: ["a_nope"] })).rejects.toBeInstanceOf(ApiError);
    await expect(
      api.uploadAttachment(chat.id, { content_base64: "data:image/png;base64,AAAA", filename: "x.png" }),
    ).rejects.toMatchObject({ status: 400 });
  });

  it("answers the capability and catalog endpoints", async () => {
    const api = new MockSessionsApi({ stepMs: 1 });
    const all = await api.audioModels();
    expect(all.transcribe_model).toBe("gemma4:e4b");
    expect((await api.audioModels("gemma4:31b")).models[0]?.can_listen).toBe(false);
    expect((await api.listModels()).some((m) => m.locality === "cloud")).toBe(true);
    const providers = await api.listProviders(true);
    expect(providers.find((p) => p.id === "llamacpp")?.healthy).toBe(false);
    await expect(api.transcribe({ content_base64: "AAAA" })).resolves.toMatchObject({ text: expect.any(String) });

    const deaf = new MockSessionsApi({ stepMs: 1, listeners: false });
    expect((await deaf.audioModels()).transcribe_model).toBeNull();
    await expect(deaf.transcribe({ content_base64: "AAAA" })).rejects.toMatchObject({
      status: 503,
      code: "no_audio_model",
    });
  });
});
