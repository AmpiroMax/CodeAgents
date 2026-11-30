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

    await api.sendMessage(chat.id, { attachments: [att.attachment_id] });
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

it("starts only the opted-in llama.cpp profile and reports its health until restart", async () => {
  const unmanaged = new MockSessionsApi({ stepMs: 0 });
  expect((await unmanaged.listProviders()).some((p) => p.canStartLocal)).toBe(false);
  await expect(unmanaged.startLocalModel("omni")).rejects.toThrow("No managed local model");

  const api = new MockSessionsApi({ managedLlama: true, stepMs: 0 });
  const capable = (await api.listProviders()).filter((p) => p.canStartLocal);
  expect(capable).toMatchObject([{ id: "llamacpp", models: expect.arrayContaining(["omni"]), activeModel: null }]);
  const probe = async () => (await api.listProviders(true)).find((p) => p.id === "llamacpp");
  await expect(api.startLocalModel("muse")).rejects.toThrow("No managed local model");
  expect(await probe()).toMatchObject({ healthy: false, error: expect.any(String) });
  await api.startLocalModel("omni");
  await api.startLocalModel("omni");
  const running = await probe();
  expect(running).toMatchObject({ healthy: true, canStartLocal: true });
  expect(running).not.toHaveProperty("error");
  expect((await api.listProviders()).find((p) => p.id === "llamacpp")).not.toHaveProperty("healthy");
  api.restart();
  expect(await probe()).toMatchObject({ healthy: false, canStartLocal: true });
});

it("switches the shared llama.cpp port only after stopping its active profile", async () => {
  const api = new MockSessionsApi({ managedLlama: true, stepMs: 0 });
  const provider = async () => (await api.listProviders()).find((p) => p.id === "llamacpp");
  const first = "gemma4_llamacpp";
  const second = "gpt_oss_llamacpp";
  expect((await provider())?.models).toEqual(expect.arrayContaining([first, second]));
  await api.startLocalModel(first);
  await expect(api.startLocalModel(second)).rejects.toMatchObject({ status: 409 });
  await expect(api.stopLocalModel(second)).rejects.toThrow();
  expect((await provider())?.activeModel).toBe(first);
  await api.stopLocalModel(first);
  expect((await provider())?.activeModel).toBeNull();
  await api.startLocalModel(second);
  expect((await provider())?.activeModel).toBe(second);
});

describe("MockSessionsApi follow-ups", () => {
  it("drains in order after cancellation and keeps parallel chat attachments independent", async () => {
    const api = new MockSessionsApi();
    const [project] = await api.listProjects();
    const { id } = await api.createChat(project!.id);
    const recording = await api.uploadAttachment(id, {
      filename: "speech.webm", content_base64: `data:audio/webm;base64,${"A".repeat(400)}`,
    });
    const active = await api.sendMessage(id, { text: "one", attachments: [recording.attachment_id] });
    api.emit(id, { type: "delta", content: "partial answer" });
    const [two, remove, three] = await Promise.all(["two", "remove", "three"].map((text) =>
      api.sendMessage(id, { text, when_busy: "after" }),
    ));
    const child = await api.sendMessage(id, { text: "fork", when_busy: "parallel" });
    expect(child.chat_id).not.toBe(id);
    expect((await api.loadChat(child.chat_id)).messages[1]?.content[0]?.text).toBe("partial answer");
    expect(api.attachmentUrl(child.chat_id, recording.attachment_id)).toBe(api.attachmentUrl(id, recording.attachment_id));
    expect(await api.cancelRun(child.chat_id, two!.run_id)).toBe(false);
    expect(await api.cancelRun(id, remove!.run_id)).toBe(true);
    expect(await api.cancelRun(id, active.run_id)).toBe(true);
    expect(await api.cancelRun(id, active.run_id)).toBe(false);
    api.endRun(id, "completed", "answer two");
    api.endRun(id);
    const history = (await api.loadChat(id)).messages.map((m) => m.content[0]?.text);
    expect(history).toEqual(["one", "partial answer", "two", "answer two", "three"]);
    const events = await collect(api.events(id, 0, new AbortController().signal));
    expect(events[0]).toMatchObject({ user_text: "three", run_id: three!.run_id });
    expect(await api.cancelRun(child.chat_id, child.run_id)).toBe(true);
  });

  it("drops pending messages on restart", async () => {
    const api = new MockSessionsApi();
    const [project] = await api.listProjects();
    const { id } = await api.createChat(project!.id);
    api.startRun(id, "first");
    const queued = await api.sendMessage(id, { text: "discard", when_busy: "after" });
    api.restart();
    expect(await api.cancelRun(id, queued.run_id)).toBe(false);
    expect(await api.sendMessage(id, { text: "new", when_busy: "after" })).not.toHaveProperty("queued");
    api.endRun(id);
    expect((await api.loadChat(id)).messages.map((m) => m.content[0]?.text)).toEqual(["first", "new"]);
  });
});
