import { afterEach, describe, expect, it, vi } from "vitest";
import { uploadRequestBody } from "./api";
import { submitMessage, withAttachedFiles } from "./sendMessage";
import { createHttpSessionsApi } from "./sessionsApi";
import { MockSessionsApi } from "./sessionsMock";

afterEach(() => {
  vi.unstubAllGlobals();
});

const notes = () => new File(["hello"], "notes.txt", { type: "text/plain" });

describe("submitMessage — paperclip files land in the chat's project (repro r2)", () => {
  it("creates the chat first, then uploads with its chat_id", async () => {
    const api = new MockSessionsApi();
    const projectB = await api.createProject("/work/projB");
    const calls: string[] = [];
    let created = "";
    const spy = {
      uploadFile: (chatId: string, name: string, b64: string) => {
        calls.push(`upload ${chatId} ${name}`);
        return api.uploadFile(chatId, name, b64);
      },
      uploadAttachment: api.uploadAttachment.bind(api),
      sendMessage: (chatId: string, body: Parameters<MockSessionsApi["sendMessage"]>[1]) => {
        calls.push(`send ${chatId}`);
        return api.sendMessage(chatId, body);
      },
    };
    const sent = await submitMessage(
      {
        api: spy,
        createChat: async () => {
          created = (await api.createChat(projectB.id)).id;
          calls.push(`create ${created}`);
          return created;
        },
      },
      { chatId: null, text: "read this", files: [notes()], clips: [], mode: "agent", model: "" },
    );
    expect(sent.chatId).toBe(created);
    expect(calls).toEqual([`create ${created}`, `upload ${created} notes.txt`, `send ${created}`]);
    expect(api.uploads).toEqual([
      { chatId: created, root: "/work/projB", saved: ".codeagents/uploads/notes.txt", contentBase64: btoa("hello") },
    ]);
    expect(sent.text).toBe("read this\n\nAttached files:\n- .codeagents/uploads/notes.txt");
    const chat = await api.loadChat(created);
    expect(chat.messages.at(-1)?.content[0]).toEqual({ type: "text", text: sent.text });
  });

  it("uses the open chat without creating one", async () => {
    const api = new MockSessionsApi();
    const project = await api.createProject("/work/p");
    const open = (await api.createChat(project.id)).id;
    const createChat = vi.fn(async () => "never");
    await submitMessage({ api, createChat }, { chatId: open, text: "", files: [notes()], clips: [], mode: "ask", model: "m" });
    expect(createChat).not.toHaveBeenCalled();
    expect(api.uploads.map((u) => u.chatId)).toEqual([open]);
  });

  it("reports which file failed to upload", async () => {
    const api = new MockSessionsApi();
    const project = await api.createProject("/work/p");
    const open = (await api.createChat(project.id)).id;
    await expect(
      submitMessage(
        { api, createChat: async () => open },
        { chatId: open, text: "x", files: [new File(["x"], "..", { type: "text/plain" })], clips: [], mode: "agent", model: "" },
      ),
    ).rejects.toThrow("Couldn't attach ..");
  });

  it("lists saved paths under the text", () => {
    expect(withAttachedFiles("  hi ", [])).toBe("hi");
    expect(withAttachedFiles("", ["a", "b"])).toBe("Attached files:\n- a\n- b");
  });
});

describe("POST /chat/upload body", () => {
  it("carries chat_id when the chat is known (and only then)", () => {
    expect(uploadRequestBody("n.txt", "aGk=", "c1")).toEqual({
      filename: "n.txt",
      content_base64: "aGk=",
      subdir: "uploads",
      chat_id: "c1",
    });
    expect(uploadRequestBody("n.txt", "aGk=")).toEqual({
      filename: "n.txt",
      content_base64: "aGk=",
      subdir: "uploads",
    });
  });

  it("is what the HTTP client's uploadFile sends", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValue(new Response(JSON.stringify({ saved: ".codeagents/uploads/n.txt", bytes: 2 })));
    vi.stubGlobal("fetch", fetchMock);
    const api = createHttpSessionsApi("http://h/");
    await expect(api.uploadFile("c 1", "n.txt", "aGk=")).resolves.toBe(".codeagents/uploads/n.txt");
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(url).toBe("http://h/chat/upload");
    expect(JSON.parse(String(init.body))).toEqual({
      filename: "n.txt",
      content_base64: "aGk=",
      subdir: "uploads",
      chat_id: "c 1",
    });
    fetchMock.mockResolvedValueOnce(new Response(JSON.stringify({ saved: ".codeagents/uploads-123/n.txt" })));
    await expect(api.uploadFile("c 1", "n.txt", "aGk=", "uploads-123")).resolves.toBe(".codeagents/uploads-123/n.txt");
    expect(JSON.parse(fetchMock.mock.calls[1]![1].body)).toMatchObject({ chat_id: "c 1", subdir: "uploads-123" });
  });
});

it("queues the uploaded file path and voice recording in the original chat", async () => {
  const api = new MockSessionsApi();
  const project = await api.createProject("/work/fifo");
  const { id } = await api.createChat(project.id);
  const first = api.startRun(id, "one");
  const voice = new File([new Uint8Array(512)], "voice.webm", { type: "audio/webm" });
  const sent = await submitMessage({ api, createChat: vi.fn() }, {
    chatId: id, text: "two", whenBusy: "after", files: [notes()],
    clips: [{ file: voice, key: "clip", durationS: 1, recorded: true }], model: "m2", mode: "plan",
  });
  expect(sent.chatId).toBe(id);
  expect(sent.queuedRunId).toBeTruthy();
  expect(api.uploads[0]!.saved).toMatch(/^\.codeagents\/uploads-[\d-]+\/notes\.txt$/);
  await submitMessage({ api, createChat: vi.fn() }, {
    chatId: id, text: "three", whenBusy: "after", files: [notes()], clips: [], model: "", mode: "plan",
  });
  expect(api.uploads[1]!.saved).not.toBe(api.uploads[0]!.saved);
  expect((await api.loadChat(id)).messages).toHaveLength(1);
  api.endRun(id, "completed", "first answer");
  expect(await api.cancelRun(id, first)).toBe(false);
  const history = (await api.loadChat(id)).messages;
  expect(history.map((m) => m.role)).toEqual(["user", "assistant", "user"]);
  expect(history[2]?.content).toEqual([
    { type: "text", text: `two\n\nAttached files:\n- ${api.uploads[0]!.saved}` },
    expect.objectContaining({ type: "audio", name: "voice.webm" }),
  ]);
  expect(await api.cancelRun(id, sent.queuedRunId)).toBe(true);
});


it.each([
  ["agent", "minimal", "minimal"],
  ["agent", "full_access", "full_access"],
  ["agent", "default", "default"],
  ["plan", "full_access", undefined],
] as const)("submits and steers in %s with %s selected", async (mode, permissionLevel, sentLevel) => {
  const sendMessage = vi.fn().mockResolvedValue({ chat_id: "test", run_id: "next" });
  const api = { uploadFile: vi.fn(), uploadAttachment: vi.fn(), sendMessage };
  for (const whenBusy of [undefined, "interrupt", "after", "parallel"] as const) {
    await submitMessage({ api, createChat: vi.fn() }, {
      chatId: "test", text: "next", files: [], clips: [], model: "", mode, permissionLevel, whenBusy,
    });
    expect(sendMessage).toHaveBeenLastCalledWith("test", {
      text: "next",
      mode,
      ...(whenBusy ? { when_busy: whenBusy } : {}),
      ...(sentLevel ? { permission_level: sentLevel } : {}),
    });
  }
});
