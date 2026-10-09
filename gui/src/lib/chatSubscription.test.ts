import { describe, expect, it } from "vitest";
import { followChat } from "./chatSubscription";
import { RunStore } from "./runStore";
import { MockSessionsApi } from "./sessionsMock";

/** Let pending promise chains (async generators, awaits) settle. */
async function flush(times = 20): Promise<void> {
  for (let i = 0; i < times; i += 1) await new Promise<void>((r) => setTimeout(r, 0));
}

async function setup() {
  const api = new MockSessionsApi();
  const project = await api.createProject("/tmp/toy-games");
  const chatA = await api.createChat(project.id, { title: "A" });
  const chatB = await api.createChat(project.id, { title: "B" });
  // Synchronous notifications: no requestAnimationFrame in node.
  const store = new RunStore((fn) => fn());
  return { api, store, chatA: chatA.id, chatB: chatB.id };
}

const noSleep = async () => undefined;

describe("followChat", () => {
  it("returns without reloading when nothing is running", async () => {
    const { api, store, chatA } = await setup();
    const ctrl = new AbortController();
    const idle: string[] = [];
    const result = await followChat({
      api,
      store,
      chatId: chatA,
      signal: ctrl.signal,
      sleep: noSleep,
      onIdle: (id) => idle.push(id),
    });
    expect(result).toBe("settled");
    expect(idle).toEqual([chatA]);
    expect(api.connectLog).toEqual([{ chatId: chatA, after: 0 }]);
    expect(store.getChat(chatA)).toBeNull(); // no reload needed
  });

  it("follows a run, reconnects with after=<lastSeq> after a drop, reloads on run_end", async () => {
    const { api, store, chatA } = await setup();
    api.startRun(chatA, "make snake");
    api.emit(chatA, { type: "delta", content: "Hel" });
    const ctrl = new AbortController();
    const delays: number[] = [];
    const settled: string[] = [];
    const done = followChat({
      api,
      store,
      chatId: chatA,
      signal: ctrl.signal,
      sleep: async (ms) => {
        delays.push(ms);
      },
      onSettled: (id) => settled.push(id),
    });
    await flush();
    expect(store.lastSeq(chatA)).toBe(2);
    expect(store.getConnection(chatA)).toBe("live");

    api.dropStreams(chatA);
    await flush();
    // Events emitted while disconnected are replayed after reconnecting.
    api.emit(chatA, { type: "delta", content: "lo" });
    await flush();
    expect(api.connectLog.map((c) => c.after)).toEqual([0, 2]);
    expect(delays).toEqual([250]);

    api.endRun(chatA, "completed", "Hello");
    expect(await done).toBe("settled");
    expect(settled).toEqual([chatA]);

    const run = store.getRun(chatA);
    expect(run.phase).toBe("ended");
    expect(run.settled).toBe(true);
    const live = run.items.find((i) => i.kind === "assistant-live");
    expect(live && live.kind === "assistant-live" ? live.content : "").toBe("Hello");
    // Persisted history was reloaded and now holds both turns.
    expect(store.getChat(chatA)?.messages.map((m) => m.role)).toEqual(["user", "assistant"]);
  });

  it("never applies an event twice (or loses one) across reconnect replays", async () => {
    const api = new MockSessionsApi({ replayOverlap: 2 });
    const project = await api.createProject("/tmp/p");
    const chatA = (await api.createChat(project.id)).id;
    const store = new RunStore((fn) => fn());
    api.startRun(chatA, "q");
    const ctrl = new AbortController();
    const done = followChat({ api, store, chatId: chatA, signal: ctrl.signal, sleep: noSleep });
    for (let i = 0; i < 6; i += 1) {
      api.emit(chatA, { type: "delta", content: String(i) });
      // Odd rounds drop the connection before the client read the event
      // (lost on the wire → must come back via replay); even rounds drop it
      // afterwards (the overlap replay re-sends it → must be ignored).
      if (i % 2 === 1) api.dropStreams(chatA);
      await flush(5);
      api.dropStreams(chatA);
      await flush(5);
    }
    api.endRun(chatA);
    await done;
    const live = store.getRun(chatA).items.find((i) => i.kind === "assistant-live");
    expect(live && live.kind === "assistant-live" ? live.content : "").toBe("012345");
  });

  it("keeps retrying failed connects with growing backoff", async () => {
    const { api, store, chatA } = await setup();
    api.startRun(chatA, "q");
    api.failNextConnects(3);
    const delays: number[] = [];
    const ctrl = new AbortController();
    const done = followChat({
      api,
      store,
      chatId: chatA,
      signal: ctrl.signal,
      sleep: async (ms) => {
        delays.push(ms);
      },
    });
    await flush();
    expect(delays).toEqual([250, 500, 1000]);
    expect(store.getRun(chatA).runId).not.toBeNull();
    api.endRun(chatA);
    expect(await done).toBe("settled");
  });

  it("gives up after maxAttempts", async () => {
    const { api, store, chatA } = await setup();
    api.failNextConnects(10);
    const ctrl = new AbortController();
    const result = await followChat({
      api,
      store,
      chatId: chatA,
      signal: ctrl.signal,
      sleep: noSleep,
      maxAttempts: 2,
    });
    expect(result).toBe("gave_up");
  });

  it("keys everything by chat: aborting A on switch never leaks into B", async () => {
    const { api, store, chatA, chatB } = await setup();
    api.startRun(chatA, "task A");
    const ctrlA = new AbortController();
    const followA = followChat({ api, store, chatId: chatA, signal: ctrlA.signal, sleep: noSleep });
    await flush();

    // The user switches to B: A's subscription is aborted, B's starts.
    ctrlA.abort();
    expect(await followA).toBe("aborted");
    api.emit(chatA, { type: "delta", content: "late output of A" });
    const ctrlB = new AbortController();
    const followB = followChat({ api, store, chatId: chatB, signal: ctrlB.signal, sleep: noSleep });
    await flush();
    expect(await followB).toBe("settled");

    expect(store.getRun(chatB).items).toEqual([]);
    expect(store.getRun(chatA).items).toEqual([]); // aborted: the late delta wasn't applied
    expect(store.lastSeq(chatA)).toBe(1);

    // Coming back to A resumes from A's cursor and catches up.
    const ctrlA2 = new AbortController();
    const followA2 = followChat({ api, store, chatId: chatA, signal: ctrlA2.signal, sleep: noSleep });
    await flush();
    expect(api.connectLog.filter((c) => c.chatId === chatA).map((c) => c.after)).toEqual([0, 1]);
    api.endRun(chatA);
    await followA2;
    const live = store.getRun(chatA).items.find((i) => i.kind === "assistant-live");
    expect(live && live.kind === "assistant-live" ? live.content : "").toBe("late output of A");
  });

  it("replays the current run for a window that opens mid-run", async () => {
    const { api, store, chatA } = await setup();
    api.startRun(chatA, "q");
    api.emit(chatA, { type: "tool_call_start", name: "write_file", index: 0 });
    api.emit(chatA, {
      type: "tool_pending",
      name: "write_file",
      arguments: "{}",
      decision_id: "d9",
    });
    const ctrl = new AbortController();
    void followChat({ api, store, chatId: chatA, signal: ctrl.signal, sleep: noSleep });
    await flush();
    const run = store.getRun(chatA);
    expect(run.userText).toBe("q");
    expect(run.items.find((i) => i.kind === "tool")).toMatchObject({ status: "pending", decisionId: "d9" });
    ctrl.abort();
  });
});

describe("RunStore", () => {
  it("ignores a chat snapshot older than the one already shown", () => {
    const store = new RunStore((fn) => fn());
    const t1 = store.beginLoad("c");
    const t2 = store.beginLoad("c");
    expect(store.setChat("c", { id: "c", messages: [], meta: { v: 2 } }, t2)).toBe(true);
    expect(store.setChat("c", { id: "c", messages: [], meta: { v: 1 } }, t1)).toBe(false);
    expect(store.getChat("c")?.meta.v).toBe(2);
  });

  it("resolves a pending decision optimistically for that chat only", () => {
    const store = new RunStore((fn) => fn());
    store.applyEvent("c", { type: "run_start", seq: 1, run_id: "r", user_text: "x" });
    store.applyEvent("c", {
      type: "tool_pending",
      seq: 2,
      run_id: "r",
      name: "shell",
      arguments: "{}",
      decision_id: "d",
    });
    store.resolvePending("other", "d", true);
    expect(store.getRun("c").items[0]).toMatchObject({ status: "pending" });
    store.resolvePending("c", "d", true);
    expect(store.getRun("c").items[0]).toMatchObject({ status: "running" });
  });

  it("coalesces notifications through the scheduler", () => {
    const queued: Array<() => void> = [];
    const store = new RunStore((fn) => queued.push(fn));
    let calls = 0;
    store.subscribe(() => {
      calls += 1;
    });
    store.applyEvent("c", { type: "run_start", seq: 1, run_id: "r" });
    store.applyEvent("c", { type: "delta", seq: 2, run_id: "r", content: "a" });
    store.applyEvent("c", { type: "delta", seq: 3, run_id: "r", content: "b" });
    expect(queued).toHaveLength(1);
    queued.shift()?.();
    expect(calls).toBe(1);
    expect(store.getVersion()).toBe(3);
  });
});
