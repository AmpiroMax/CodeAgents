import { describe, expect, it, vi } from "vitest";
import { createBridge, hasNativeFeature, installBridge, type BridgeHost } from "./bridge";

function nativeHost(features?: string[]): BridgeHost & { posted: unknown[] } {
  const posted: unknown[] = [];
  const host: BridgeHost & { posted: unknown[] } = {
    posted,
    webkit: { messageHandlers: { codeagents: { postMessage: (m: unknown) => posted.push(m) } } },
  };
  if (features) host.__codeagentsNative = { features };
  return host;
}

describe("native bridge", () => {
  it("posts pickFolder with a request id and resolves with the native answer", async () => {
    const host = nativeHost(["pickFolder"]);
    const bridge = createBridge(host);
    const pending = bridge.pickFolder();
    expect(host.posted).toHaveLength(1);
    const msg = host.posted[0] as { type: string; requestId: string };
    expect(msg.type).toBe("pickFolder");
    expect(msg.requestId).toMatch(/^pick-/);
    expect(bridge.pendingCount()).toBe(1);
    bridge.resolve(msg.requestId, "/Users/me/Projects/game");
    await expect(pending).resolves.toBe("/Users/me/Projects/game");
    expect(bridge.pendingCount()).toBe(0);
  });

  it("resolves null when the user cancels the panel", async () => {
    const host = nativeHost();
    const bridge = createBridge(host);
    const pending = bridge.pickFolder();
    const { requestId } = host.posted[0] as { requestId: string };
    bridge.resolve(requestId, null);
    await expect(pending).resolves.toBeNull();
  });

  it("keeps concurrent requests apart and ignores unknown/duplicate answers", async () => {
    const host = nativeHost();
    const bridge = createBridge(host);
    const first = bridge.pickFolder();
    const second = bridge.pickFolder();
    const [a, b] = host.posted as Array<{ requestId: string }>;
    expect(a!.requestId).not.toBe(b!.requestId);
    bridge.resolve("nope", "/x");
    bridge.resolve(b!.requestId, "/second");
    bridge.resolve(a!.requestId, "/first");
    bridge.resolve(a!.requestId, "/again");
    await expect(first).resolves.toBe("/first");
    await expect(second).resolves.toBe("/second");
  });

  it("returns null immediately without a native host", async () => {
    const bridge = createBridge({});
    await expect(bridge.pickFolder()).resolves.toBeNull();
    expect(bridge.quit()).toBe(false);
  });

  it("honours the feature list injected by the launcher", () => {
    expect(hasNativeFeature({}, "pickFolder")).toBe(false);
    expect(hasNativeFeature(nativeHost(), "pickFolder")).toBe(true); // older launcher: assume yes
    expect(hasNativeFeature(nativeHost(["pickFolder"]), "pickFolder")).toBe(true);
    expect(hasNativeFeature(nativeHost(["quit"]), "pickFolder")).toBe(false);
  });

  it("quit posts the legacy {action: 'quit'} message", () => {
    const host = nativeHost();
    expect(createBridge(host).quit()).toBe(true);
    expect(host.posted).toEqual([{ action: "quit" }]);
  });

  it("installBridge exposes resolve on window.__codeagentsBridge", async () => {
    const host = nativeHost();
    const bridge = installBridge(host);
    expect(typeof host.__codeagentsBridge?.resolve).toBe("function");
    const pending = bridge.pickFolder();
    const { requestId } = host.posted[0] as { requestId: string };
    // This is exactly what the Swift side evaluates.
    host.__codeagentsBridge?.resolve(requestId, "/picked");
    await expect(pending).resolves.toBe("/picked");
    expect(installBridge(host)).toBe(bridge); // singleton
  });

  it("survives a throwing native handler", async () => {
    const host: BridgeHost = {
      webkit: {
        messageHandlers: {
          codeagents: {
            postMessage: vi.fn(() => {
              throw new Error("gone");
            }),
          },
        },
      },
    };
    const bridge = createBridge(host);
    await expect(bridge.pickFolder()).resolves.toBeNull();
    expect(bridge.pendingCount()).toBe(0);
  });
});
