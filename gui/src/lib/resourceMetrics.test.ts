import { afterEach, expect, it, vi } from "vitest";
import { mergeMetrics, subscribeMetrics, type MetricsSnapshot } from "./resourceMetrics";

afterEach(() => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

it("keeps live samples when delayed history and replay overlap", () => {
  const point = (t: number, cpu_percent = 0) => ({ t, cpu_percent }) as MetricsSnapshot;
  const live = [point(3, 99), point(4)];
  expect(mergeMetrics([point(1), point(2), point(3)], live, 3)).toEqual([point(2), ...live]);
  expect(mergeMetrics(live, [point(2)], 3)).toEqual([point(2), ...live]);
  expect(mergeMetrics(live, [point(5)], 2)).toEqual([point(4), point(5)]);
});

it("shares the connection, cancels backoff after the final unsubscribe, and supports reopening", async () => {
  vi.useFakeTimers();
  const fetch = vi.fn(async () => new Response('{"t":1}\n'));
  vi.stubGlobal("fetch", fetch);
  const listener = vi.fn();
  const closeA = subscribeMetrics("", listener);
  const closeB = subscribeMetrics("", listener);
  await vi.advanceTimersByTimeAsync(0);
  expect(fetch).toHaveBeenCalledTimes(1);
  expect(listener).toHaveBeenCalledTimes(2);
  closeA();
  closeA();
  await vi.advanceTimersByTimeAsync(500);
  expect(listener).toHaveBeenCalledTimes(3);
  closeB();
  await vi.advanceTimersByTimeAsync(5000);
  expect(fetch).toHaveBeenCalledTimes(2);
  const closeC = subscribeMetrics("", listener);
  await vi.advanceTimersByTimeAsync(0);
  expect(listener).toHaveBeenCalledTimes(4);
  closeC();
});
