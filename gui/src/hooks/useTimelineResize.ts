import { useLayoutEffect, useRef, type RefObject, type UIEvent, type WheelEvent } from "react";
import type { useScrollFollow } from "./useScrollFollow";

const SETTLE_MS = 120;
const MIN_HISTORICAL_ROWS = 60;
const LIVE_TAIL_ROWS = 8;
const HEAVY_ROWS = ".timeline-message-assistant:not(.live), .thinking-block, .tool-card-done, .tool-card-error";

type ViewportPosition = {
  width: number;
  height: number;
  bottom: boolean;
  row: Element | null;
  offset: number;
};

function timelinePosition(node: HTMLElement): ViewportPosition {
  const { clientWidth: width, clientHeight: height, scrollTop } = node;
  const bottom = node.scrollHeight - height - scrollTop <= 1;
  const rows = node.firstElementChild?.children;
  if (bottom || scrollTop <= 0 || !rows?.length) return { width, height, bottom, row: null, offset: 0 };

  // Find the first visible row without walking the entire mounted history.
  const top = node.getBoundingClientRect().top;
  let lo = 0;
  let hi = rows.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (rows[mid].getBoundingClientRect().bottom <= top) lo = mid + 1;
    else hi = mid;
  }
  const row = rows.item(lo);
  return { width, height, bottom, row, offset: (row?.getBoundingClientRect().top ?? top) - top };
}

function deferHistoricalWrapping(inner: HTMLElement): (() => void) | undefined {
  // The tail stays live, but completed rows from the same turn can still
  // make up most of a long history. Never defer in-flight or approval cards.
  const rows = Array.from(inner.children).slice(0, -LIVE_TAIL_ROWS).filter(
    (row): row is HTMLElement => row instanceof HTMLElement && row.matches(HEAVY_ROWS),
  );
  if (rows.length < MIN_HISTORICAL_ROWS) return;
  // Read every reservation before invalidating any row's style.
  const heights = rows.map((row) => {
    const style = getComputedStyle(row);
    return row.getBoundingClientRect().height
      - parseFloat(style.paddingTop) - parseFloat(style.paddingBottom)
      - parseFloat(style.borderTopWidth) - parseFloat(style.borderBottomWidth);
  });
  rows.forEach((row, index) => {
    row.style.containIntrinsicBlockSize = `auto ${Math.max(0, heights[index])}px`;
    row.style.contentVisibility = "auto";
  });
  return () => {
    for (const row of rows) {
      row.style.removeProperty("content-visibility");
      row.style.removeProperty("contain-intrinsic-block-size");
    }
  };
}

/** Defer old rows only during timeline width changes; settle before normal reading resumes. */
export function useTimelineResize(
  ref: RefObject<HTMLDivElement | null>,
  follow: ReturnType<typeof useScrollFollow>,
) {
  const capture = useRef<() => void>(() => {});
  const settle = useRef<() => void>(() => {});

  useLayoutEffect(() => {
    const node = ref.current;
    const inner = node?.firstElementChild;
    if (!node || !(inner instanceof HTMLElement)) return;
    const nativeAnchor = CSS.supports("overflow-anchor", "auto");
    const canDefer = CSS.supports("content-visibility", "auto") && CSS.supports("contain-intrinsic-block-size", "auto 1px");
    if (nativeAnchor && !canDefer) return;
    let position = timelinePosition(node);
    let contentWidth = inner.clientWidth;
    let scrollTop = node.scrollTop;
    let restore: (() => void) | undefined;
    let timer: number | undefined;

    const remember = () => {
      position = timelinePosition(node);
      scrollTop = node.scrollTop;
    };
    const restorePosition = (previous: ViewportPosition, manual: boolean) => {
      if (previous.bottom) {
        follow.pin(node, node.scrollHeight);
      } else if (manual && previous.row && node.contains(previous.row)) {
        const { top, height } = previous.row.getBoundingClientRect();
        const offset = Math.max(previous.offset, 1 - height);
        const target = node.scrollTop + top - node.getBoundingClientRect().top - offset;
        if (Math.abs(target - node.scrollTop) > 0.5) follow.pin(node, target);
      }
      remember();
    };
    const finish = () => {
      window.clearTimeout(timer);
      timer = undefined;
      if (!restore) return;
      const previous = timelinePosition(node);
      restore();
      restore = undefined;
      restorePosition(previous, true);
    };
    settle.current = finish;
    capture.current = () => {
      // Viewport clamping can deliver a scroll event before ResizeObserver.
      if (position.width !== node.clientWidth || position.height !== node.clientHeight) return;
      if (restore && Math.abs(scrollTop - node.scrollTop) > 1) finish();
      remember();
    };

    const observer = new ResizeObserver(() => {
      const width = inner.clientWidth;
      const rewrapped = width !== contentWidth;
      contentWidth = width;
      if (!rewrapped && position.width === node.clientWidth && position.height === node.clientHeight) return;
      if (canDefer && rewrapped && !restore) restore = deferHistoricalWrapping(inner);
      if (restore && rewrapped) {
        window.clearTimeout(timer);
        timer = window.setTimeout(finish, SETTLE_MS);
      }
      restorePosition(position, !nativeAnchor || !!restore);
    });
    observer.observe(node);
    if (canDefer) observer.observe(inner);
    return () => {
      observer.disconnect();
      window.clearTimeout(timer);
      restore?.();
      capture.current = () => {};
      settle.current = () => {};
    };
  }, [follow, ref]);

  return {
    onWheel(event: WheelEvent<HTMLElement>) {
      settle.current();
      follow.onWheel(event);
    },
    onScroll(event: UIEvent<HTMLElement>) {
      follow.onScroll(event);
      capture.current();
    },
  };
}
