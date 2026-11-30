import { useMemo, type UIEvent, type WheelEvent } from "react";

function atBottom(node: HTMLElement) {
  // scrollTop is fractional on Retina displays; layout dimensions are integers.
  return node.scrollHeight - node.clientHeight - node.scrollTop <= 1;
}

/** Each scroll surface follows its stream until the reader moves away. */
export function useScrollFollow() {
  return useMemo(() => {
    let following = true;
    let lastTop = 0;
    return {
      onWheel(event: WheelEvent<HTMLElement>) {
        if (event.deltaY < 0) following = false;
        if (event.deltaY > 0 && atBottom(event.currentTarget)) following = true;
      },
      onScroll(event: UIEvent<HTMLElement>) {
        const node = event.currentTarget;
        if (node.scrollTop < lastTop && !atBottom(node)) following = false;
        if (node.scrollTop > lastTop && atBottom(node)) following = true;
        lastTop = node.scrollTop;
      },
      update(node: HTMLElement) {
        if (!following) return;
        // A scrollbar or keyboard gesture can move the viewport before its
        // scroll event is delivered, in the same frame as a streamed token.
        if (node.scrollTop < lastTop && !atBottom(node)) following = false;
        if (following && !atBottom(node)) {
          node.scrollTop = node.scrollHeight;
          lastTop = node.scrollTop;
        }
      },
      pin(node: HTMLElement, top: number) {
        node.scrollTop = top;
        lastTop = node.scrollTop;
        following = atBottom(node);
      },
    };
  }, []);
}
