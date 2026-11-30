"""Token thresholds and compaction decisions for fitting a model request."""

from dataclasses import dataclass

from codeagents.core.conversation.summarisation import needs_summary

ELIDE_FRACTION = 0.75
TOOL_PROMPT_TARGET = 4_000
OTHER_PROMPT_TARGET = 6_000
START_PROMPT_TARGET = TOOL_PROMPT_TARGET + OTHER_PROMPT_TARGET


@dataclass(frozen=True)
class ContextFitPolicy:
    """Thresholds fixed for one fit attempt, applied to successive measurements."""

    budget: int
    rolling: bool
    target: int
    warm_limit: int
    elide_at: int
    tool_target: int
    other_target: int

    @classmethod
    def for_request(
        cls, budget: int, *, preserved: bool, continuing: bool, recovering: bool,
        has_hot_tail: bool, active_tool_tokens: int, required_tokens: int, last_estimate: int,
    ) -> "ContextFitPolicy":
        rolling = budget > 0 and not recovering and (
            preserved or (continuing and budget > START_PROMPT_TARGET)
        )
        warm_limit = 0
        if rolling:
            warm_limit = budget
        elif continuing and has_hot_tail:
            # Small windows reserve headroom for an incoming tool batch.
            warm_limit = int(budget * ELIDE_FRACTION)

        # The live tool batch may borrow room from the rest of the prompt.
        tool_target = max(TOOL_PROMPT_TARGET, active_tool_tokens)
        other_target = max(OTHER_PROMPT_TARGET, required_tokens)
        soft_target = max(START_PROMPT_TARGET, tool_target + other_target) if has_hot_tail else START_PROMPT_TARGET
        target = min(budget or soft_target, soft_target)
        if rolling:
            target = max(target, budget * 2 // 3)
        if recovering:
            target = min(target, last_estimate * 3 // 4)
        elide_at = min(target, int(budget * ELIDE_FRACTION)) if budget else target
        return cls(budget, rolling, target, warm_limit, budget if rolling else elide_at, tool_target, other_target)

    def over_share(self, tool_tokens: int, other_tokens: int) -> bool:
        return not self.rolling and (tool_tokens > self.tool_target or other_tokens > self.other_target)

    def needs_exact_count(self, estimate: int, *, first_fit: bool, recovering: bool) -> bool:
        return recovering or (first_fit and estimate > int(self.target * ELIDE_FRACTION))

    def exceeds_initial_target(self, estimate: int, *, over_share: bool) -> bool:
        return (
            self.target > 0 and estimate > self.warm_limit and self._over_elision_threshold(estimate, over_share)
        )

    def keeps_warm_prefix(self, estimate: int) -> bool:
        return 0 < estimate <= self.warm_limit

    def should_elide(self, estimate: int, *, over_share: bool) -> bool:
        return not self.keeps_warm_prefix(estimate) and self._over_elision_threshold(estimate, over_share)

    def _over_elision_threshold(self, estimate: int, over_share: bool) -> bool:
        return estimate > self.elide_at or over_share

    def needs_aux_summary(
        self, initial_estimate: int, *, starting: bool, recovering: bool,
        cancelled_run: bool, already_attempted: bool,
    ) -> bool:
        """Use the estimate from before tool output elision or summary reuse."""
        return starting and not (recovering or cancelled_run or already_attempted) and needs_summary(
            estimated_tokens=initial_estimate, ctx_window=self.budget,
        )

    def should_collapse(
        self, estimate: int, *, over_share: bool, keep_warm_prefix: bool, reused_summary: bool,
    ) -> bool:
        if self.rolling:
            return estimate > self.budget
        return needs_summary(estimated_tokens=estimate, ctx_window=self.budget) or (
            not keep_warm_prefix and not reused_summary and (estimate > self.target > 0 or over_share)
        )
