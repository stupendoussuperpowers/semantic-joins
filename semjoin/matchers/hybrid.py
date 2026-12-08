"""``hybrid``: every cheap strategy, then a routed LLM step.

The router (``router.py``) picks one strategy per column pair. On the dev split
that saved no LLM calls over ``cascade``: the cheap strategies cost seconds, so
running all of them leaves less for the LLM than running one. The only costly
decision is the LLM step, so the hybrid routes that instead:

1. normalize -> autofj -> transform -> acronym, as in ``cascade`` (no LLM);
2. ``profile`` the right values still unmatched (no LLM, sampled);
3. choose the LLM step; the first rule that passes wins:

   - ``nothing_unmatched``: no right value is left            -> none
   - ``covered``: the cheap steps matched at least
     ``skip_coverage`` of the right values; what is left is
     more likely to have no match, where the LLM adds false
     positives                                                  -> none
   - ``code``: the router's code rule (short, uniform side)    -> ``code_step``
     (``llm``, the default, or ``llm_gen``: generation, then
     the residual pass on what it leaves)
   - ``default``                                               -> llm (the residual pass)

With ``code_step=llm`` the hybrid differs from ``cascade`` only where it skips
the LLM. Thresholds come from the dev run ``runs/e1-dev``: there the LLM step
lost F1 only where the cheap steps had matched most values, and codes did
better with the residual pass (macro F1 0.78) than with ``llm_gen`` (0.65).
"""

from __future__ import annotations

from semjoin.core import JoinTask, Pair, RunContext
from semjoin.matchers.cascade import cheap_steps
from semjoin.matchers.llm_gen import LLMGenerateMatcher
from semjoin.matchers.llm_residual import add_residual
from semjoin.matchers.profiling import Profile, profile
from semjoin.matchers.router import is_code_like

LLM_STEPS = ("none", "llm", "llm_gen")


class HybridMatcher:
    def __init__(
        self,
        skip_coverage: float = 0.95,
        code_step: str = "llm",
        code_len: float = 4.0,
        code_uniformity: float = 0.8,
        sample: int = 100,
        seed: int = 0,
    ):
        if code_step not in LLM_STEPS:
            raise ValueError(f"code_step must be one of {LLM_STEPS}")
        self.skip_coverage = skip_coverage
        self.code_step = code_step
        self.code_len = code_len
        self.code_uniformity = code_uniformity
        self.sample = sample
        self.seed = seed

    def decide(self, p: Profile, coverage: float) -> tuple[str, str]:
        """(rule that fired, LLM step) for the profile of the unmatched right values."""
        if p.n_right == 0:
            return "nothing_unmatched", "none"
        if coverage >= self.skip_coverage:
            return "covered", "none"
        if is_code_like(p, self.code_len, self.code_uniformity):
            return "code", self.code_step
        return "default", "llm"

    def match(self, task: JoinTask, ctx: RunContext) -> set[Pair]:
        pairs, remaining, added = cheap_steps(task, ctx)
        coverage = 1 - len(remaining) / len(task.right) if task.right else 1.0
        with ctx.stage("profile"):
            prof = profile(task.left, remaining, sample=self.sample, seed=self.seed)
        rule, step = self.decide(prof, coverage)
        before = len(pairs)
        if step == "llm_gen":
            with ctx.stage("llm_gen"):
                pairs |= LLMGenerateMatcher().find_pairs(list(task.left), remaining, ctx, pairs)
        if step in ("llm", "llm_gen"):
            pairs = add_residual(task, ctx, pairs)
        added["llm"] = len(pairs) - before
        ctx.annotate(
            strategy="hybrid",
            llm_step=step,
            llm_rule=rule,
            coverage=round(coverage, 4),
            profile=prof.as_dict(),
            pairs_added=added,
        )
        return pairs
