import json
import re

import pytest

from semjoin.llm import FakeLLM
from semjoin.matchers.hybrid import HybridMatcher
from tests.test_matchers import CODES, COUNTRIES, oracle_residual, run, task
from tests.test_router import make_profile


def test_decide_rules_in_order():
    h = HybridMatcher()
    assert h.decide(make_profile(n_right=0), 0.5) == ("nothing_unmatched", "none")
    assert h.decide(make_profile(right_len=2.0, right_uniformity=1.0), 0.96) == ("covered", "none")
    assert h.decide(make_profile(right_len=2.0, right_uniformity=1.0), 0.5) == ("code", "llm")
    assert HybridMatcher(code_step="llm_gen").decide(make_profile(left_len=3.0, left_uniformity=0.9), 0.5) == ("code", "llm_gen")
    assert h.decide(make_profile(), 0.5) == ("default", "llm")
    with pytest.raises(ValueError):
        HybridMatcher(code_step="magic")


def test_codes_go_to_the_residual_pass_and_match_cascade():
    gold = {(l, r) for r, l in CODES.items()}
    t = task(COUNTRIES, list(CODES), gold)
    pairs, ctx = run("hybrid", t, FakeLLM(oracle_residual({r: l for l, r in gold})))
    assert pairs == gold
    assert (ctx.annotations["llm_rule"], ctx.annotations["llm_step"]) == ("code", "llm")
    assert ctx.annotations["coverage"] == 0.0
    cascade, _ = run("cascade", t, FakeLLM(oracle_residual({r: l for l, r in gold})))
    assert pairs == cascade


def test_code_step_llm_gen_generates_first():
    def respond(prompt):
        if "Rewrite each source value" in prompt:
            src = re.findall(r'^(\d+)\. "(.*)"$', prompt, re.M)
            return json.dumps({n: CODES.get(v) for n, v in src})
        return "{}"

    gold = {(l, r) for r, l in CODES.items()}
    pairs, ctx = run("hybrid:code_step=llm_gen", task(COUNTRIES, list(CODES), gold), FakeLLM(respond))
    assert pairs == gold
    assert ctx.annotations["llm_step"] == "llm_gen"
    assert ctx.llm_calls["llm_gen"] == 1 and "llm_residual" not in ctx.llm_calls  # nothing left for it


def test_skips_the_llm_when_cheap_steps_cover_enough():
    left = COUNTRIES
    right = ["germany", "FRANCE", "spain", "Italy", "norway", "Sweden ", "poland", "austria", "Atlantis"]
    gold = {(l, l.lower()) for l in COUNTRIES if l.lower() in right} | {("France", "FRANCE"), ("Italy", "Italy"), ("Sweden", "Sweden ")}
    gold = {(l, r) for l, r in gold if r in right}
    t = task(left, right, gold)
    pairs, ctx = run("hybrid:skip_coverage=0.85", t)
    assert ctx.annotations["llm_rule"] == "covered" and not ctx.llm_calls
    pairs, ctx = run("hybrid", t)  # 8/9 covered < 0.95: the LLM still sees "Atlantis"
    assert ctx.annotations["llm_step"] == "llm" and ctx.llm_calls["llm_residual"] == 1


def test_nothing_unmatched_needs_no_llm():
    t = task(["New York"], ["new york"], {("New York", "new york")})
    pairs, ctx = run("hybrid", t)
    assert pairs == t.gold and ctx.annotations["llm_rule"] == "nothing_unmatched" and not ctx.llm_calls
