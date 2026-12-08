import json
from dataclasses import replace

import pytest

from semjoin.core import RunContext
from semjoin.llm import FakeLLM, LLMUnavailableError
from semjoin.matchers import MATCHERS
from semjoin.run import read_jsonl, run
from semjoin.status import status
from tests.test_run import TASK

TASKS = [replace(TASK, task_id=f"t{i}") for i in range(3)]
SPECS = ["exact", "normalized", "flaky"]


class FlakyMatcher:
    """Raises while ``fail`` is set: an error, or the LLM server going away."""

    fail: Exception | None = None

    def match(self, task, ctx: RunContext):
        ctx.llm.complete("x")
        if FlakyMatcher.fail is not None:
            raise FlakyMatcher.fail
        return {("Germany", "germany")}


@pytest.fixture(autouse=True)
def flaky(monkeypatch):
    monkeypatch.setitem(MATCHERS, "flaky", FlakyMatcher)
    FlakyMatcher.fail = None
    yield
    FlakyMatcher.fail = None


def keys(out):
    return [(r["task_id"], r["matcher"]) for r in read_jsonl(out / "results.jsonl")[0]]


def test_resume_finishes_a_crashed_run_without_redoing_work(tmp_path):
    out = tmp_path / "run"
    run(TASKS, SPECS, FakeLLM, out)
    first = read_jsonl(out / "results.jsonl")[0]
    # Simulate a crash after 4 pairs, mid-way through writing the 5th line.
    lines = (out / "results.jsonl").read_text(encoding="utf-8").splitlines(keepends=True)
    (out / "results.jsonl").write_text("".join(lines[:4]) + lines[4][:30], encoding="utf-8")
    err_lines = (out / "errors.jsonl").read_text(encoding="utf-8").splitlines(keepends=True)
    (out / "errors.jsonl").write_text("".join(err_lines[:3]), encoding="utf-8")  # 4th pair's errors line lost too

    run(TASKS, SPECS, FakeLLM, out, resume=True)
    after = read_jsonl(out / "results.jsonl")[0]
    assert sorted(keys(out)) == sorted((t.task_id, s) for t in TASKS for s in SPECS)
    assert len(read_jsonl(out / "errors.jsonl")[0]) == len(after) == 9
    # The 3 complete pairs were kept as they were, not run again.
    assert [r["finished_at"] for r in after[:3]] == [r["finished_at"] for r in first[:3]]
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert config["resumes"][0]["kept"] == 3
    assert config["resumes"][0]["dropped"]["unreadable_lines"] == 1
    assert json.loads((out / "status.json").read_text(encoding="utf-8"))["state"] == "finished"


def test_resume_reruns_failed_pairs(tmp_path):
    out = tmp_path / "run"
    FlakyMatcher.fail = RuntimeError("boom")
    run(TASKS, SPECS, FakeLLM, out)
    assert sum(r["error"] is not None for r in read_jsonl(out / "results.jsonl")[0]) == 3
    assert status(out)[1] == 2  # status reports the failures

    FlakyMatcher.fail = None
    run(TASKS, SPECS, FakeLLM, out, resume=True)
    records = read_jsonl(out / "results.jsonl")[0]
    assert len(records) == 9 and all(r["error"] is None for r in records)
    assert status(out)[1] == 0


def test_llm_outage_stops_the_run_and_resume_continues(tmp_path):
    out = tmp_path / "run"
    FlakyMatcher.fail = LLMUnavailableError("ollama down")
    with pytest.raises(LLMUnavailableError):
        run(TASKS, SPECS, FakeLLM, out)
    assert keys(out) == [("t0", "exact"), ("t0", "normalized")]  # stopped at the first LLM pair
    assert json.loads((out / "status.json").read_text(encoding="utf-8"))["state"] == "stopped"
    text, code = status(out)
    assert code == 2 and "--resume" in text

    FlakyMatcher.fail = None
    run(TASKS, SPECS, FakeLLM, out, resume=True)
    assert len(keys(out)) == 9


def test_resume_refuses_a_different_run(tmp_path):
    out = tmp_path / "run"
    run(TASKS, SPECS, FakeLLM, out)
    with pytest.raises(ValueError, match="matchers"):
        run(TASKS, SPECS[:2], FakeLLM, out, resume=True)
    with pytest.raises(FileExistsError):
        run(TASKS, SPECS, FakeLLM, out)  # without --resume a run never overwrites


def test_resume_starts_a_new_run(tmp_path):
    out = tmp_path / "run"
    run(TASKS, SPECS, FakeLLM, out, resume=True)
    assert len(keys(out)) == 9


def test_counters_recorded(tmp_path, monkeypatch):
    from semjoin.llm import LLMResponse

    class FullLLM(FakeLLM):
        def complete(self, prompt, *, system=None):
            return LLMResponse("not json", 10, 2, context_full=True)

    out = tmp_path / "run"
    run(TASKS[:1], ["llm"], FullLLM, out)
    rec = read_jsonl(out / "results.jsonl")[0][0]
    assert rec["counters"]["llm_context_full"] == rec["llm_calls"] >= 1
    assert rec["counters"]["llm_bad_replies"] == rec["llm_calls"]


def test_status_write_failure_does_not_stop_the_run(tmp_path, monkeypatch, capsys):
    import semjoin.run as run_mod

    real_replace = run_mod.os.replace

    def flaky_replace(src, dst):
        if str(dst).endswith("status.json"):
            raise PermissionError(13, "Access is denied")
        return real_replace(src, dst)

    monkeypatch.setattr(run_mod.os, "replace", flaky_replace)
    monkeypatch.setattr(run_mod.time, "sleep", lambda s: None)
    out = tmp_path / "run"
    run(TASKS, SPECS, FakeLLM, out)
    assert len(keys(out)) == 9
    assert "could not update status.json" in capsys.readouterr().err


def test_replace_retries_transient_permission_errors(tmp_path, monkeypatch):
    import semjoin.run as run_mod

    calls = {"n": 0}
    real_replace = run_mod.os.replace

    def flaky_twice(src, dst):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise PermissionError(13, "Access is denied")
        return real_replace(src, dst)

    monkeypatch.setattr(run_mod.os, "replace", flaky_twice)
    monkeypatch.setattr(run_mod.time, "sleep", lambda s: None)
    src, dst = tmp_path / "a", tmp_path / "b"
    src.write_text("x", encoding="utf-8")
    run_mod.replace_with_retry(src, dst)
    assert dst.read_text(encoding="utf-8") == "x" and calls["n"] == 3
