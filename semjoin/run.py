"""Run matchers over tasks and record one result line per (task, matcher).

Output layout of a run directory:

    config.json     what was run (matchers, tasks, LLM, git commit, ...)
    code.diff       uncommitted changes to semjoin/ at the start, if any (git apply to reproduce)
    results.jsonl   metrics and cost per (task, matcher)
    errors.jsonl    false positive / false negative pairs per (task, matcher)
    status.json     progress: the (task, matcher) being run, counts, process id

Runs are restartable: with ``resume=True`` (``semjoin run --resume``) an
existing run directory is continued. Pairs already recorded without an error
are kept; a line cut off by a crash and pairs that raised are dropped and run
again. The same command starts a run and continues it, so a crashed, killed or
rebooted run loses at most the pair it was on. A resume must use the same
matchers, tasks and LLM settings, or it is refused.

If the LLM server stays unreachable (``LLMUnavailableError``), the run stops
instead of recording failed tasks, so a resume redoes them.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

from semjoin.core import JoinTask, RunContext
from semjoin.llm import LLMClient, LLMUnavailableError
from semjoin.matchers import build_matcher
from semjoin.metrics import hard_only, score

# config.json keys that must match for a resume; anything else (argv, timestamps) may differ.
RESUME_KEYS = ("matchers", "tasks", "llm", "llm_settings", "slice", "split", "datasets")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(
            ["git", *args], capture_output=True, text=True, encoding="utf-8", errors="replace", check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None


def code_diff() -> str:
    """Uncommitted changes to the package as a patch: tracked changes plus new files under semjoin/."""
    parts = [_git("diff", "HEAD", "--", "semjoin", "pyproject.toml") or ""]
    for path in (_git("ls-files", "--others", "--exclude-standard", "semjoin") or "").split():
        try:
            subprocess.run(
                ["git", "diff", "--no-index", "--", os.devnull, path],
                capture_output=True, text=True, encoding="utf-8", errors="replace", check=True,
            )
        except subprocess.CalledProcessError as e:  # exit 1 means "files differ", which is the point
            parts.append(e.stdout)
        except OSError:
            pass
    return "".join(parts)


def git_state(diff: str | None = None) -> dict[str, Any]:
    """Commit, and whether (and how) the package code differs from it."""
    commit = _git("rev-parse", "HEAD")
    diff = code_diff() if diff is None else diff
    return {
        "git_commit": commit.strip() if commit else None,
        "git_dirty": bool(diff) if commit else None,
        # Identifies the uncommitted code a run used (saved as code.diff); compared on resume.
        "git_diff_sha256": hashlib.sha256(diff.encode()).hexdigest() if diff else None,
    }


def _save_diff(out_dir: Path, diff: str, name: str) -> None:
    if diff:
        (out_dir / name).write_text(diff, encoding="utf-8")


def evaluate(task: JoinTask, matcher_spec: str, llm: LLMClient) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run one matcher on one task; return (result record, error record).

    An exception from the matcher is recorded in the result, except
    ``LLMUnavailableError``, which is raised so the run stops.
    """
    matcher = build_matcher(matcher_spec)
    ctx = RunContext(llm)
    error = None
    start = time.perf_counter()
    try:
        pred = set(matcher.match(task, ctx))
    except LLMUnavailableError:
        raise
    except Exception:
        pred = set()
        error = traceback.format_exc()
    runtime = time.perf_counter() - start
    ctx.finish()

    counts = score(pred, task.gold)
    hard = score(hard_only(pred), hard_only(task.gold))
    base = {
        "dataset": task.dataset,
        "task_id": task.task_id,
        "split": task.split,
        "mismatch_type": task.mismatch_type,
        "matcher": matcher_spec,
    }
    record = {
        **base,
        "n_left": len(task.left),
        "n_right": len(task.right),
        "n_gold": len(task.gold),
        "n_pred": len(pred),
        "tp": counts.tp,
        "fp": counts.fp,
        "fn": counts.fn,
        "precision": counts.precision,
        "recall": counts.recall,
        "f1": counts.f1,
        "hard_tp": hard.tp,
        "hard_fp": hard.fp,
        "hard_fn": hard.fn,
        "llm_calls": sum(ctx.llm_calls.values()),
        "prompt_tokens": sum(ctx.prompt_tokens.values()),
        "completion_tokens": sum(ctx.completion_tokens.values()),
        "runtime_s": runtime,
        "stage_seconds": dict(ctx.stage_seconds),
        "stage_llm_calls": dict(ctx.llm_calls),
        "counters": dict(ctx.counters),
        "annotations": ctx.annotations,
        "error": error,
        "finished_at": _now(),
    }
    errors = {
        **base,
        "false_positives": sorted(pred - task.gold),
        "false_negatives": sorted(task.gold - pred),
    }
    return record, errors


def _key(record: dict[str, Any]) -> tuple[str, str]:
    return f"{record['dataset']}/{record['task_id']}", record["matcher"]


def read_jsonl(path: Path) -> tuple[list[dict[str, Any]], int]:
    """Records of a JSONL file, and how many lines were unreadable (e.g. cut off by a crash)."""
    if not path.exists():
        return [], 0
    records, bad = [], 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            bad += 1
    return records, bad


def replace_with_retry(tmp: Path, path: Path, attempts: int = 8) -> None:
    """``os.replace``, retried: on Windows it fails with PermissionError while another
    process (antivirus, a file indexer, an editor) briefly has the target open."""
    for attempt in range(attempts):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.05 * 2**attempt)


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    replace_with_retry(tmp, path)


def recover(out_dir: Path) -> tuple[set[tuple[str, str]], dict[str, int]]:
    """Keep the pairs recorded completely and without an error; rewrite both files to just those.

    A pair counts as done only if both results.jsonl and errors.jsonl have it
    (a crash can fall between the two writes). Returns the done pairs and what
    was dropped.
    """
    results, bad_r = read_jsonl(out_dir / "results.jsonl")
    errors, bad_e = read_jsonl(out_dir / "errors.jsonl")
    ok = {_key(r): r for r in results if r.get("error") is None}  # last one wins
    err_by_key = {_key(e): e for e in errors}
    done = set(ok) & set(err_by_key)
    keep_r = [ok[k] for k in ok if k in done]
    keep_e = [err_by_key[k] for k in ok if k in done]
    _write_jsonl(out_dir / "results.jsonl", keep_r)
    _write_jsonl(out_dir / "errors.jsonl", keep_e)
    dropped = {
        "unreadable_lines": bad_r + bad_e,
        "failed": sum(r.get("error") is not None for r in results),
        "duplicates": len(results) - len({_key(r) for r in results}),
        "incomplete": len(set(ok) - done),
    }
    return done, dropped


def _check_resumable(old: dict[str, Any], new: dict[str, Any]) -> None:
    diffs = [k for k in RESUME_KEYS if old.get(k) != new.get(k)]
    if diffs:
        raise ValueError(
            f"cannot resume: {', '.join(diffs)} differ from the run's config.json; "
            "use the same command, or a new --out"
        )


@contextmanager
def keep_awake() -> Iterator[None]:
    """On Windows, keep the machine from idle sleep while a run is going."""
    if sys.platform != "win32":
        yield
        return
    import ctypes

    es_continuous, es_system_required = 0x80000000, 0x00000001
    kernel32 = ctypes.windll.kernel32
    kernel32.SetThreadExecutionState(es_continuous | es_system_required)
    try:
        yield
    finally:
        kernel32.SetThreadExecutionState(es_continuous)


class _Status:
    """Writes status.json: what the run is doing now, for `semjoin status`."""

    def __init__(self, out_dir: Path, total: int, done: int):
        self.path = out_dir / "status.json"
        self.state: dict[str, Any] = {
            "pid": os.getpid(),
            "state": "running",
            "session_started_at": _now(),
            "total": total,
            "done": done,
            "done_at_session_start": done,
            "current": None,
            "current_started_at": None,
            "updated_at": _now(),
        }
        self._write()

    def _write(self) -> None:
        # Best effort: status.json is for monitoring and must never stop a run.
        tmp = self.path.with_suffix(".json.tmp")
        try:
            tmp.write_text(json.dumps(self.state, indent=1) + "\n", encoding="utf-8")
            replace_with_retry(tmp, self.path, attempts=5)
        except OSError as e:
            print(f"warning: could not update {self.path.name} ({e!r}); the run goes on", file=sys.stderr)

    def update(self, **values: Any) -> None:
        self.state.update(values, updated_at=_now())
        self._write()


def run(
    tasks: list[JoinTask],
    matcher_specs: list[str],
    llm_factory: Callable[[], LLMClient],
    out_dir: Path,
    config: dict[str, Any] | None = None,
    resume: bool = False,
) -> Path:
    for spec in matcher_specs:
        build_matcher(spec)  # fail fast on a bad spec
    config = {**(config or {}), "matchers": matcher_specs, "tasks": [t.key for t in tasks]}
    config_path = out_dir / "config.json"
    done: set[tuple[str, str]] = set()
    if resume and config_path.exists():
        old = json.loads(config_path.read_text(encoding="utf-8"))
        _check_resumable(old, config)
        done, dropped = recover(out_dir)
        diff = code_diff()
        state = git_state(diff)
        resumes = old.setdefault("resumes", [])
        if (state["git_commit"], state["git_diff_sha256"]) != (old.get("git_commit"), old.get("git_diff_sha256")):
            _save_diff(out_dir, diff, f"code-resume{len(resumes) + 1}.diff")
            print("warning: the code differs from when this run started (see config.json 'resumes')", file=sys.stderr)
        resumes.append({"at": _now(), "kept": len(done), "dropped": dropped, **state})
        config_path.write_text(json.dumps(old, indent=1) + "\n", encoding="utf-8")
        print(f"resuming {out_dir}: {len(done)} done, dropped {dropped}", file=sys.stderr)
    else:
        out_dir.mkdir(parents=True, exist_ok=False)
        diff = code_diff()
        _save_diff(out_dir, diff, "code.diff")
        config_path.write_text(
            json.dumps(
                {**config, **git_state(diff), "python": platform.python_version(), "started_at": _now()},
                indent=1,
            )
            + "\n",
            encoding="utf-8",
        )

    todo = [(task, spec) for task in tasks for spec in matcher_specs if (task.key, spec) not in done]
    total = len(tasks) * len(matcher_specs)
    status = _Status(out_dir, total, total - len(todo))
    llm = llm_factory()
    n = total - len(todo)
    try:
        with keep_awake(), (out_dir / "results.jsonl").open("a", encoding="utf-8") as rf, (
            out_dir / "errors.jsonl"
        ).open("a", encoding="utf-8") as ef:
            for task, spec in todo:
                status.update(current={"task": task.key, "matcher": spec}, current_started_at=_now())
                record, errors = evaluate(task, spec, llm)
                rf.write(json.dumps(record) + "\n")
                ef.write(json.dumps(errors) + "\n")
                rf.flush()
                ef.flush()
                n += 1
                status.update(done=n, current=None, current_started_at=None)
                health = "".join(f" {k}={v}" for k, v in record["counters"].items() if v)
                status_text = "ERROR" if record["error"] else f"F1={record['f1']:.3f}"
                print(f"[{n}/{total}] {task.key} {spec}: {status_text}{health}", file=sys.stderr)
    except BaseException as e:
        status.update(state="stopped", stopped_because=repr(e))
        raise
    status.update(state="finished", finished_at=_now())
    return out_dir
