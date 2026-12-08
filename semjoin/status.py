"""`semjoin status <run_dir>`: is a run going, how far along, and is it healthy?

Checks, each reported as OK, WARN or FAIL:

* process: the run's process is alive while status.json says "running"
  (FAIL if it died: rerun the same command with --resume).
* progress: pairs done of total, rate and a rough ETA from this session.
* stall: the current (task, matcher) has run longer than ``stall_minutes``.
* errors: pairs that raised (a resume runs them again).
* LLM replies: share of calls whose reply had no JSON object
  (``llm_bad_replies``) and calls that filled the context window
  (``llm_context_full``).
* Ollama: the server answers and the model is loaded, and how much of it is
  on the GPU.

Exit code: 0 all OK, 1 a warning, 2 a failure; for scripts and monitors.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any

from semjoin.run import read_jsonl

OK, WARN, FAIL = "OK", "WARN", "FAIL"
BAD_REPLY_WARN = 0.05


def pid_alive(pid: int) -> bool:
    if sys.platform == "win32":
        # os.kill(pid, 0) would terminate the process on Windows; ask the kernel instead.
        import ctypes

        process_query_limited_information, still_active = 0x1000, 259
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(process_query_limited_information, False, pid)
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            return bool(kernel32.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == still_active
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _age_minutes(stamp: str | None, now: datetime) -> float | None:
    if not stamp:
        return None
    return (now - datetime.fromisoformat(stamp)).total_seconds() / 60


def _fmt_minutes(m: float) -> str:
    return f"{m:.0f} min" if m < 90 else f"{m / 60:.1f} h"


def ollama_check(settings: dict[str, Any]) -> tuple[str, str]:
    url, model = settings.get("url"), settings.get("model")
    try:
        with urllib.request.urlopen(f"{url}/api/ps", timeout=5) as r:
            loaded = json.load(r).get("models", [])
    except (OSError, ValueError) as e:
        return FAIL, f"Ollama at {url} does not answer ({e!r})"
    for m in loaded:
        if m.get("name") == model or m.get("model") == model:
            size, vram = m.get("size") or 0, m.get("size_vram") or 0
            share = f", {vram / size:.0%} on GPU" if size else ""
            return OK, f"Ollama answers; {model} loaded{share}"
    names = ", ".join(m.get("name", "?") for m in loaded) or "none"
    return WARN, f"Ollama answers but {model} is not loaded (loaded: {names}); normal between calls or at start"


def check(run_dir: Path, stall_minutes: float = 20.0) -> tuple[list[tuple[str, str]], list[str]]:
    """(checks as (level, message), extra report lines)."""
    now = datetime.now(timezone.utc)
    checks: list[tuple[str, str]] = []
    lines: list[str] = []
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    status_path = run_dir / "status.json"
    status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}
    records, bad_lines = read_jsonl(run_dir / "results.jsonl")
    total = len(config["tasks"]) * len(config["matchers"])

    state = status.get("state", "unknown")
    pid = status.get("pid")
    alive = pid_alive(pid) if pid else False
    if state == "running" and not alive:
        checks.append((FAIL, f"process {pid} is gone but the run was not finished: rerun the same command with --resume"))
    elif state == "running":
        checks.append((OK, f"process {pid} running"))
    elif state == "stopped":
        checks.append((FAIL, f"run stopped: {status.get('stopped_because')}; rerun the same command with --resume"))
    elif state == "finished":
        checks.append((OK, f"finished at {status.get('finished_at')}"))
    else:
        checks.append((WARN, "no status.json (run started by an older version?)"))

    done = len(records)
    rate_text = ""
    session_done = done - status.get("done_at_session_start", done)
    elapsed = _age_minutes(status.get("session_started_at"), now)
    if state == "running" and elapsed and session_done > 0:
        per_pair = elapsed / session_done
        rate_text = f"; {per_pair:.1f} min per pair this session, ETA ~{_fmt_minutes(per_pair * (total - done))} (rough: pairs differ a lot)"
    checks.append((OK, f"progress {done}/{total} pairs ({done / total:.0%}){rate_text}"))

    current = status.get("current")
    running_for = _age_minutes(status.get("current_started_at"), now)
    if state == "running" and current and running_for is not None:
        level = WARN if running_for > stall_minutes else OK
        checks.append((level, f"now: {current['task']} {current['matcher']} for {_fmt_minutes(running_for)}"))

    if bad_lines:
        checks.append((WARN, f"{bad_lines} unreadable line(s) in results.jsonl (a crash; a resume drops them)"))
    failed = [r for r in records if r.get("error")]
    if failed:
        names = ", ".join(f"{r['task_id']}/{r['matcher']}" for r in failed[:5])
        checks.append((FAIL, f"{len(failed)} pair(s) raised an error ({names}...); see results.jsonl 'error'. A resume reruns them"))
    else:
        checks.append((OK, "no pair raised an error"))

    calls = sum(r.get("llm_calls", 0) for r in records)
    counters: dict[str, int] = defaultdict(int)
    for r in records:
        for k, v in (r.get("counters") or {}).items():
            counters[k] += v
    if config.get("llm") == "fake":
        checks.append((OK, f"{calls} LLM calls (fake LLM: replies are empty by design)"))
    elif calls:
        bad = counters.get("llm_bad_replies", 0)
        full = counters.get("llm_context_full", 0)
        checks.append((WARN if bad / calls > BAD_REPLY_WARN else OK, f"{bad}/{calls} LLM replies had no JSON object ({bad / calls:.1%})"))
        checks.append((WARN if full else OK, f"{full} LLM call(s) filled the context window"))
    if config.get("llm") == "ollama" and state == "running":
        checks.append(ollama_check(config.get("llm_settings") or {}))

    by_matcher: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_matcher[r["matcher"]].append(r)
    if by_matcher:
        lines.append("| matcher | pairs | mean F1 | LLM calls | bad replies |")
        lines.append("|---|---|---|---|---|")
        for m in config["matchers"]:
            rs = by_matcher.get(m, [])
            if rs:
                bad = sum((r.get("counters") or {}).get("llm_bad_replies", 0) for r in rs)
                lines.append(f"| {m} | {len(rs)} | {mean(r['f1'] for r in rs):.3f} | {sum(r['llm_calls'] for r in rs)} | {bad} |")
    return checks, lines


def status(run_dir: Path, stall_minutes: float = 20.0) -> tuple[str, int]:
    checks, lines = check(run_dir, stall_minutes)
    worst = 2 if any(l == FAIL for l, _ in checks) else 1 if any(l == WARN for l, _ in checks) else 0
    text = "\n".join(f"{level:4s}  {msg}" for level, msg in checks)
    if lines:
        text += "\n\n" + "\n".join(lines)
    return text, worst
