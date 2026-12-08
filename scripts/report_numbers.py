"""Result tables and the cost-quality figure from run directories.

    python scripts/report_numbers.py runs/e4-test runs/e5-hybrid-test --fig runs/cost_quality_test.png
    python scripts/report_numbers.py runs/e1-dev runs/h1-dev

The first run must hold the router, cascade and every routing strategy; later
runs add matchers (e.g. hybrid) for the same tasks. Prints Markdown tables.
"""

from __future__ import annotations

import argparse
import copy
import sys
from collections import Counter, defaultdict
from math import comb
from pathlib import Path
from statistics import mean

from semjoin.metrics import Counts, micro
from semjoin.matchers.router import strategy_spec, strategy_specs
from semjoin.run import read_jsonl
from semjoin.tune import evaluate_settings

WITH = strategy_specs(True)    # strategies + residual LLM pass
WITHOUT = strategy_specs(False)
IN_DIST = {"autofj", "mapping", "wikidata"}
HELD_OUT = {"autojoin", "nyc"}
MAIN = ["router", "cascade", "hybrid", *WITH]


def load(runs: list[Path]) -> tuple[list[dict], dict[tuple, dict[str, dict]]]:
    records = []
    for i, run in enumerate(runs):
        recs, bad = read_jsonl(run / "results.jsonl")
        if bad:
            print(f"warning: {bad} unreadable lines in {run}")
        if i:  # later runs only add matchers the first one lacks
            have = {r["matcher"] for r in records}
            recs = [r for r in recs if r["matcher"] not in have]
        records += recs
    by_task: dict[tuple, dict[str, dict]] = defaultdict(dict)
    for r in records:
        by_task[(r["dataset"], r["task_id"])][r["matcher"]] = r
    return records, by_task


def chosen(v: dict[str, dict]) -> str:
    return strategy_spec(v["router"]["annotations"]["strategy"].split(":")[0])


def row(name: str, recs: list[dict]) -> str:
    c = micro(Counts(r["tp"], r["fp"], r["fn"]) for r in recs)
    return (
        f"| {name} | {mean(r['f1'] for r in recs):.3f} | {c.f1:.3f} | "
        f"{sum(r['llm_calls'] for r in recs)} | {sum(r['prompt_tokens'] + r['completion_tokens'] for r in recs) / 1e6:.2f} | "
        f"{sum(r['runtime_s'] for r in recs) / 3600:.2f} |"
    )


def overall(by_task, keys, title):
    print(f"\n### {title} ({len(keys)} tasks)\n")
    print("| matcher | macro F1 | micro F1 | LLM calls | tokens (M) | runtime (h) |")
    print("|---|---|---|---|---|---|")
    names = [m for m in MAIN + ["autofj", "fuzzy", "llm_gen", "transform", "acronym", "normalized", "exact"]
             if all(m in by_task[k] for k in keys)]
    perfect = [min((by_task[k][s] for s in WITH if by_task[k][s]["f1"] == max(by_task[k][t]["f1"] for t in WITH)),
                   key=lambda r: r["llm_calls"]) for k in keys]
    print(row("perfect routing", perfect))
    for m in names:
        print(row(m, [by_task[k][m] for k in keys]))


def by_dataset(by_task):
    print("\n### Macro F1 / LLM calls per dataset\n")
    names = [m for m in ["router", "cascade", "hybrid", "llm", "acronym:residual=true"] if all(m in v for v in by_task.values())]
    print("| dataset | tasks | " + " | ".join(names) + " | perfect routing |")
    print("|---|---|" + "---|" * (len(names) + 1))
    for ds in sorted({k[0] for k in by_task}):
        keys = [k for k in by_task if k[0] == ds]
        cells = [f"{mean(by_task[k][m]['f1'] for k in keys):.3f} / {sum(by_task[k][m]['llm_calls'] for k in keys)}" for m in names]
        perf = mean(max(by_task[k][s]["f1"] for s in WITH) for k in keys)
        print(f"| {ds} | {len(keys)} | " + " | ".join(cells) + f" | {perf:.3f} |")


def by_type(by_task):
    print("\n### Macro F1 per mismatch type\n")
    names = [m for m in ["router", "cascade", "hybrid", "llm", "acronym:residual=true", "autofj"] if all(m in v for v in by_task.values())]
    print("| type | tasks | " + " | ".join(names) + " |")
    print("|---|---|" + "---|" * len(names))
    types = Counter(v["router"]["mismatch_type"] for v in by_task.values())
    for t, n in sorted(types.items()):
        keys = [k for k, v in by_task.items() if v["router"]["mismatch_type"] == t]
        print(f"| {t} | {n} | " + " | ".join(f"{mean(by_task[k][m]['f1'] for k in keys):.3f}" for m in names) + " |")


def routing(records, by_task):
    print("\n### Routing (RQ1)\n")
    best = {k: max(v[s]["f1"] for s in WITH) for k, v in by_task.items()}
    print("| rule | tasks | picks the best strategy | mean regret |")
    print("|---|---|---|---|")
    for rule in ["acronym", "code", "reorder", "typo", "fallback"]:
        keys = [k for k, v in by_task.items() if v["router"]["annotations"]["route_rule"] == rule]
        if keys:
            acc = mean(by_task[k][chosen(by_task[k])]["f1"] == best[k] for k in keys)
            reg = mean(best[k] - by_task[k][chosen(by_task[k])]["f1"] for k in keys)
            print(f"| {rule} | {len(keys)} | {acc:.2f} | {reg:.3f} |")
    print("\nOracle winners with the residual pass (ties counted for each):",
          dict(Counter(s for k, v in by_task.items() for s in WITH if v[s]["f1"] == best[k])))
    print("Oracle winners without it:",
          dict(Counter(s for v in by_task.values() for s in WITHOUT if v[s]["f1"] == max(v[t]["f1"] for t in WITHOUT))))
    noise = [abs(v["router"]["f1"] - v[chosen(v)]["f1"]) for v in by_task.values()]
    print(f"Router vs. the same strategy run on its own: mean |dF1| {mean(noise):.4f}, max {max(noise):.3f}, "
          f"identical on {sum(d == 0 for d in noise)}/{len(noise)} tasks")

    for label, router, recs in [
        ("with the residual pass", "router", records),
        ("without it (replayed from the recorded profiles)", "router:residual=false",
         records + [dict(copy.deepcopy(r), matcher="router:residual=false") for r in records if r["matcher"] == "router"]),
    ]:
        out = evaluate_settings(recs, router=router, grid={})
        print(f"\nReference rows, {label}:\n")
        print("| config | routing accuracy | regret | macro F1 | micro F1 | LLM calls |")
        print("|---|---|---|---|---|---|")
        for r in out["reference"]:
            if r["config"].endswith("(as run)") and router != "router":
                continue  # the as-run router used the residual pass
            acc = "–" if r["accuracy"] is None else f"{r['accuracy']:.2f}"
            print(f"| {r['config']} | {acc} | {r['regret']:.3f} | {r['macro_f1']:.3f} | {r['micro_f1']:.3f} | {r['llm_calls']} |")


def paired(by_task, a, b, tol=0.01):
    if not all(a in v and b in v for v in by_task.values()):
        return
    d = [v[a]["f1"] - v[b]["f1"] for v in by_task.values()]
    wins, losses = sum(x > tol for x in d), sum(x < -tol for x in d)
    n, k = wins + losses, min(wins, losses)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0
    print(f"{a} vs {b}: mean dF1 {mean(d):+.4f}; wins {wins}, losses {losses}, ties {len(d) - n} (|dF1| <= {tol}); sign test p = {p:.2f}")


def worst(by_task, n=8):
    print("\n### Lowest router F1\n")
    print("| task | type | router F1 | P | R | best strategy F1 | chosen |")
    print("|---|---|---|---|---|---|---|")
    for k, v in sorted(by_task.items(), key=lambda kv: kv[1]["router"]["f1"])[:n]:
        r = v["router"]
        print(f"| {k[0]}/{k[1]} | {r['mismatch_type']} | {r['f1']:.3f} | {r['precision']:.2f} | {r['recall']:.2f} | "
              f"{max(v[s]['f1'] for s in WITH):.3f} | {chosen(v)} |")
    print("\n### Largest routing regret\n")
    print("| task | rule | chosen (F1) | best (F1) |")
    print("|---|---|---|---|")
    for k, v in sorted(by_task.items(), key=lambda kv: kv[1][chosen(kv[1])]["f1"] - max(kv[1][s]["f1"] for s in WITH))[:n]:
        b = max(WITH, key=lambda s: v[s]["f1"])
        print(f"| {k[0]}/{k[1]} | {v['router']['annotations']['route_rule']} | {chosen(v)} ({v[chosen(v)]['f1']:.3f}) | {b} ({v[b]['f1']:.3f}) |")


def figure(by_task, path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = list(by_task)
    pts = {}
    for m in ["router", "cascade", "hybrid", *WITH]:
        if all(m in by_task[k] for k in keys):
            pts[m] = (sum(by_task[k][m]["llm_calls"] for k in keys), mean(by_task[k][m]["f1"] for k in keys))
    perfect = [min((by_task[k][s] for s in WITH if by_task[k][s]["f1"] == max(by_task[k][t]["f1"] for t in WITH)),
                   key=lambda r: r["llm_calls"]) for k in keys]
    pts["perfect routing"] = (sum(r["llm_calls"] for r in perfect), mean(r["f1"] for r in perfect))

    # Three categorical slots (light reference palette) plus a neutral for the oracle.
    blue, orange, aqua, ink, muted = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
    group = {"router": ("router (ours)", blue), "cascade": ("all cheap steps, then LLM", aqua),
             "hybrid": ("all cheap steps, then LLM", aqua)}
    labels = {"acronym:residual=true": "acronym + LLM", "transform:residual=true": "transform + LLM",
              "autofj:residual=true": "autofj + LLM", "llm_gen:residual=true": "llm_gen + LLM", "llm": "LLM only"}
    offsets = {"router": (8, 6), "cascade": (-8, 8), "hybrid": (-8, -12), "perfect routing": (8, -3),
               "acronym:residual=true": (8, 2), "transform:residual=true": (8, -3), "autofj:residual=true": (8, -10),
               "llm": (8, -3), "llm_gen:residual=true": (-8, 8)}
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=160)
    seen = set()
    for m, (x, y) in pts.items():
        if m == "perfect routing":
            ax.scatter(x, y, s=70, facecolors="none", edgecolors=muted, linewidths=2, zorder=3,
                       label=None if "oracle" in seen else "perfect routing (oracle)")
            seen.add("oracle")
            text = "perfect routing"
        else:
            name, color = group.get(m, ("one strategy, then LLM", orange))
            ax.scatter(x, y, s=70, color=color, edgecolors="white", linewidths=2, zorder=3,
                       label=None if name in seen else name)
            seen.add(name)
            text = labels.get(m, m)
        dx, dy = offsets.get(m, (8, 0))
        ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8.5, color=ink,
                    ha="right" if dx < 0 else "left", va="center")
    ax.set_xlabel("LLM calls, all test tasks", color=ink)
    ax.set_ylabel("macro F1", color=ink)
    ax.set_xlim(0, max(x for x, _ in pts.values()) * 1.12)
    ys = [y for _, y in pts.values()]
    ax.set_ylim(min(ys) - 0.008, max(ys) + 0.008)
    ax.grid(color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=muted)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    print(f"\nwrote {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--fig", type=Path)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    records, by_task = load(args.runs)
    overall(by_task, list(by_task), "All tasks")
    held = [k for k in by_task if k[0] in HELD_OUT]
    if held:
        overall(by_task, [k for k in by_task if k[0] in IN_DIST], "In-distribution datasets")
        overall(by_task, held, "Held-out datasets")
    by_dataset(by_task)
    by_type(by_task)
    routing(records, by_task)
    print()
    for a, b in [("router", "cascade"), ("router", "llm"), ("hybrid", "cascade"), ("router", "acronym:residual=true")]:
        paired(by_task, a, b)
    worst(by_task)
    if args.fig:
        figure(by_task, args.fig)


if __name__ == "__main__":
    main()
