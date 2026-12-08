# semantic-joins

Evaluation harness for semantic join strategies: dataset loading, dev/test
splits, quality and cost metrics, and result summaries.

## Reproducing the results

The full results come from four runs, all using `qwen3.6:35b-a3b` with
thinking off, served locally by Ollama (default `http://localhost:11434`).
Run these commands from the repo root in bash (Git Bash on Windows).

```sh
# 1. Environment, model and data
uv sync --extra dev --extra plot
ollama pull qwen3.6:35b-a3b
uv run semjoin download-autofj      # data/wikidata and data/nyc are committed
uv run semjoin download-autojoin
uv run semjoin build-mapping
uv run semjoin validate --strict    # splits.json is committed; do not re-split
uv run pytest

# 2. Runs (times on one RTX 5080)
scripts/e1_dev.sh                                                 # dev, all matchers     -> runs/e1-dev          (~4 h)
OUT=runs/h1-dev MATCHERS="hybrid;cascade" scripts/e1_dev.sh       # dev, hybrid           -> runs/h1-dev          (~35 min)
SPLIT=test OUT=runs/e4-test scripts/e1_dev.sh                     # test, all matchers    -> runs/e4-test         (~14 h)
SPLIT=test OUT=runs/e5-hybrid-test MATCHERS="hybrid" scripts/e1_dev.sh  # test, hybrid    -> runs/e5-hybrid-test  (~1 h)

# 3. Result tables (Markdown) and the cost-quality figure
uv run python scripts/report_numbers.py runs/e4-test runs/e5-hybrid-test --fig runs/cost_quality_test.png
uv run python scripts/report_numbers.py runs/e1-dev runs/h1-dev
```

- **Restarting:** each run can be restarted. If a run stops (crash, Ctrl-C,
  reboot), rerun the same command: it redoes only the missing or failed
  (task, matcher) pairs. It also restarts itself if Ollama goes away.
- **Checking progress:** `uv run semjoin status runs/<name>` shows progress
  and health checks at any time. The full log is in `runs/<name>.log`.
- **Outputs:** each run writes `summary.md`, `routing.md` and `tune.md` to its
  folder (see [Running](#running)).
- **Expected variation:** the LLM is not fully deterministic even at
  temperature 0, so expect per-task F1 differences of about 0.001 on
  average.
- **Code version:** `runs/` is gitignored. Each run's `config.json` records
  the git commit, and `code.diff` holds any uncommitted changes it ran with.

## Setup

```sh
uv sync --extra dev --extra plot      # or: pip install -e '.[dev,plot]'
```

## Data

```sh
semjoin download-autofj   # 50 Auto-FuzzyJoin tasks -> data/autofj/
semjoin download-autojoin # 31 real web-table tasks -> data/autojoin/ (held out: test only)
semjoin build-mapping     # ISO-based code/alias/typo/reorder/acronym and mixed-type tasks -> data/mapping/
semjoin split             # assign new tasks to dev/test in splits.json (commit it)
semjoin validate          # optional: check tasks and per-type split coverage
```

`data/wikidata/` (22 real code/alias/acronym/reorder tables) is committed,
because Wikidata changes over time; `download-wikidata` and `build-wikidata`
are only for updating it. Likewise `data/nyc/` (6 real NYC Open Data joins,
held out: test only) is committed; `download-nyc` re-queries it. Freyja tasks are labeled by hand in `data/freyja/`;
`download-freyja` fetches the FREYJA lake and ranks column pairs worth
labeling. See [docs/data-format.md](docs/data-format.md) for the format and
for each dataset.
`splits.json` is append-only: rerunning `split` only assigns tasks that are
not in it yet, stratified by dataset and mismatch type.

## Checking the setup (E0)

Before a full run, check the environment, data and LLM end to end:

```sh
pytest                                       # all tests pass
semjoin validate --strict                    # data present, splits complete (known warnings: few distractors, small tasks)
STRATS="acronym:residual=true;llm_gen:residual=true;transform:residual=true;autofj:residual=true;llm"
semjoin run --split dev --out runs/e0-fake-dev --matchers "exact;normalized;fuzzy;router;cascade;$STRATS"
semjoin summarize runs/e0-fake-dev --router router --strategies "$STRATS" && semjoin tune runs/e0-fake-dev
semjoin run --split dev --max-tasks-per-type 1 --max-right 40 --llm ollama --ollama-model <model> \
    --ollama-think off --out runs/e0-smoke --matchers "normalized;router;cascade;$STRATS"
```

The fake-LLM run checks the pipeline (0 errors expected; LLM strategies find
nothing). The small real-LLM run checks prompts, parsing and cost accounting
before the hours-long full runs.

## Running

```sh
semjoin run --split dev --matchers "exact;normalized;fuzzy:threshold=0.7"
semjoin run --split test --datasets autofj --matchers "fuzzy" --llm ollama \
    --ollama-model qwen2.5:7b --ollama-url http://gpu-box:11434
semjoin summarize runs/<id>
semjoin summarize runs/<id> --router router --strategies "..."   # see Routing below
```

`--matchers` takes specs separated by `;`; arguments after `:` are passed to
the matcher's constructor. `--llm fake` (the default) uses an offline stub.
With `--llm ollama`, the context window defaults to 16384 tokens
(`SEMJOIN_OLLAMA_NUM_CTX`), and a warning is printed if a prompt and reply
fill it. For thinking models such as Qwen3, pass `--ollama-think off`
(or `SEMJOIN_OLLAMA_THINK=off`): with thinking on, one batch can take minutes
and over 10k completion tokens, all counted as cost. `config.json` records the
resolved model, URL, context size and thinking setting.
`--max-tasks-per-type N` and `--max-right N` run a small, fixed slice (at most
N tasks per dataset and mismatch type, N right values per task) for a quick
check before a full run.

Each run writes `runs/<timestamp>/`:

| file | contents |
|---|---|
| `config.json` | matchers, task list, LLM settings, git commit |
| `results.jsonl` | per (task, matcher): P/R/F1, hard-pair counts, LLM calls, tokens, runtime per stage, annotations |
| `errors.jsonl` | per (task, matcher): false positive and false negative pairs |
| `summary.md`, `summary.csv` | per (matcher, dataset): micro P/R/F1, macro F1, hard F1, LLM calls, tokens, runtime |
| `by_type.csv` | the same, per mismatch type |
| `routing.md` | with `--router`: routing accuracy and F1 regret vs. the best strategy per task |
| `routing.csv` | with `--router`: the same per-task rows plus the router's profile statistics |
| `cost_quality.png` | micro F1 vs. LLM calls per matcher |

**Hard F1** counts only pairs whose values differ after normalization, i.e.
the pairs a normalized equi-join cannot find.

## Matchers

Baselines: `exact`, `normalized`, `fuzzy`. Strategies: `autofj`, `transform`,
`acronym`, `llm_gen`, `llm`, `cascade`. Each strategy runs a normalized join, then
its own method, then (with `residual=true`) an LLM pass on what's left; see `semjoin/matchers/`.
`router` profiles each column pair and runs one of these strategies; see [Routing](#routing).
`hybrid` runs every cheap strategy as `cascade` does, then profiles what is left and
routes only the LLM step: none (nothing left, or at least `skip_coverage`=0.95 of the
right values matched), the residual pass, or for code-like columns `code_step`
(`llm`, the default, or `llm_gen`); see `semjoin/matchers/hybrid.py`.

Examples:
```sh
semjoin run --split dev --matchers "autofj"
semjoin run --split dev --matchers "acronym:residual=true"
semjoin run --split dev --matchers "cascade"
```
or string them together:
```sh
semjoin run --split dev --matchers "autofj;acronym:residual=true;cascade"
```

## Routing

`router` follows the proposal pipeline: a normalized join; a cheap profile of
the right values it left unmatched (no LLM; a sample of at most `sample=100`
of them against the whole left column); one strategy chosen by rules; then the
residual LLM pass. The first rule that passes wins:

| rule | test on the profile (default) | strategy |
|---|---|---|
| `acronym` | `acronym_rate >= acronym_min` (0.5) | `acronym` |
| `code` | shorter side: mean length `<= code_len` (4) and shape uniformity `>= code_uniformity` (0.8) | `llm_gen` |
| `reorder` | `token_set_equal >= reorder_min` (0.25) | `transform` |
| `typo` | `qgram_cos >= typo_cos` (0.5) | `autofj` |
| `fallback` | none of the above | `fallback` (`llm`) |

The statistics are defined in `semjoin/matchers/profiling.py`. Thresholds are
matcher arguments, e.g. `router:typo_cos=0.45,code_len=3`; tune them on the dev
split only. `router:residual=false,fallback=autofj` never calls the LLM.

To evaluate it (RQ1, RQ2), run it in the same run as `cascade` and every
strategy it can choose, under the exact specs it records:

```sh
semjoin run --split dev --matchers "router;cascade;acronym:residual=true;llm_gen:residual=true;transform:residual=true;autofj:residual=true;llm"
semjoin summarize runs/<id> --router router --strategies "acronym:residual=true;llm_gen:residual=true;transform:residual=true;autofj:residual=true;llm"
```

`routing.md` lists, per task, the rule that fired, the chosen strategy and the
oracle (the strategies tied for the best F1), with routing accuracy, mean F1
regret, and the macro F1 of the router and of perfect routing. `routing.csv`
adds the profile, for tuning thresholds. The router returns exactly the pairs
its chosen strategy returns on its own, so its regret is zero whenever its
choice ties the best. With `--llm fake` the LLM strategies find nothing, so
the oracle is only meaningful with a real LLM.

`semjoin tune` scores other thresholds on such a run without re-running
anything: it re-routes each task from the profile the router recorded and
looks up the picked strategy's result, so a whole grid takes seconds.

```sh
semjoin tune runs/<id>                     # built-in grid of all five thresholds
semjoin tune runs/<id> --grid "typo_cos=0.4,0.5;reorder_min=0.1,0.25" --objective accuracy
```

It also prints reference rows: the router as run and with the current
defaults, every fixed strategy, perfect routing (the best any
one-strategy-per-task router can do) and `cascade`. Tune on dev, then
evaluate the chosen thresholds on test once.

## Adding a matcher

Implement `match(task, ctx) -> set[(left, right)]` and register it in
`semjoin/matchers/__init__.py`:

```python
class MyMatcher:
    def __init__(self, batch_size: int = 20):
        self.batch_size = batch_size

    def match(self, task, ctx):
        with ctx.stage("profile"):
            ...
        with ctx.stage("llm_residual"):
            reply = ctx.llm.complete(prompt)   # calls and tokens are counted
        ctx.annotate(strategy="fuzzy")         # a router records its choice here
        return pairs
```

Always call the LLM through `ctx.llm` so calls and tokens are recorded.
Stage times are exclusive, so nested stages are not double-counted.
