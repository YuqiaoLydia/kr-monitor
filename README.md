# kr-monitor

Code for *Token-Efficient and Progress-Aware Multi-Agent Knowledge Retrieval Systems*.

The K/R monitor is added to the centralized multi-agent scaffold of [agent-scaling](https://github.com/ybkim95/agent-scaling) (v2.1.3). It is implemented in
`agent_scaling/agents/multiagent_components/mas_subagent_kr.py`, which also holds the knowledge-update prompt and its parser. The call-free Join rule is in `mas_subagent_join.py`. Each configuration's settings and prompt files are in `run_conf/agent/`.

## Setup

Python 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --prerelease=allow
source .venv/bin/activate
cp .env.example .env    # OPENAI_API_KEY (agents), GEMINI_API_KEY (judge), TAVILY_API_KEY (FinanceAgent search)
```

**BrowseComp-Plus** uses the benchmark's BM25 index through Pyserini (a JDK is required):

```bash
uv pip install pyserini==1.6.0 transformers
huggingface-cli download Tevatron/browsecomp-plus-indexes --repo-type=dataset --include="bm25/*" --local-dir ./indexes
```

The index is read from `indexes/bm25`; set `BM25_INDEX_PATH` to use another location.

**FinanceAgent** is downloaded and converted by:

```bash
bash scripts/setup_finance_agent.sh
```

## Configurations

| Configuration in the paper | `agent=` | Benchmarks |
| --- | --- | --- |
| Baseline (no K/R) | `baseline` | FinanceAgent, BrowseComp-Plus |
| K/R + natural completion | `kr_natural` | FinanceAgent |
| K/R + R-stop | `kr_rstop` | FinanceAgent, BrowseComp-Plus |
| K/R + R-stop + K-veto | `kr_rstop_kveto` | FinanceAgent, BrowseComp-Plus |
| Fixed-4 | `fixed4` | FinanceAgent, BrowseComp-Plus |
| Fixed-4 + K/R | `fixed4_kr` | BrowseComp-Plus |
| K/R guidance only | `kr_guidance_only` | BrowseComp-Plus |
| Join-stop | `join_stop` | BrowseComp-Plus |

## Running

```bash
# BrowseComp-Plus (100 instances)
python scripts/run_experiment.py agent=kr_rstop dataset=browsecomp-plus

# FinanceAgent (50 instances)
python scripts/run_experiment.py agent=baseline dataset=finance-agent
python scripts/run_experiment.py agent=kr_rstop dataset=finance-agent agent.kr_monitor.break_on_loop_warning=true
```

The FinanceAgent runs of the three K/R configurations used
`agent.kr_monitor.break_on_loop_warning=true`.

Defaults are in `run_conf/run_exp.yaml`: agent model `openai/gpt-4o-mini`, temperature 0.0,no response cache.
The judge model (`gemini/gemini-2.5-flash`) is set in `run_conf/dataset/`.
Any value can be overridden on the command line, for example `llm.model=anthropic/claude-haiku-4-5-20251001` or `max_instances=5`.

Each run writes to `exp_outputs/<dataset>/<agent config>/<model>/<date>/<time>/`: the resolved configuration (`run_config.yaml`), `run.log`, `dataset_eval_metrics.json`, and `instance_runs/<id>/` with the answer and judge verdict (`instance_save.yaml`) and the sub-agent message streams (`multi_agent_output.yaml`).

## Per-instance results

`per-instance results/<benchmark>/<configuration>.csv` has one row per instance for every run reported in
the paper (correctness, rubric score or evidence recall, tokens); see `results/README.md`.

## License

MIT (see `LICENSE`). This repository contains code from
[agent-scaling](https://github.com/ybkim95/agent-scaling) v2.1.3, also MIT-licensed; its
license and copyright notice are in `LICENSE-agent-scaling`.
