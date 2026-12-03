# Underwriting pipeline

A four-agent insurance underwriting pipeline for personal auto, built as a course assignment. An application passes through intake, enrichment, risk scoring and recommendation. Each agent is a plain Python function that makes one model call through Microsoft Foundry and hands its output on through a shared case record. The result is approve, deny or refer to a human underwriter.

Every model call is written to `traces/<case_id>.jsonl` with its tokens, cost and latency. A stage that fails three times is escalated: the case is referred to a human and no risk score is invented.

The agents reach the model through a small port, `ModelClient` in `src/underwriting/llm.py`: one `complete` call that returns the text, the token counts and the model name, or raises `ModelTimeout` or `ModelUnavailable`. `FoundryAdapter` in `src/underwriting/foundry.py` implements it and is the only module that imports the `anthropic` SDK. The tests pass a fake that implements the same port.

The state design is in `docs/DESIGN.md`, the project plan in `docs/PLAN.md`, and the cost analysis of the three sample cases in `docs/COST_ANALYSIS.md`.

## Install

You need Python 3.11 or later.

```
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

Fill in the three values in `.env`: the Foundry resource name, the API key and the model deployment name. Live runs need them. The tests do not.

To confirm that Foundry answers, run one hello call:

```
python scripts/hello_foundry.py
```

## Run the checks

```
ruff check . && ruff format --check . && mypy && pyright
pytest            # fake model client, no network; this is what CI runs
pytest -m slow    # real Foundry calls; local only, costs tokens
```

## Run one case live

The three mock applications are `low-risk`, `high-risk` and `borderline`. They live in `src/underwriting/fixtures/applications.json` with their expected decisions.

```
python scripts/run_case.py --case low-risk
```

The script runs the four agents against Foundry, prints the trace, and ends with the status, the decision and the expected decision. The case record is saved to `cases/low-risk.json` and the trace to `traces/low-risk.jsonl`. A rerun deletes the previous trace first.

## Run one case with an injected timeout

```
python scripts/run_case.py --case low-risk --inject-timeout risk_scoring
```

Every model call from the named agent times out before it leaves the machine. The other agents run live. The terminal shows three attempts with backoff, the escalation line, and a final status of `escalated` with the decision `refer`. The agent name is one of `intake`, `enrichment`, `risk_scoring` or `recommendation`.

## Print the cost report

```
python scripts/cost_report.py                      # every trace in traces/
python scripts/cost_report.py docs/sample_traces   # the three committed sample traces
```

The report prints tokens, cost and latency per agent and per case next to the budget from `docs/DESIGN.md`. A value over budget is marked with `!`. Prices come from `src/underwriting/costs.py`.
