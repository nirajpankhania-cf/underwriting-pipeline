# Underwriting pipeline

A four-agent insurance underwriting pipeline for personal auto, built as a course assignment. An application passes through intake, enrichment, risk scoring and recommendation. Each agent is a plain Python function that makes one model call through Microsoft Foundry and hands its output on through a shared case record. The result is approve, deny or refer to a human underwriter.

Every model call is written to `traces/<case_id>.jsonl` with its tokens, cost and latency. A stage that fails three times is escalated (six times when the optional fallback model is on): the case is referred to a human and no risk score is invented.

The agents reach the model through a small port, `ModelClient` in `src/underwriting/llm.py`: one `complete` call that returns the text, the token counts and the model name, or raises `ModelTimeout` or `ModelUnavailable`. `FoundryAdapter` in `src/underwriting/foundry.py` implements it and is the only module that imports the `anthropic` SDK. `OpenAICompatAdapter` in `src/underwriting/openai_compat.py` implements it for the optional fallback model and is the only module that imports the `openai` SDK. The tests pass a fake that implements the same port.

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

Every model call from the named agent times out before it leaves the machine. The other agents run live. With the fallback model off, the terminal shows three attempts with backoff, the escalation line, and a final status of `escalated` with the decision `refer`. The agent name is one of `intake`, `enrichment`, `risk_scoring` or `recommendation`.

## Turn on the fallback model

The fallback is off by default. When it is on, a stage whose three attempts fail gets three more on a second model before the case is referred to a human. The second model can be on any OpenAI-compatible host. The defaults use NVIDIA's Nemotron 3 Ultra on OpenRouter's free tier, which costs nothing. Create a key at https://openrouter.ai/keys and set these in `.env`:

```
UNDERWRITING_FALLBACK=1
FALLBACK_BASE_URL=https://openrouter.ai/api/v1
FALLBACK_API_KEY=<your OpenRouter key>
FALLBACK_MODEL=nvidia/nemotron-3-ultra-550b-a55b:free
```

`FALLBACK_BASE_URL` is the host's OpenAI-compatible endpoint, `FALLBACK_API_KEY` its key and `FALLBACK_MODEL` the model name. A model needs a price entry in `src/underwriting/costs.py` for its attempts to show a cost. Free models on OpenRouter have a daily request limit and can be withdrawn.

A local Ollama also works and needs no account: use `http://localhost:11434/v1`, any non-empty key, and the model name from `ollama list`. Its first call after an idle period can take about 30 seconds while the model loads, so that attempt may time out and the retry succeed.

```
python scripts/run_case.py --case low-risk --inject-timeout risk_scoring
pytest -m "slow and fallback"    # one intake call to the fallback model alone, no Foundry key needed
```

The first command makes risk scoring time out three times on Foundry. The fallback model then gets attempts 4 to 6. When it answers, the case carries on and the script prints `fallback_stages=['risk_scoring']`.

## Print the cost report

```
python scripts/cost_report.py                      # every trace in traces/
python scripts/cost_report.py docs/sample_traces   # the three committed sample traces
```

The report prints tokens, cost and latency per agent and per case next to the budget from `docs/DESIGN.md`. A value over budget is marked with `!`. Prices come from `src/underwriting/costs.py`.
