# Underwriting pipeline

A four-agent insurance underwriting pipeline for personal auto, built as a course assignment. An application passes through intake, enrichment, risk scoring and recommendation. Each agent is a plain Python function that makes one model call through Microsoft Foundry and hands its output on through a shared case record. The result is approve, deny or refer to a human underwriter.

Every model call is written to `traces/<case_id>.jsonl` with its tokens, cost and latency. A stage that fails three times is escalated (six times when the optional fallback model is on): the case is referred to a human and no risk score is invented. A request the host rejects, such as one with a bad key, is escalated without another attempt.

The recommendation agent's answer is a recommendation. Code rules in `src/underwriting/decision.py` decide whether it stands, and they can only move it to refer: an approve needs a risk score under 40, no missing fields, no data gaps, a record from every enrichment provider and no stage answered by the fallback model, and a deny needs a score of at least 60 and no missing fields. The table and the reasons are in `docs/DESIGN.md`.

The agents reach the model through a small port, `ModelClient` in `src/underwriting/llm.py`: one `complete` call that returns the text, the token counts and the model name, or raises `ModelTimeout`, `ModelUnavailable` or `ModelRejected`. `FoundryAdapter` in `src/underwriting/foundry.py` implements it and is the only module that imports the `anthropic` SDK. `OpenAICompatAdapter` in `src/underwriting/openai_compat.py` implements it for the optional fallback model and is the only module that imports the `openai` SDK. The tests pass a fake that implements the same port.

The state design is in `docs/DESIGN.md`, the project plan in `docs/PLAN.md`, and the cost analysis of the three sample cases in `docs/COST_ANALYSIS.md`.

## Install

You need Python 3.11 or later.

```
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]" -c constraints.txt
cp .env.example .env
pre-commit install
```

`constraints.txt` pins every package to the versions CI tests. `pre-commit install` turns on the commit hooks in `.pre-commit-config.yaml`. The mypy and test style hooks run from `.venv/bin`, so create the virtual environment at `.venv` as shown.

Fill in the three Foundry values in `.env`: the resource name, the API key and the model deployment name. Live runs need them. The tests do not.

To confirm that Foundry answers, run one hello call:

```
python scripts/hello_foundry.py
```

## Run the checks

```
ruff check . && ruff format --check . && mypy && pyright
python scripts/check_tests.py      # test style check
pytest                             # fake model client, no network, no real keys
pytest --cov                       # the same, failing below 99% branch coverage
python scripts/mutation_check.py   # about 36 s; needs no uncommitted changes in src/
pytest -m slow                     # real Foundry calls; local only, costs tokens
```

CI runs on Python 3.11 and 3.12: lint, format check, mypy in strict mode and pyright over `src`, `tests` and `scripts`, the test style check, and the tests with the 99% branch-coverage floor. Every slow test skips there, because CI holds no key. A second job runs `scripts/mutation_check.py`, which breaks the source one known way at a time and fails if the fast tests miss a break.

## Run one case live

The three mock applications are `low-risk`, `high-risk` and `borderline`. They live in `src/underwriting/fixtures/applications.json` with their expected decisions.

```
python scripts/run_case.py --case low-risk
```

The script runs the four agents against Foundry, prints the trace, and ends with the status, the decision and the expected decision. The case record is saved to `cases/low-risk.json` and the trace to `traces/low-risk.jsonl`. The pipeline refuses to replace an existing case file unless the caller asks it to. The script asks, so a rerun replaces the case file, deletes the previous trace and prints `removed the previous trace`.

## Run one case with an injected timeout

```
python scripts/run_case.py --case low-risk --inject-timeout risk_scoring
```

Every model call from the named agent times out before it leaves the machine. The other agents run live and cost tokens. The agent name is one of `intake`, `enrichment`, `risk_scoring` or `recommendation`. The first line of the output says which path runs.

To show retry and escalation, leave `UNDERWRITING_FALLBACK` unset or set it to `0`, in the shell and in `.env`, which the script loads. The first line is `fallback: off`. The terminal shows three timed-out attempts, `llm_retry` log lines with waits of 1 s and 2 s, and a `case_escalated` log line. The run ends with `status=escalated decision=refer`, the `escalation` block and the `stage_status` of every stage.

With `UNDERWRITING_FALLBACK=1`, the first line is `fallback: on (<model>)`. The fallback model gets attempts 4 to 6, and when it answers, the later stages run live on Foundry. The run ends with `status=completed` and `fallback_stages=['risk_scoring']`. An approve may not rest on a fallback answer, so when the recommendation is approve, as it should be for `low-risk`, the decision is `refer` and `decision_overrides` says a fallback model answered. The stages that run on Foundry cost tokens; the default fallback model is free.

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

The first command makes risk scoring time out three times on Foundry. The fallback model then gets attempts 4 to 6. When it answers, the case carries on and the script prints `fallback_stages=['risk_scoring']`. A rejected request, such as a bad Foundry key, never goes to the fallback model.

## Print the cost report

```
python scripts/cost_report.py                      # every trace in traces/
python scripts/cost_report.py docs/sample_traces   # the three committed sample traces
```

The report prints tokens, cost and latency per agent and per case next to the budget from `docs/DESIGN.md`. A value over budget is marked with `!`. Prices come from `src/underwriting/costs.py`.
