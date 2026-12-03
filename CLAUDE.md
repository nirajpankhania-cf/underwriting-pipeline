# Underwriting agents

Course assignment: a four-agent insurance underwriting pipeline (personal auto) in Python.
intake → enrichment → risk scoring → recommendation (approve / deny / refer to a human).

The full plan is in `docs/PLAN.md`. Read Part B sections 2, 3, 5, 6, 10 and 13 before starting any milestone.
The working method and per-milestone prompts are in `docs/WORKFLOW.md`.

## Current milestone

**Milestone 7 submission check passed on 2 December 2026; the staged build M0 to M7 is complete. Follow-up work (test quality and other improvements) continues on purpose-named branches.** (Update this line when a milestone is merged.)

Work on the current milestone only. Do not build ahead: the assignment is graded on a staged build,
and the git history is the evidence. If a task needs something from a later milestone, stop and say so.

## Commands

```
pip install -e ".[dev]"     # install
ruff check . && ruff format --check . && mypy && pyright
pytest                      # unit + pipeline tests, fake LLM, no network (this is what CI runs)
pytest -m slow              # real Foundry calls; local only, costs tokens
```

## Git rules

1. Before changing any file, run `git branch --show-current`. If it says `main`, stop and ask for a branch. Never commit to `main`.
2. One branch, one purpose. Branch names follow `docs/PLAN.md` section 10 (for example `m2-intake-agent`). If the task grows a second purpose, say so; it gets its own branch.
3. Commits are small and each leaves `pytest` passing. Message: `m<N>: <imperative summary>`, with a body explaining why when it is not obvious.
   Branches after Milestone 7 use their purpose as the prefix instead (`rename:`, `docs:`, `tests:`).
4. Stage files by name. Never `git add -A` or `git add .`. Show `git status` and `git diff --staged` before committing.
5. Never use `--no-verify`, never force-push, never amend or rebase commits that have been pushed.
6. Do not push, open pull requests, or merge. Niraj does those after reading the diff.
7. Never stage `.env`, `traces/`, `cases/`, `logs/`, or anything generated. The only traces committed are the three in `docs/sample_traces/`.
8. A bug fix comes with a test that failed before the fix.

## Code rules

1. **Fixed workflow.** Four plain Python functions called in order by an orchestrator. No agent framework, no dynamic routing.
2. **State.** One case record per application (Pydantic model, saved to `cases/<case_id>.json` after every stage). Only the orchestrator reads or writes it. Agents receive a typed input holding only the sections they may read and return a typed output. A section is written once.
3. **One door to the model.** Every model call goes through `call_llm` in `src/underwriting/llm.py`, which calls `client.complete` on the `ModelClient` port. Agents never import the SDK. The client is passed in as an argument so tests can pass a fake.
4. **Foundry.** `FoundryAdapter` in `src/underwriting/foundry.py` wraps `AnthropicFoundry(max_retries=0)` from the `anthropic` package and is the only module in `src/` or `scripts/` that imports it; a test enforces this. Model name comes from the `UNDERWRITING_MODEL` environment variable, never hard-coded. Set `max_tokens` and a timeout on every call.
5. **Validation gate.** Model output is parsed into a Pydantic model. Invalid output is a failed attempt, the same as a timeout.
6. **Tracing.** One JSONL entry per model attempt in `traces/<case_id>.jsonl` with: `trace_id, case_id, step, agent, timestamp, duration_ms, input, input_source, output, state_writes, tokens_used, input_tokens, output_tokens, cost_usd, attempt, status, error, model, prompt_version, source_ids, env`.
7. **Lineage.** Every enrichment item carries `source`, `record_id`, `fixture_version`, `as_of`.
8. **Logging.** `structlog` events with key-value fields; `case_id`, `trace_id`, `agent` bound via contextvars. Console renderer in a terminal, JSON otherwise. Never log full inputs or outputs (those belong in the trace).
9. **Failure (Milestone 6 only).** Retry up to 3 attempts with backoff (1 s, 2 s); with `UNDERWRITING_FALLBACK=1` a fallback model then gets 3 more (attempts 4 to 6, same backoff); then raise `AgentFailure`. The orchestrator catches it, records it on the case, and sets the decision to refer-to-human. Never crash, never invent a risk score, never emit approve/deny after an upstream failure. This last guardrail is code, not prompt.
10. **Tests.** Default tests use the fake client and make no network calls. Real-model tests are marked `slow` and `eval`, named `test_real_*`, and skip without a Foundry key (the fallback one, also marked `fallback`, without `FALLBACK_API_KEY`). Each agent has both. Assert on what must not happen as well as what must.
11. **Types.** All functions in `src/` are fully type-annotated; `mypy` must pass.
12. **Secrets and data.** Never read, print, log, or commit `.env`. All applicant data is synthetic.
13. **Small and readable.** This code will be screenshotted for a PDF. Keep files short, functions small, names plain. No speculative abstractions.
14. **Prompts.** Changing a prompt bumps that agent's `prompt_version`. Change one thing at a time.

## Layout

```
docs/DESIGN.md              state decision and budget (Milestone 1, written by Niraj)
docs/COST_ANALYSIS.md       Part 4 analysis from the three sample traces (Milestone 5)
src/underwriting/
  state.py  llm.py  foundry.py  openai_compat.py  tracing.py  logging_setup.py  pipeline.py
  decision.py                              code rules that can move a recommendation to refer
  cases.py  costs.py  cost_report.py   mock cases, prices and budget, report
  agents/{intake,enrichment,risk_scoring,recommendation}.py
  fixtures/                 enrichment.json, applications.json (3 mock cases, expected decisions)
tests/                      conftest.py (shared data, fakes, fixtures), one test file per agent,
                            test_pipeline.py, test_failure.py, test_fallback.py,
                            test_foundry.py, test_openai_compat.py
scripts/                    hello_foundry.py, run_case.py, cost_report.py, check_tests.py
docs/sample_traces/         the 3 committed traces
```

## Definition of done for any branch

`ruff check .`, `ruff format --check .`, `mypy` and `pytest` pass; new behaviour has a test; the trace and
logs show the new step; `docs/` updated if the design changed; when the branch completes a milestone,
the "Current milestone" line above is updated in the same pull request.
