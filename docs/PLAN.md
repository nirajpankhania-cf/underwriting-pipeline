# Multi-Agent Underwriting Pipeline: Project and Setup Plan

> This is the original plan, kept as history. The current rules are in `CLAUDE.md`, and later design
> changes are the dated revisions in `docs/DESIGN.md`.

Prepared 1 December 2026 for Niraj Pankhania.

## Summary

**What is being built.** A Python pipeline in which four LLM-backed agents (intake, enrichment, risk scoring, recommendation) process a mock insurance application in a fixed sequence and return approve, deny, or refer to a human underwriter. Every step is traced, every case has a measured cost and latency, and a simulated failure in one agent is retried and then escalated rather than crashing or producing a silent wrong answer.

**Rigor tier: Prototype.** This is one-week coursework run by one person on synthetic data. Process is kept light, but cost logging, structured traces, and a small fixed test set are still in, because the rubric grades them (tracing 15 points, cost analysis 12, failure handling 17) and they are far cheaper to build in from the second agent onward than to retrofit.

**Main risks.** (1) The pipeline's own LLM calls must reach Fable 5-1 through Microsoft Foundry, which is a separate setup from Claude Code's own Foundry connection. (2) pstack ports assign work to several model roles, and you have one deployment. (3) A retry path that hides a real failure and lets a made-up risk score through, which is the outcome the integration article and the rubric both warn against.

**Decisions confirmed (1 December).** Line of insurance: personal auto. Pipeline authentication: Foundry API key in a local `.env`. Trace and retry design: aligned with the two course articles (sections 4, 6 and Milestone 6).

**Estimated cost.** Tokens per case are estimated at roughly 4,000 input and 2,000 output across four calls. The price of Fable 5-1 on Foundry is **unverified**: I could not confirm it and have not guessed. Section 4 gives the formula; you fill in the two prices from your Foundry pricing page. CI costs zero tokens because it runs on mocks.

**First milestone.** Setup verified end to end: one live "hello" call from a Python script through Foundry prints a reply and its token usage, and one trivial test passes in GitHub Actions.

---

## Part A: Setup plan

Do these in order. Each has a check so you know it worked before moving on.

### A1. Repository and Python environment

| Step | Action | Check |
|---|---|---|
| 1 | Create a GitHub repo (for example `underwriting-agents`), clone it, open the folder in Zed | `git status` is clean |
| 2 | Create a virtual environment with Python 3.11 or later (`uv venv` or `python -m venv .venv`) | `python --version` |
| 3 | Install `anthropic`, `pydantic`, `structlog`, `python-dotenv`, `pytest`, `ruff` (the starter's `pip install -e ".[dev]"` does this) | `pip list` shows them |
| 4 | Add `.gitignore` covering `.venv/`, `.env`, `traces/`, `cases/` before the first commit | `.env` never appears in `git status` |

Reason for step 4 first: a key committed once has to be rotated, and the deliverable is screenshots, which makes leaks easy.

### A2. Claude Code in Zed, on Foundry

You said this is already installed, so this is only a verification pass.

| Variable | Value |
|---|---|
| `CLAUDE_CODE_USE_FOUNDRY` | `1` |
| `ANTHROPIC_FOUNDRY_RESOURCE` | your resource name only (not the URL). Use this **or** `ANTHROPIC_FOUNDRY_BASE_URL`, not both |
| `ANTHROPIC_FOUNDRY_API_KEY` | your key; omit if you sign in with Entra ID (`az login`) |
| `ANTHROPIC_DEFAULT_OPUS_MODEL`, `ANTHROPIC_DEFAULT_SONNET_MODEL`, `ANTHROPIC_DEFAULT_HAIKU_MODEL` | **all three set to your Fable 5-1 deployment name** |

The last row matters for you specifically. Claude Code uses different model roles for main work, subagents, and small background tasks. If any role points at a model you have no deployment for, you get a "model not available on your Foundry deployment" error, often partway through a task. Pinning all three to your single deployment avoids this.

Check: run `/status` in Claude Code and confirm it reports Microsoft Foundry as the API provider. If Zed launches Claude Code without these variables (symptom: an unexpected Anthropic login prompt), they are not reaching the agent process; set them in Zed's settings for the Claude agent server (`agent_servers` → `claude` → `env`) or launch Zed from a terminal that has them exported. I have not verified the exact Zed settings key against current Zed docs, so confirm it there.

### A3. pstack

pstack is Lauren Tan's engineering skill library, originally written for Cursor. For Claude Code it exists as several community ports, and they differ in commands, so the first step is to find out which one you have.

| Step | Action | Check |
|---|---|---|
| 1 | In Claude Code run `/plugin` and note the pstack plugin name and its marketplace | You know which port is installed |
| 2 | Make sure only one pstack port is installed | Ports share the `pstack:` prefix and collide |
| 3 | Run the port's one-time setup if it has one (in at least one port this is `/pstack:setup-pstack`) | Setup completes without a model error |
| 4 | Try it on a small task: `/pstack:poteto-mode <task>` | It picks a playbook and runs |

Two things to expect. The ports replace the Grok and GPT roles of the original with Claude models, so with A2's pins everything runs on Fable 5-1; "arena" style workflows that race several candidates will multiply your token spend for no model diversity, so use them sparingly. And pstack's multi-agent workflows are for *building* the project; they are separate from the four agents you are building, which should stay plain Python functions.

Suggested use this week: the architect/design playbook for Part 1, the default mode for each agent, and the review playbook ("interrogate") on the failure-handling diff, since that is the highest-scoring rubric line.

### A4. Foundry access for the pipeline's own calls

Your agents call the model from Python, independently of Claude Code.

```python
from anthropic import AnthropicFoundry
client = AnthropicFoundry()   # reads ANTHROPIC_FOUNDRY_API_KEY and ANTHROPIC_FOUNDRY_RESOURCE
```

Put the two variables plus `UNDERWRITING_MODEL=<your deployment name>` in a local `.env`. The deployment name goes in configuration, never in code, so the code does not change if the deployment is renamed. Pass either `resource` or `base_url`; the SDK raises an error if both are present.

Check (this is Milestone 0): a ten-line script sends one message and prints the reply, `usage.input_tokens`, `usage.output_tokens`, and elapsed seconds. Those three numbers are the raw material for tracing and Part 4, so seeing them on day one removes the biggest unknown.

### A5. GitHub Actions

One workflow, triggered on push and pull request: check out, set up Python, install, `ruff check`, `pytest -m "not live"`. No Foundry secrets are stored in GitHub, because CI never makes a live call. Check: a green run on a placeholder test before any agent exists.

---

## Part B: Project plan

### 1. Goal and success criteria

| Criterion | Measure |
|---|---|
| All four agents exist and are unit tested | 4 agent test files, all passing locally and in CI |
| Full pipeline works | 3 distinct mock applications each reach a final recommendation |
| Tracing is complete | Every span has agent, input, output, duration, input and output tokens; 3 full traces saved |
| Cost and latency known | Per-case cost and total latency computed from the traces, not from estimates |
| Failure handled | Injected timeout produces N retries, then a case flagged for human review; process exit code 0; no approve/deny emitted |
| CI | Green GitHub Actions run on the final commit |

Non-goals: real applicant data, real third-party data sources, a UI, deployment, parallel or dynamic agent orchestration, actuarially meaningful scoring.

### 2. Architecture and data flow

This is a **fixed workflow (prompt chaining)**, not a dynamic agent. The four steps and their order are known in advance, which in the terms of "Building Effective Agents" is the case for a workflow: it is more predictable, easier to trace, and easier to test than letting a model decide the next step.

```
raw application
   → intake_agent        extract and normalise fields, list what is missing
   → enrichment_agent    look up mock external data, summarise relevant findings
   → risk_scoring_agent  score risk factors, give overall score and rationale
   → recommendation_agent approve / deny / refer, with reasons
   → final case record + trace
```

Each agent is a plain function taking a typed input (only the sections of the case record it is allowed to see) and an LLM client, and returning its own typed output. Agents never touch the store; the orchestrator does all reading and writing (section 3). The LLM client is passed in as an argument (dependency injection). The reason is practical: the same agent code runs against the real Foundry client locally and against a fake client in tests and CI, and the failure simulation in Part 5 becomes a fake client that raises a timeout, with no change to agent code.

All model calls go through one thin wrapper, `call_llm(...)`. It is the only place that touches the SDK, so timeout, retry, token capture, and span recording are implemented once. Every call to it is a cost boundary.

Each agent asks the model for JSON and validates it with a Pydantic model. An invalid response is treated as a failure of that attempt, the same as a timeout. This is what prevents the "silently wrong" outcome: bad output cannot flow downstream unvalidated.

Two guardrails sit in code rather than in a prompt, because a prompt can be ignored and code cannot: the recommendation is forced to "refer" if any upstream stage did not complete successfully, and the risk score is range-checked before use.

Enrichment needs data and none is provided, so it uses a small local fixture file standing in for external lookups (for example prior claims, credit band, location hazard), keyed by applicant. The LLM's job in that step is deciding which findings are relevant and summarising them.

### 3. Data and state (Part 1 of the assignment)

**Recommendation: shared state store**, one "case record" per application, held as a Pydantic model in memory and written to `cases/<case_id>.json` after every stage.

| | Shared case record | Message passing |
|---|---|---|
| Later agents need earlier data | Recommendation reads intake, enrichment and risk directly | Each agent must forward everything downstream needs |
| Failure and escalation | Partial record survives; a human sees exactly what completed | Partial results are lost unless separately captured |
| Coupling | Agents can read fields they should not; needs discipline | Explicit contracts, low coupling |
| Testing | Build a record fixture per agent | Simple input/output per agent |
| Cost | Risk of sending the whole record in every prompt | Only what is passed is sent |

Why the store wins here: the recommendation agent genuinely needs the outputs of all three earlier agents, and the rubric's largest item requires a failed case to be handed to a human with its context intact.

**Chosen design: a shared case record that only the orchestrator touches.** The course article's objection to shared state is that "any agent can accidentally read or write something it shouldn't". This design removes that risk instead of accepting it:

1. The case record is the single source of truth, saved after every stage.
2. Agents never receive the record or the store. Before each stage the orchestrator builds a typed input containing only the sections in that agent's "Reads" column below.
3. Each agent returns a typed output. The orchestrator validates it (a gate), then writes it to that agent's one section. A section is written once and never edited by a later agent.
4. If the gate fails or the agent fails after retries, the orchestrator records the failure on the record and escalates.

For the assignment's either/or question, this is the **shared state store** pattern, with the clean per-agent boundaries the article credits to message passing. The extra plumbing is four small input models.

Alternatives considered:

| Option | Why not here |
|---|---|
| Pure message passing | The recommendation agent needs intake, enrichment and risk, so every agent would have to forward data it does not use. After a failure, the partial results live only in function variables unless you save them, which is a store by another name |
| Event-driven flow with a queue (integration article, Use Case 4) | Right for many cases arriving at uneven rates across services; for one process and three cases it adds infrastructure with nothing to buffer. Worth naming in Part 4 as the batch-scale design |
| Append-only event log, record rebuilt from events | Strong audit trail, but the trace file already gives an ordered log of every step |
| Blackboard, where agents decide when to contribute | Suits dynamic collaboration; this pipeline has a fixed order |
| Outputs saved as files and passed by reference (Anthropic's multi-agent research system) | Meant for large outputs that would be degraded if relayed through a coordinator; these outputs are small JSON. The idea is kept in one respect: the recommendation agent reads the original intake section, not a later agent's paraphrase of it |

The gate in step 3 is the "programmatic check" between steps that Anthropic's "Building Effective Agents" describes for prompt chaining.

| Agent | Reads | Writes |
|---|---|---|
| intake | `raw_application` | `intake`: normalised applicant and policy fields, `missing_fields` |
| enrichment | `intake` | `enrichment`: looked-up data, relevant findings, data gaps |
| risk scoring | `intake`, `enrichment` | `risk`: factor scores, overall score 0 to 100, rationale |
| recommendation | `intake`, `enrichment.findings`, `risk` | `recommendation`: decision, reasons, conditions |
| orchestrator | all | `status`, `stage_status` per agent, `escalation` (reason, failed stage, attempts) |

The record also carries `case_id`, `trace_id`, `created_at`, and a `schema_version`, so a saved case can always be matched to its trace. Intake validation fails loudly: a raw application missing required fields is recorded as such, not guessed at.

Lineage: every item of enrichment data carries `source` (which mock provider), `record_id`, `fixture_version`, and `as_of` date. Downstream agents and a human reviewer can then tell where a finding came from and how current it is, and the risk agent can be told to treat old data with caution.

This is your graded design decision, so treat the above as a draft to agree or disagree with, and write the final version in your own words in `docs/DESIGN.md` before orchestration code exists.

### 4. Cost transparency

**Cost model.** The only paid driver is tokens.

```
cost per case = (total input tokens × input price per token)
              + (total output tokens × output price per token)
```

summed over every LLM call in the case, **including failed and retried attempts**, since those are billed too.

| Item | Estimate | Basis |
|---|---|---|
| Calls per case | 4 (more with retries) | One per agent |
| Input tokens per case | ~4,000 | Assumption: 600 to 1,500 per call; grows down the chain |
| Output tokens per case | ~2,000 | Assumption: 300 to 600 per call of structured JSON |
| Fable 5-1 input price | **unverified** | Take from your Foundry pricing page |
| Fable 5-1 output price | **unverified** | Take from your Foundry pricing page |
| CI | 0 tokens | Mocked; GitHub Actions minutes within the free allowance (verify for your account) |

These token figures are guesses to be replaced by measurement in Milestone 5.

**Budget before building.** The observability article asks for a cost and latency budget set before the system exists, then actuals compared against it. Write this table into `docs/DESIGN.md` at Milestone 1 and fill the "actual" columns from the traces at Milestone 5. The token and latency targets below are my starting assumptions, not measurements; the cost column follows once you have the two prices.

| Agent | Token budget (in / out) | Latency budget | Cost budget | Actual tokens | Actual latency | Actual cost |
|---|---|---|---|---|---|---|
| intake | 700 / 400 | 5 s | from prices | | | |
| enrichment | 900 / 500 | 5 s | from prices | | | |
| risk scoring | 1,200 / 600 | 5 s | from prices | | | |
| recommendation | 1,200 / 500 | 5 s | from prices | | | |
| **Per case** | **4,000 / 2,000** | **20 s** | | | | |

Having the budget written first is what turns Part 4 from a description into an analysis: you can say which agent came in over budget and why, as in the article's enrichment bottleneck example.

**Measurement.** Every span records the input and output tokens returned by the API. Prices live in one config file with the date you looked them up. A small script, `scripts/cost_report.py`, reads the trace files and prints per-agent and per-case tokens, cost, and latency, so the Part 4 numbers are reproducible from evidence rather than typed by hand.

**Controls.** Set `max_tokens` on every call; cap retries at 3 attempts; keep live runs behind an explicit command so tests never spend tokens by accident. If your Foundry subscription supports a budget alert, set a small one for the week.

**Part 4 analysis.** Report per-case cost, total latency, and the per-agent breakdown for all three cases, then scale: cost and wall-clock time for, say, 1,000 cases a night run sequentially versus concurrently. Expect the conclusion to turn on latency rather than cost: four sequential model calls are likely to total well beyond what a user waiting on a web form will tolerate, while being comfortable for an overnight batch. State the threshold you are judging against and let your measured numbers decide; do not write the conclusion before you have them.

Also answer the article's design question, whether any steps could run in parallel. In this design each agent reads the previous agent's output, so the chain is sequential by necessity; say so, and note the one real option (splitting enrichment into independent lookups that run concurrently) as the lever you would pull if a real-time target mattered. For the batch case, connect it to the integration article: cases would be pulled from a queue at a sustainable rate, and total run time depends on how many are processed concurrently.

### 5. Logging

Structured logging with `structlog`: every log line is a named event with key-value fields, not a sentence. It replaces hand-formatted `logging` calls and earns its one extra dependency in three ways. First, `case_id`, `trace_id` and `agent` are bound once per case and then appear on every line automatically, so logs and traces join without anyone remembering to add the IDs. Second, the same events render as coloured, aligned lines in your terminal (legible in screenshots) and as JSON in `logs/` and CI (searchable). Third, tests can assert on events, for example that exactly two `llm_retry` events occurred.

| Event | Level | Key fields |
|---|---|---|
| `case_started`, `case_completed` | INFO | decision, total duration, total tokens, total cost |
| `stage_started`, `stage_completed` | INFO | agent, duration, tokens |
| `llm_retry` | WARNING | agent, attempt, error type, wait before next attempt |
| `gate_failed` | WARNING | agent, validation error |
| `case_escalated` | ERROR | failed stage, attempts, reason |

Logs and traces have different jobs and should not duplicate each other. The trace is the complete record of each model call, including full input and output. Logs are the short running commentary and never carry full inputs or outputs. The `llm_retry` and `case_escalated` lines are what make the Part 5 terminal screenshot self-explanatory.

Never logged: the API key, or any real personal data (all applicants are synthetic; say so in the README). No retention policy is needed at this tier.

### 6. Tracing

One trace per case, one span per LLM attempt, appended to `traces/<case_id>.jsonl`, plus a pretty-printer for the terminal so traces are legible in screenshots.

The observability article's example entry uses `step`, `agent`, `input`, `output`, `duration_ms`, `tokens_used`, `timestamp`, and its minimum list adds input source, cost, and errors or retries. The fields below keep those names and add what the article's underwriting use case asks for (what was read from and written to shared state).

| Field | Article requirement it meets | Purpose |
|---|---|---|
| `trace_id`, `case_id` | (added) | Tie every entry to one applicant's case |
| `step`, `agent` | Which agent or component ran | For example `risk_assessment` / `risk_scoring_agent` |
| `timestamp`, `duration_ms` | Timestamp and duration | Feeds latency budgeting |
| `input`, `input_source` | Input received and where it came from | `input_source` lists the case-record sections read, for example `["intake", "enrichment"]` |
| `output`, `state_writes` | Output or decision produced | `state_writes` names the section written, for example `"risk"` |
| `tokens_used`, `input_tokens`, `output_tokens` | Token usage | Total for readability, split because input and output are priced differently |
| `cost_usd` | Cost | Computed from the split and the price config |
| `attempt`, `status`, `error` | Errors and retries | `status` is ok / timeout / invalid_output / escalated |
| `model`, `prompt_version` | (added) | Reconstruct an answer later |
| `source_ids` | (added) | Record IDs of the enrichment data the step used, so a finding can be traced to its source |
| `env` | (added) | `local-live`, `local-fake` or `ci`, so costs are attributed only to real calls |

One entry is written per attempt, so a retried call shows as attempts 1, 2, 3 in order, and the orchestrator writes its own entry when it escalates. This is what lets you answer the article's question for a wrong recommendation: was it bad intake data, a gap in enrichment, or the scoring logic.

Implemented as a context manager inside `call_llm`, so an agent cannot make an untraced call. Plain JSONL is chosen over OpenTelemetry because there is no collector to send to and a flat file is what you need to screenshot.

### 7. Metrics and alerting

No alerting at this tier. The measures that matter are computed by the cost report: latency per agent and per case, tokens and cost per case, retry count, and escalation count.

### 8. Quality and testing

| Layer | What it covers | LLM | Runs in |
|---|---|---|---|
| Static | `ruff check` (linter), `ruff format --check` (formatter), `mypy src` (type checker) | none | local, CI |
| Unit, per agent | Hardcoded input plus canned model reply → correct parsed output; malformed reply → raises | fake | local, CI |
| Pipeline | 3 mock applications reach the expected decision category; trace has 4 spans with all fields | fake | local, CI |
| Failure | Injected timeout → 3 attempts traced → case referred, no exception escapes, no approve/deny | fake | local, CI |
| Live, per agent and full run | Real model gives reasonable output on the hardcoded input; produces real traces | Foundry | local only, `pytest -m live` |

The live per-agent tests matter for the rubric: a mocked test proves your parsing, but only a live run confirms the agent "produces reasonable output", which is what the assignment asks you to check before connecting anything. Screenshot both.

Assertions check the whole claim, including what must not happen: in the failure test, assert that the decision is "refer", that an escalation reason is present, **and** that no risk score was invented. Choose three mock applications that should clearly differ (a clean low-risk case, a clear high-risk case, a borderline or incomplete one) so the traces show the pipeline discriminating. What this test set does not cover: prompt robustness, adversarial input, or scoring accuracy.

The type checker matters more than usual here because the state design depends on typed inputs and outputs: mypy is what catches an agent being handed a section it should not see.

**Regression rule.** Every bug gets a test that fails before the fix and passes after, committed with the fix. With a model in the loop this usually means saving the reply that broke parsing as a new canned response for the fake client.

**Evaluation baseline.** Write the expected decision for each of the three mock applications into the fixtures before the first live run, so the result is a check and not a rationalisation. If you then tune a prompt, change one thing at a time and bump that agent's `prompt_version`, so the trace shows which prompt produced which answer.

### 9. Security

Key in `.env`, loaded from the environment, git-ignored, absent from CI. Before submitting, check every screenshot for the key, resource name, and endpoint URL. If the key is ever exposed, rotate it in Foundry. Synthetic applicant data only.

Three inexpensive protections: the pre-commit hook that refuses to commit `.env` or private keys; GitHub secret scanning with push protection, enabled in the repo's security settings where your account offers it; and Dependabot, which opens pull requests for vulnerable or outdated dependencies. Dependabot is chosen over a blocking audit step in CI because a newly published advisory in someone else's package should not turn your submission's pipeline red. Access control is simply that the repo has one writer and `main` is protected.

### 10. Delivery process

The git history is evidence for two rubric lines (design before implementation, and the staged build), so it is kept deliberately clean.

**Branches.** `main` is protected: no direct commits, pull request required, CI must pass. Every change is made on a short-lived branch with one purpose, cut from an up-to-date `main`, merged within a day or so, and deleted after merge. One purpose means a milestone is often several branches, not one.

| Milestone | Branches (one pull request each) |
|---|---|
| 0 | `m0-scaffold`, `m0-hello-foundry` |
| 1 | `m1-design-doc` first, then `m1-state-models` |
| 2 | `m2-intake-agent`, `m2-enrichment-agent`, `m2-risk-scoring-agent`, `m2-recommendation-agent` |
| 3 | `m3-pipeline-two-agents-tracing` |
| 4 | `m4-add-risk-scoring`, `m4-add-recommendation` |
| 5 | `m5-live-cases-cost-report`, `m5-cost-analysis` |
| 6 | `m6-retry-escalate` |
| 7 | `m7-submission-check` |

Merging the design document as its own pull request before any model or agent code exists is what proves "designed before implementation" with a timestamp.

**Commits.** Small, one logical change each, and every commit leaves the tests passing. Message format: a short imperative subject prefixed with the milestone, then a body saying why when it is not obvious, for example `m2: add intake agent with fake-client unit test`. Before every commit, read `git status` and `git diff --staged`; stage files by name, not with `git add -A`, so nothing unintended goes in. No commits that mix a refactor with a behaviour change. No "wip" or "fix" commits on `main`: pull requests are squash-merged, so `main` gets exactly one well-named commit per branch.

**Never.** Force-push to `main`; rewrite commits that are already pushed and under review; bypass hooks with `--no-verify`; commit `.env`, trace output outside `docs/sample_traces/`, or generated files.

**Local hooks.** `pre-commit` runs on every commit: blocks commits made directly on `main`, blocks `.env` and private keys, blocks large files, and runs ruff. The reason is speed: a problem caught in one second locally does not cost a CI run and a fix-up commit.

**Pull requests.** A template asks for what changed and why, the milestone, how it was tested, and a short checklist (tests added, trace and logs checked, no secrets, `CLAUDE.md` milestone line updated). You are the reviewer: read the full diff before merging.

**CI stages, fast to slow.** Lint, format check, type check, then tests. A formatting slip fails in seconds, before the test stage starts.

**Environments and rollback.** There are two environments: your machine (live Foundry calls allowed) and CI (fake client only). Nothing is deployed. Rollback is `git revert` of the squash commit through a new pull request, never by rewriting history. Tag the submitted commit `v1.0-submission` so the graded state is unambiguous.

**The Claude agent** follows the same rules, written into `CLAUDE.md`: it works only on the current branch, never commits to `main`, never pushes or merges on its own, and never skips hooks.

Proposed layout:

```
docs/DESIGN.md            state decision (Part 1)
src/underwriting/
  state.py                case record models
  llm.py                  call_llm wrapper, client protocol, retry
  tracing.py              spans, JSONL writer, pretty-printer
  agents/{intake,enrichment,risk_scoring,recommendation}.py
  pipeline.py             orchestrator, escalation
  fixtures/               enrichment data, 3 mock applications
tests/                    one file per agent, pipeline, failure; fakes.py
scripts/{run_case,cost_report}.py
.github/workflows/ci.yml
```

### 11. Operations

Owner: you. When something breaks in a way worth remembering, write four lines in the pull request that fixes it: symptom, cause, evidence (the trace entry or log line), fix. Likely failures and what to do: Foundry auth error (recheck A4 variables; `resource` and `base_url` both set is a common cause); model-not-available (deployment name wrong in `UNDERWRITING_MODEL`); model returns prose around the JSON (tighten the prompt or use the SDK's structured output support, then add a test with that reply as the canned response).

### 12. Risks and assumptions

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Pipeline's Foundry calls fail to authenticate | Medium | Blocks all live work | Milestone 0 proves it before any agent is written |
| Trace entries miss an item on the article's minimum list | Low | Loses tracing points | Section 6 maps each field to the article; pipeline test asserts every field is present |
| pstack workflows burn tokens or hit model-role errors | Medium | Time and cost | Pin all roles (A2); avoid multi-candidate workflows |
| Model output not valid JSON | Medium | Flaky live runs | Pydantic validation, counted as a failed attempt |
| Retry logic hides a real failure | Low | Silent wrong answer, the worst rubric outcome | Code-level guardrail forcing "refer"; negative assertions |
| Building everything at once | Medium | Hard-to-debug tangle | Milestones follow the assignment's staged order |

Assumptions: Fable 5-1 on Foundry supports the standard Messages API through `AnthropicFoundry`; your key permits direct API calls as well as Claude Code use; the course accepts mocked LLM calls in CI.

### 13. Milestones

| # | Milestone | Done when | Assignment part |
|---|---|---|---|
| 0 | Setup verified | Live hello call prints reply, tokens, latency; placeholder test green in Actions | Setup, Part 6 |
| 1 | State design written | `docs/DESIGN.md` committed before any orchestration code; case record models exist | Part 1 |
| 2 | All four agents, standalone | Built one at a time (intake, enrichment, risk scoring, recommendation), each a function with typed input and output, no orchestration. Each has a unit test on a fake client and a live test whose output you have read and judged reasonable | Part 2 |
| 3 | Connect intake → enrichment, with tracing and logging | Handoff goes through the case record; trace shows 2 entries with every field; log lines carry the case ID | Part 3 |
| 4 | Add risk scoring to the pipeline, then recommendation | One at a time; trace checked after each addition | Part 3 |
| 5 | Three live cases and cost report | 3 trace files copied to `docs/sample_traces/` and committed; `cost_report.py` prints cost and latency against the budget; analysis written | Parts 3, 4 |
| 6 | Failure handling | Timeout injected on one named test case in risk scoring; trace shows attempts 1 to 3 with backoff, then escalation; case referred with reason; exit code 0 | Part 5 |
| 7 | CI green and PDF assembled | Final commit passes; screenshots in the required order | Part 6, deliverable |

Milestone 6 design, following Use Case 5 of the integration article (catch the specific failure, retry a limited number of times with backoff, then escalate for manual review instead of blocking or guessing a score): `call_llm` sets a per-call timeout and retries on timeout, connection error, and invalid output, waiting longer between each attempt (1 s, then 2 s), up to 3 attempts. If all fail it raises a single typed `AgentFailure`. The orchestrator catches that, marks the stage failed, skips the remaining model calls, and sets the case to "refer to human" with the failed stage, error, and attempt count. No risk score is written.

Turn off the SDK's own retries by creating the client with `max_retries=0`. The Anthropic SDK retries failed requests itself by default, silently. Left on, those hidden retries would multiply with yours and would not appear in the trace, so the trace would under-report what happened and what it cost.

For the terminal screenshot, add a demo command (`python scripts/run_case.py --case <id> --inject-timeout risk_scoring`) that runs the pipeline with a client wrapper that raises a timeout for that one case. The output should show the retry log lines, the escalation line, the final case status, and a normal exit.

The article's example is the risk scoring agent's credit check API timing out. You can inject the timeout either at the model call (what the assignment suggests) or at a mock credit lookup inside risk scoring (what the article describes). I recommend the model call, because it goes through the wrapper every agent already uses, so the same handling protects all four agents. Also show the recovery path: a fake that fails once and then succeeds, so you can demonstrate both "recovers" and "escalates".

Screenshot checklist for the PDF, in order: design document; each agent test file and the passing pytest output; pipeline and state code; tracing code; three full traces; cost report output and written analysis; failure injection code, handling code, and the terminal run; the green Actions run.

### 14. Open decisions

| Decision | Options | Recommendation |
|---|---|---|
| State pattern | Shared case record / message passing | Shared case record, for the reasons in section 3; it is your call to make and justify |
| Where to inject the failure | Model call / mock credit lookup in risk scoring | Model call, for the reason given under Milestone 6 |
| Retry parameters | Attempts and backoff | 3 attempts, 1 s then 2 s; the article says "limited" with backoff and gives no numbers |
| Budget targets | Section 4 table | Adjust the per-agent token and latency targets if you disagree, before Milestone 2 |
| Fable 5-1 prices | n/a | Look up on your Foundry pricing page and record with the date |

Settled: personal auto; API key in `.env`; trace fields per section 6.

---

## Sources

- [Building Effective Agents (Anthropic)](https://www.anthropic.com/engineering/building-effective-agents)
- [Configure Claude Code for Microsoft Foundry (Microsoft Learn)](https://learn.microsoft.com/en-us/azure/foundry/foundry-models/how-to/configure-claude-code)
- [Deploy and use Claude models in Microsoft Foundry (Microsoft Learn)](https://learn.microsoft.com/en-us/azure/foundry/foundry-models/how-to/use-foundry-models-claude)
- [Azure-Samples/claude](https://github.com/Azure-Samples/claude)
- [Anthropic Python SDK docs](https://platform.claude.com/docs/en/cli-sdks-libraries/sdks/python)
- pstack ports for Claude Code: [michael-denyer/pstack-claude](https://github.com/michael-denyer/pstack-claude/tree/main/plugins/pstack), [ScriptedAlchemy/pstack-claude](https://github.com/ScriptedAlchemy/pstack-claude), [BetoFrega/claude-pstack](https://github.com/BetoFrega/claude-pstack), [ericlitman/open-pstack](https://github.com/ericlitman/open-pstack), [ahmedbenaw/pstack](https://github.com/ahmedbenaw/pstack)

Setup details in Part A come from web search summaries of these pages, not from testing on your machine; where the plan says "verify", please do.
