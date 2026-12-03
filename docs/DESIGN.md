# State design

Written 1 December 2026, before any agent or orchestration code exists. The pipeline is a fixed chain of four agents for personal auto: intake, enrichment, risk scoring, recommendation.

## The decision

I keep one shared case record per application. It is a Pydantic model held in memory and saved to `cases/<case_id>.json` after every stage, so the file on disk is always the latest complete picture of the case. Only the orchestrator reads or writes it.

The agents never see the record. Before each stage the orchestrator builds a small typed input holding only the sections that agent may read, listed in the table below. The agent returns a typed output, validated at the gate in `call_llm`, and the orchestrator writes it into the agent's own section. Each section is written once, by one author, and the record's own rules run again on every save. That validation is the programmatic gate between steps that "Building Effective Agents" describes for prompt chaining.

The record also carries `case_id`, `trace_id`, `created_at`, and `schema_version`, so a saved case always matches its trace file. The orchestrator owns `status` (in progress, completed, escalated), a `stage_status` per agent (pending, ok, failed, skipped), the final `decision`, and an `escalation` block that is empty unless something failed. Every item of enrichment data carries `source`, `record_id`, `fixture_version`, and `as_of`, so a reviewer can tell where a finding came from and how old it is.

## Why not pure message passing

The recommendation agent needs the outputs of all three earlier agents. With message passing, intake and enrichment would have to forward data they do not use, and a change to what recommendation needs would ripple back through every earlier contract. Failure is the second problem. If risk scoring times out, the intake and enrichment results exist only in function variables unless I save them, and that is a store by another name. The rubric's largest item is a failed case handed to a human with its context intact, which the saved record gives me directly.

The course article's objection to shared state is that any agent can read or write something it should not. I answer that by never handing an agent the record. The four typed input models give me the explicit contracts that message passing is praised for, and `mypy` catches an agent being passed a section outside its column.

A queue, an event log, a blackboard, and passing outputs as files by reference each solve a problem I do not have: uneven arrivals across services, an audit trail the trace file already gives, agents that choose when to contribute, and outputs too large to relay.

## Reads and writes

| Agent | Reads | Writes |
|---|---|---|
| intake | `raw_application` | `intake`: normalised applicant and policy fields, `missing_fields` |
| enrichment | `intake` | `enrichment`: looked-up data, relevant findings, data gaps |
| risk scoring | `intake`, `enrichment` | `risk`: factor scores, overall score 0 to 100, rationale |
| recommendation | `intake`, `enrichment.findings`, `risk` | `recommendation`: decision, reasons, conditions |
| orchestrator | all | `status`, `stage_status`, `decision`, `decision_overrides`, `escalation`, `fallback_stages` |

**Revision, 3 December 2026 (trace names).** A trace entry's `state_writes` names the stage, `risk_scoring`, while the section it writes is `risk`, the name the next stage's `input_source` uses; the trace format stays frozen so the three committed traces still match it.

## What happens to the record on failure

A timeout, a connection error, or output that fails validation (including a risk score outside 0 to 100) is a failed attempt, retried up to three attempts with backoff. If the third attempt fails, the orchestrator marks that stage failed, marks every later stage skipped, sets `status` to escalated, fills `escalation` with the failed stage, the error, and the attempt count, sets `decision` to refer, and saves. Every section completed before the failure stays on the record. No risk score is written and the recommendation agent is not called.

The final `decision` belongs to the orchestrator. On success it copies the recommendation agent's decision. On escalation it writes refer. The recommendation section stays single-author, and a reader has one field to check. The rule that an upstream failure can never produce approve or deny lives in code, not in a prompt.

**Revision, 3 December 2026 (fallback model).** A failed stage can now get a second model before it escalates. The fallback sits between retry and escalate. With `UNDERWRITING_FALLBACK=1`, when the primary's third attempt fails, `call_llm` logs `llm_fallback` and gives the fallback model three attempts of its own, numbered 4 to 6 in the trace, with the same 1 s and 2 s backoff and no wait before attempt 4, since the fallback is a different host. Only when all six fail does the orchestrator escalate, and the escalation then records 6 attempts and the fallback's last error. Every trace entry names the model that made that attempt. When the fallback answers, the orchestrator adds the stage to `fallback_stages` on the record, so a reviewer sees which sections came from the second model without opening the trace; the next stage starts on the primary again. The fallback is Nemotron 3 Ultra (`nvidia/nemotron-3-ultra-550b-a55b:free`) on OpenRouter's free tier, reached through `OpenAICompatAdapter` in `src/underwriting/openai_compat.py` and priced at $0; any OpenAI-compatible host, a local Ollama included, works by changing `FALLBACK_BASE_URL`, `FALLBACK_API_KEY` and `FALLBACK_MODEL`. With the flag unset nothing changes: the fallback client is never built, traces are as before, and `fallback_stages` stays empty, so `schema_version` stays 1.

**Revision, 3 December 2026 (never crash).** Only a stage that ran out of attempts was escalated. Anything else a stage raised, such as a bug, a bad fixture or a trace file that could not be written, ended the run with a traceback and left the record in progress for good. A stage that raises anything is now escalated the same way, with `escalation.error` set to `unexpected <ErrorType>` and `attempts` set to the model attempts made, which can be 0. Only the error's type is kept, because its message can quote applicant data. A trace that cannot be written refers the case on purpose: no decision is made without its audit trail. The adapters read their model name when they are built, so a missing `UNDERWRITING_MODEL` or `FALLBACK_MODEL` stops the run before a case file exists. One error still raises: a case record that cannot be saved, because there is nowhere left to record the escalation.

**Revision, 3 December 2026 (failure classes).** Every error status was retried, so an expired key spent three attempts and 3 s of backoff on each stage and then handed the case to the fallback model. Both adapters now raise `ModelRejected` for a status below 500 other than 408, 409 or 429, such as 400, 401, 403, 404, 413 or 422: the request itself was refused, and repeating it cannot help. `call_llm` makes no further attempt, does not wait, does not call the fallback model, and raises `AgentFailure`, so the case is referred with no further attempt and `ModelRejected` in `escalation.error`. Other statuses and dropped connections stay `ModelUnavailable` and are retried. A reply the model ended early is now a failed attempt even when its text parses: a stop reason of `max_tokens` fails the gate as "reply truncated at max_tokens" and a `refusal` as "model refused" (the fallback's `finish_reason` of `length` or `content_filter` maps to these). The attempt is traced with its text and tokens and retried. One markdown fence around the JSON is dropped before parsing, and the trace keeps the reply as it came. Validation errors now name each failed field's path and message and never its value, because a value in a model reply can be applicant data; that wording reaches the `gate_failed` log, the trace entry and `escalation.error`. `UNDERWRITING_FALLBACK` must be unset, empty, `0` or `1`; any other value stops the run instead of quietly turning the fallback off. The trace format is unchanged: a rejection is traced with status `error`, and the stop reason is not recorded.

**Revision, 3 December 2026 (durability).** Saving the case file truncated it before writing, so a kill or a full disk mid-write could leave half a record as the only copy. The orchestrator now writes a temp file in the same folder and replaces the case file with it. Every file the code reads or writes is UTF-8, whatever the platform default. `case_id` names the case and trace files, so it must be a plain file name: letters, digits, `_` and `-`, starting with a letter or digit, at most 64 characters. A path such as `../x` fails validation before anything is written. `run_case` no longer replaces an earlier run silently. If the case file exists it raises `FileExistsError` unless called with `overwrite=True`, which replaces the case file and then removes the old trace, so a rerun never appends to the last run's attempts. `scripts/run_case.py` passes it. "Each section is written once" is now enforced: `CaseRecord` raises when `intake`, `enrichment`, `risk` or `recommendation` is assigned while already set. The cost report names the file and line of a trace line it cannot parse and names an empty trace file, instead of crashing. When one trace file holds several runs of a case, it groups the entries by `trace_id` and reports the last run, the one the case file belongs to, with a line saying how many earlier runs are not counted. A case the fallback answered lists both models in its header, and budgets stay priced for the primary. A live run whose model has no price in `costs.py` logs one `model_unpriced` warning. The trace format is unchanged.

Missing required fields are not a failure. Intake records them in `missing_fields` and the chain continues, so the incomplete mock case exercises every agent. A code rule then refers the case (see the next revision).

**Revision, 3 December 2026 (decision rules in code).** An audit found that nothing in code linked the risk score to the decision. A model reply of approve on a score of 80 completed as approve, and the one code rule there was, for missing fields, read a list the intake model wrote. The recommendation agent's answer is now a recommendation, and `src/underwriting/decision.py` decides whether it may stand:

| Recommended | Stands only when | Otherwise |
|---|---|---|
| approve | score under 40, no missing fields, no data gaps, no stage answered by the fallback model | refer |
| deny | score of at least 60, no missing fields | refer |
| refer | always | |

The rules only ever move a decision to refer. They can never produce approve or deny, so a wrong or steered model answer cannot approve a risky case on its own. The thresholds 40 and 60 are named constants; the three mock cases score 21, 80 and 55 and keep their expected decisions. When a rule fires, the orchestrator writes refer to `decision` and the reasons to `decision_overrides`, and the `recommendation` section keeps what the model said, so a reviewer sees both. The intake gate now rejects a reply whose `missing_fields` differs from the fields that are null, so the rule reads a checked list. The record's own guardrails are stricter (approve or deny needs a completed case with all four sections and every stage ok) and they run on every save, because assigning to a field does not run them. `decision_overrides` defaults to empty, so older case files still load and `schema_version` stays 1.

## Budget

Cost per case is input tokens times the input price plus output tokens times the output price, summed over every call including failed and retried attempts, because those are billed too. Each per-agent budget is for one successful attempt. Retries count against the per-case total only. The model's prices are not guessed here. They go in a config file with the date I looked them up, and the cost column follows from them. The "actual" columns are filled at Milestone 5 from the traces by `scripts/cost_report.py`.

| Agent | Token budget (in / out) | Latency budget | Cost budget | Actual tokens (in / out) | Actual latency | Actual cost |
|---|---|---|---|---|---|---|
| intake | 700 / 400 | 5 s | $0.0216 | 531 / 212 | 2.3 s | $0.0127 |
| enrichment | 900 / 500 | 5 s | $0.0272 | 652 / 400 | 4.4 s | $0.0212 |
| risk scoring | 1,200 / 1,000 | 5 s | $0.0496 | 948 / 792 | 7.8 s | $0.0393 |
| recommendation | 1,200 / 500 | 5 s | $0.0296 | 1,144 / 231 | 2.5 s | $0.0184 |
| **Per case** | **4,000 / 2,400** | **20 s** | **$0.1280** | 3,275 / 1,635 | 17.0 s | $0.0916 |

**Prices, 2 December 2026 (Milestone 5).** The deployment is `claude-fable-5-2`. Claude in Microsoft Foundry is billed through the Azure Marketplace at Anthropic's standard rates, which for Fable 5.2 are $8 per million input tokens and $40 per million output tokens (https://platform.claude.com/docs/en/about-claude/pricing, read on 2 December 2026; a US Data Zone deployment would add 1.1x, a Global Standard one does not). The prices live in `src/underwriting/costs.py` with that date, and every trace entry now carries its `cost_usd`. The cost budget column is the token budget at those prices. The actual columns are the mean of the successful attempt across the three sample traces in `docs/sample_traces/`, printed by `scripts/cost_report.py`; the per-case row is the mean of the three case totals. The report marks a value over budget with `!`.

**Revision, 2 December 2026 (Milestone 2, risk scoring).** The risk scoring output budget was 600 tokens. The first live run of the agent was cut off at a 1,024-token cap, and the second, with a prompt that limits the reply to three to five factors with one-sentence notes, was billed 658 output tokens for about 1,175 characters of JSON. On this Foundry deployment, billed output tokens run at roughly twice what the visible text suggests. Rather than squeeze the notes and rationale that make the score reviewable, the output budget is raised to 1,000 and the per-case output total to 2,400. The code cap for the agent is 2,048 tokens; it only stops a runaway reply, and the budget is what the cost report measures against.

## The three cases

Written before the first live run, so the result is a check and not a rationalisation.

| Case | Applicant | What the fixtures hold | Expected |
|---|---|---|---|
| `low-risk` | Priya Shah, 12 licence years, SW1A, 2020 Corolla, comprehensive, complete application | no claims, credit band B, medium theft and low flood area | approve |
| `high-risk` | Marcus Bell, 22 years old, 5 licence years, M14, 2022 BMW M3 at £55,000, 25,000 miles a year | three claims in five years with two at fault, credit band E, high theft area | deny |
| `borderline` | Elena Kowalski, EX2, 2015 Fiesta, third party, licence years and mileage not given | no claims record at all, credit unrated (thin file), high flood area | refer |

The first live run of `high-risk` was referred, not denied: the model noticed that three claims in five years did not fit the one licence year the fixture originally gave, and asked for the record to be verified. The fixture was corrected to five licence years and the expected decision kept; the trace committed is from the second run.
