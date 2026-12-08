# State design

Written 1 December 2026, before any agent or orchestration code exists. The pipeline is a fixed chain of four agents for personal auto: intake, enrichment, risk scoring, recommendation.

## The decision

I keep one shared case record per application. It is a Pydantic model held in memory and saved to `cases/<case_id>.json` after every stage, so the file on disk is always the latest complete state of the case. Only the orchestrator reads or writes it.

The agents never see the record. Before each stage the orchestrator builds a small typed input holding only the sections that agent may read, listed in the table below. The agent returns a typed output, which the validation gate in `call_llm` checks, and the orchestrator writes it into the agent's own section. Each section is written once, by one author, and the record's own rules run again on every save. That validation is the programmatic gate between steps that "Building Effective Agents" describes for prompt chaining.

The record also carries `case_id`, `trace_id`, `created_at`, and `schema_version`, so a saved case always matches its trace file. The orchestrator owns four fields:

- `status`, which is in progress, completed or escalated
- a `stage_status` per agent, which is pending, ok, failed or skipped
- the final `decision`
- an `escalation` block that is empty unless something failed

Every item of enrichment data carries `source`, `record_id`, `fixture_version`, and `as_of`, so a reviewer can tell where a finding came from and how old it is.

## Why not pure message passing

The recommendation agent needs the outputs of all three earlier agents. With message passing, intake and enrichment would have to forward data they do not use, and a change to what recommendation needs would change every earlier contract.

Failure is the second problem. If risk scoring times out, the intake and enrichment results exist only in function variables unless I save them, and saving them is a shared record again. The rubric's largest item is a failed case handed to a human with its context intact. The saved record gives me that.

The course article's objection to shared state is that any agent can read or write something it should not. I answer that by never handing an agent the record. The four typed input models give me the explicit contracts that message passing is praised for, and `mypy` catches an agent being passed a section outside its column.

The other four patterns each solve a problem I do not have:

- A queue handles uneven arrivals across services.
- An event log gives an audit trail, which the trace file already gives.
- A blackboard suits agents that choose when to contribute.
- Passing outputs as files by reference suits outputs too large to relay.

## Reads and writes

| Agent | Reads | Writes |
|---|---|---|
| intake | `raw_application` | `intake`: normalised applicant and policy fields, `missing_fields` |
| enrichment | `intake` | `enrichment`: looked-up data, relevant findings, data gaps |
| risk scoring | `intake`, `enrichment` | `risk`: factor scores, overall score 0 to 100, rationale |
| recommendation | `intake`, `enrichment.findings`, `risk` | `recommendation`: decision, reasons, conditions |
| orchestrator | all | `status`, `stage_status`, `decision`, `decision_overrides`, `escalation`, `fallback_stages` |

**Revision, 3 December 2026 (trace names).** A trace entry's `state_writes` names the stage, `risk_scoring`. The section that stage writes is `risk`, and the next stage's `input_source` uses that name. The trace format stays frozen so the three committed traces still match it.

## What happens to the record on failure

A timeout, a connection error, or output that fails validation is a failed attempt. A risk score outside 0 to 100 fails validation. A failed attempt is retried, up to three attempts with backoff. If the third attempt fails, the orchestrator does six things:

1. marks that stage failed
2. marks every later stage skipped
3. sets `status` to escalated
4. fills `escalation` with the failed stage, the error, and the attempt count
5. sets `decision` to refer
6. saves the record

Every section completed before the failure stays on the record. The orchestrator writes no risk score and does not call the recommendation agent.

The final `decision` belongs to the orchestrator. On success it copies the recommendation agent's decision. On escalation it writes refer. The recommendation section stays single-author, and a reader has one field to check. Code, not a prompt, enforces the rule that an upstream failure can never produce approve or deny.

**Revision, 3 December 2026 (fallback model).** A failed stage can now get a fallback model before it escalates.

With `UNDERWRITING_FALLBACK=1`, when the primary model's third attempt fails, `call_llm` logs `llm_fallback` and gives the fallback model three attempts. They are numbered 4 to 6 in the trace and use the same 1 s and 2 s backoff. There is no wait before attempt 4, because the fallback model is on a different model host. The orchestrator escalates only when all six fail, and the escalation then records 6 attempts and the fallback model's last error.

Every trace entry names the model that made that attempt. When the fallback model answers, the orchestrator adds the stage to `fallback_stages` on the record, so a reviewer sees which sections came from the fallback model without opening the trace. The next stage starts on the primary model again.

The fallback model is Nemotron 3 Ultra (`nvidia/nemotron-3-ultra-550b-a55b:free`) on OpenRouter's free tier, priced at $0. `OpenAICompatAdapter` in `src/underwriting/openai_compat.py` reaches it. Any OpenAI-compatible model host, a local Ollama included, works by changing `FALLBACK_BASE_URL`, `FALLBACK_API_KEY` and `FALLBACK_MODEL`.

With the flag unset nothing changes. The fallback client is never built, traces are as before, and `fallback_stages` stays empty, so `schema_version` stays 1.

**Revision, 3 December 2026 (never crash).** The orchestrator escalated only a stage that ran out of attempts. Anything else a stage raised, such as a bug, a bad fixture or an unwritable trace file, ended the run with a traceback and left the record in progress.

The orchestrator now escalates a stage that raises anything. It sets `escalation.error` to `unexpected <ErrorType>` and `attempts` to the model attempts made, which can be 0. It keeps only the error's type, because the error's message can quote applicant data. A trace that cannot be written refers the case on purpose, because no decision is made without its audit trail.

The adapters read their model name when they are built, so a missing `UNDERWRITING_MODEL` or `FALLBACK_MODEL` stops the run before a case file exists. One error still raises. A case record that cannot be saved has nowhere left to record the escalation.

**Revision, 3 December 2026 (failure classes).** `call_llm` retried every error status, so an expired key spent three attempts and 3 s of backoff on each stage and then handed the case to the fallback model.

Both adapters now raise `ModelRejected` for a status below 500 other than 408, 409 or 429, such as 400, 401, 403, 404, 413 or 422. The model host refused the request, and repeating it cannot help. `call_llm` raises `AgentFailure` with no further attempt, no wait and no call to the fallback model. The orchestrator refers the case with `ModelRejected` in `escalation.error`. Other statuses and dropped connections stay `ModelUnavailable`, and `call_llm` retries them.

A reply the model ended early is now a failed attempt even when its text parses. A stop reason of `max_tokens` fails the validation gate as "reply truncated at max_tokens", and a `refusal` fails it as "model refused". The fallback model's `finish_reason` of `length` or `content_filter` maps to these. `call_llm` traces the attempt with its text and tokens and retries it.

`call_llm` drops one markdown fence around the JSON before parsing, and the trace keeps the reply as it came. Validation errors now name each failed field's path and message and never its value, because a value in a model reply can be applicant data. That wording reaches the `gate_failed` log, the trace entry and `escalation.error`.

`UNDERWRITING_FALLBACK` must be unset, empty, `0` or `1`. Any other value stops the run. Before, it turned the fallback model off without a message.

The trace format is unchanged. A rejection is traced with status `error`, and the stop reason is not recorded.

**Revision, 3 December 2026 (durability).** Saving the case file truncated it before writing, so a kill or a full disk mid-write could leave half a record as the only copy. The orchestrator now writes a temp file in the same folder and replaces the case file with it. Every file the code reads or writes is UTF-8, whatever the platform default.

`case_id` names the case and trace files, so it must be a plain file name. It may hold letters, digits, `_` and `-`, must start with a letter or digit, and is at most 64 characters. A path such as `../x` fails validation before anything is written.

`run_case` no longer replaces an earlier run without being asked. If the case file exists it raises `FileExistsError` unless called with `overwrite=True`. That replaces the case file and then removes the old trace, so a rerun never appends to the last run's attempts. `scripts/run_case.py` passes it.

`CaseRecord` now enforces "each section is written once". It raises when `intake`, `enrichment`, `risk` or `recommendation` is assigned while already set.

The cost report changed in four ways:

- It names the file and line of a trace line it cannot parse, and it names an empty trace file. Before, it crashed on both.
- When one trace file holds several runs of a case, it groups the entries by `trace_id` and reports the last run, the one the case file belongs to. A line says how many earlier runs are not counted.
- A case the fallback model answered lists both models in its header, and budgets stay priced for the primary model.
- A live run whose model has no price in `costs.py` logs one `model_unpriced` warning.

The trace format is unchanged.

Missing required fields are not a failure. Intake records them in `missing_fields` and the chain continues, so the incomplete mock case exercises every agent. A code rule then refers the case, as the next revision describes.

**Revision, 3 December 2026 (decision rules in code).** An audit found that nothing in code linked the risk score to the decision. A model reply of approve on a score of 80 completed as approve. The one code rule that existed, for missing fields, read a list the intake model wrote. The recommendation agent's answer is now a recommendation, and `src/underwriting/decision.py` decides whether it may stand:

| Recommended | Stands only when | Otherwise |
|---|---|---|
| approve | score under 40, no missing fields, no data gaps, a record from every provider, no stage answered by the fallback model | refer |
| deny | score of at least 60, no missing fields | refer |
| refer | always | |

The rules can only move a decision to refer. They can never produce approve or deny, so a wrong or steered recommendation cannot approve a case that a rule refers. A rule is only as sound as the value it reads, and the 8 December revision below lists each value and how it is checked. The thresholds 40 and 60 are named constants. The three mock cases score 21, 80 and 55 and keep their expected decisions.

When a rule fires, the orchestrator writes refer to `decision` and the reasons to `decision_overrides`. The `recommendation` section keeps what the model said, so a reviewer sees both. The intake validation gate now rejects a reply whose `missing_fields` differs from the fields that are null, so the rule reads a checked list.

The record's own guardrails are stricter. Approve or deny needs a completed case with all four sections and every stage ok. The guardrails run on every save, because assigning to a field does not run them. `decision_overrides` defaults to empty, so older case files still load and `schema_version` stays 1.

**Revision, 8 December 2026 (rule inputs).** The review of the submission found two paths where a model reply still decided the outcome, so the sentence "a wrong or steered model answer cannot approve a risky case" was false. I had checked it against the recommendation reply only. Both paths are now closed in code, and the sentence above is reworded.

The first path was the enrichment lookup. Claims history and credit band were keyed on the full name alone, and that name was the intake model's copy. An intake reply naming Priya Shah on Marcus Bell's application gave his case her clean record, and a different Priya Shah born in 1961 got it too. Two changes close it:

- The intake gate receives the raw application and rejects a `full_name` or `date_of_birth` that is not one of its values. That is a failed attempt, so three of them refer the case before any lookup runs. The application is free-form, so the check walks every value and assumes no field name. A name matches whatever its case and spacing. A date must be written as an ISO date.
- The two per-person providers are keyed on name plus date of birth. An applicant missing either has no key and gets no record.

The second path was the approve rule. It read `data_gaps`, which the enrichment model writes, so a reply with an empty list approved an applicant with no claims or credit record. The orchestrator now works out the providers with no record from `enrichment.records`, which code writes, and an approve does not stand when any is missing. The `data_gaps` rule stays, because it can only add a refer.

These are the values the decision rules read:

| Value | Written by | How it is checked |
|---|---|---|
| recommended decision | recommendation model | one of three values, and every rule bounds it |
| `missing_fields` | intake model | the gate requires it to equal the fields that are null, and every other field to hold a value the application gives |
| `data_gaps` | enrichment model | not checked; it can only move an approve to refer |
| providers without a record | code, from `enrichment.records` | the lookup keys are the name, date of birth and postcode, and the gate checks all three against the application |
| `fallback_stages` | orchestrator, from attempt numbers that code assigns | not a model value |
| risk score | risk scoring model | its range, 0 to 100, and nothing else |

Two limits remain. The next revision closed two others, the postcode and the invented value:

- **The risk score is the model's judgment.** No code ties it to the records or to its own factor scores. A wrong low score together with an approve is not caught. Closing this needs score floors computed in code from the records, which is a design change.
- **The gate checks presence, not position.** A value counts when it appears anywhere on the application. An application with a non-ISO date of birth, or with the name split over two fields, fails the gate and is referred, which is the safe direction.

No prompt changed, so every `prompt_version` stays. The fixture's keys changed and its record ids and data did not, so `fixture_version` stays. The trace format is unchanged.

**Revision, 8 December 2026 (intake values).** Two of the limits above were paths to a wrong approve, and both are now closed at the intake gate.

The postcode keys the location hazard lookup and was the intake model's unchecked copy. A reply that copied Marcus Bell's application truthfully but gave a postcode with a lower theft rate got that area's record.

The second path went round the missing-fields rule. That rule fires on a null field, so a reply that stated a mileage the application omits had nothing null to list. Priya Shah's application without a mileage completed as approve.

The gate now checks every value in an intake reply that is not null. The application is free-form, so the check still walks every value and assumes no field name:

| Intake value | Passes when |
|---|---|
| name, postcode, vehicle make and model | some text on the application is the same, whatever its case and spacing |
| date of birth | some text on the application is that ISO date |
| licence years, vehicle year, estimated value, annual mileage | some number on the application is equal, so 14500 matches 14500.0 |
| coverage | some text on the application is a listed wording of that cover |

A value that fails is a failed attempt. Three of them refer the case before any lookup runs. The error names the field and never the value.

Coverage is an enum the model maps from free text, so it cannot be matched letter for letter. `_COVERAGE_WORDINGS` in `intake.py` lists the wordings a form may use for each cover, such as "third party only" and "fully comp". A cover the application does not ask for fails, and so does one swapped for another.

A yes or no on the application is not a number. Python treats true as equal to 1, and a ticked box must not stand in for one licence year.

A model reply can still decide these:

- **Which number goes where.** A number only has to appear somewhere on the application. A reply can copy the vehicle's value into the mileage, and the gate accepts it. Text has the same limit.
- **Dropping a value.** A reply can leave null a value the application gives. That lists the field as missing, which can only refer the case.
- **The risk score.** That limit is unchanged.

A value written another way fails the gate and the case is referred, which is the safe direction. Examples are a number written as text, the make and model in one string, a postcode without its space, and a cover wording that is not listed.

No prompt changed, so every `prompt_version` stays. The fixture and the trace format are unchanged. The three sample traces replay through the gate and reach their expected decisions.

## Budget

Cost per case is input tokens times the input price plus output tokens times the output price. The sum covers every call, failed and retried attempts included, because those are billed too. Each per-agent budget is for one successful attempt. Retries count against the per-case total only.

I do not guess the model's prices here. They go in a config file with the date I looked them up, and the cost column follows from them. `scripts/cost_report.py` fills the "actual" columns from the traces at Milestone 5.

| Agent | Token budget (in / out) | Latency budget | Cost budget | Actual tokens (in / out) | Actual latency | Actual cost |
|---|---|---|---|---|---|---|
| intake | 700 / 400 | 5 s | $0.0216 | 531 / 212 | 2.3 s | $0.0127 |
| enrichment | 900 / 500 | 5 s | $0.0272 | 652 / 400 | 4.4 s | $0.0212 |
| risk scoring | 1,200 / 1,000 | 5 s | $0.0496 | 948 / 792 | 7.8 s | $0.0393 |
| recommendation | 1,200 / 500 | 5 s | $0.0296 | 1,144 / 231 | 2.5 s | $0.0184 |
| **Per case** | **4,000 / 2,400** | **20 s** | **$0.1280** | 3,275 / 1,635 | 17.0 s | $0.0916 |

**Prices, 2 December 2026 (Milestone 5).** The deployment is `claude-fable-5-2`. Claude in Microsoft Foundry is billed through the Azure Marketplace at Anthropic's standard rates. For Fable 5.2 those are $8 per million input tokens and $40 per million output tokens, read from https://platform.claude.com/docs/en/about-claude/pricing on 2 December 2026. A US Data Zone deployment would add 1.1x. A Global Standard one does not.

The prices are in `src/underwriting/costs.py` with that date, and every trace entry now carries its `cost_usd`. The cost budget column is the token budget at those prices. The actual columns are the mean of the successful attempt across the three sample traces in `docs/sample_traces/`, printed by `scripts/cost_report.py`. The per-case row is the mean of the three case totals. The report marks a value over budget with `!`.

**Revision, 2 December 2026 (Milestone 2, risk scoring).** The risk scoring output budget was 600 tokens. The first live run of the agent was cut off at a 1,024-token cap. The second used a prompt that limits the reply to three to five factors with one-sentence notes, and it was billed 658 output tokens for about 1,175 characters of JSON. On this Foundry deployment, billed output tokens are about twice what the visible text suggests.

The notes and rationale make the score reviewable, so I kept them and raised the output budget to 1,000 and the per-case output total to 2,400. The code cap for the agent is 2,048 tokens. The cap only stops a runaway reply, and the budget is what the cost report measures against.

## The three cases

I wrote the expected decisions before the first live run, so they could not be fitted to the results.

| Case | Applicant | What the fixtures hold | Expected |
|---|---|---|---|
| `low-risk` | Priya Shah, 12 licence years, SW1A, 2020 Corolla, comprehensive, complete application | no claims, credit band B, medium theft and low flood area | approve |
| `high-risk` | Marcus Bell, 22 years old, 5 licence years, M14, 2022 BMW M3 at £55,000, 25,000 miles a year | three claims in five years with two at fault, credit band E, high theft area | deny |
| `borderline` | Elena Kowalski, EX2, 2015 Fiesta, third party, licence years and mileage not given | no claims record at all, credit unrated (thin file), high flood area | refer |

The first live run of `high-risk` was referred, where deny was expected. The model noticed that three claims in five years did not fit the one licence year the fixture originally gave, and asked for the record to be verified. I corrected the fixture to five licence years and kept the expected decision. The committed trace is from the second run.

**Revision, 3 December 2026 (wording).** Sentences shortened for the submission. No decision, number or date changed.
