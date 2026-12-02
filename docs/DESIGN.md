# State design

Written 1 December 2026, before any agent or orchestration code exists. The pipeline is a fixed chain of four agents for personal auto: intake, enrichment, risk scoring, recommendation.

## The decision

I keep one shared case record per application. It is a Pydantic model held in memory and saved to `cases/<case_id>.json` after every stage, so the file on disk is always the latest complete picture of the case. Only the orchestrator reads or writes it.

The agents never see the record. Before each stage the orchestrator builds a small typed input holding only the sections that agent may read, listed in the table below. The agent returns a typed output. The orchestrator validates it, then writes it into the agent's own section. Each section is written once, by one author. That validation is the programmatic gate between steps that "Building Effective Agents" describes for prompt chaining.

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
| orchestrator | all | `status`, `stage_status`, `decision`, `escalation` |

## What happens to the record on failure

A timeout, a connection error, or output that fails validation (including a risk score outside 0 to 100) is a failed attempt, retried up to three attempts with backoff. If the third attempt fails, the orchestrator marks that stage failed, marks every later stage skipped, sets `status` to escalated, fills `escalation` with the failed stage, the error, and the attempt count, sets `decision` to refer, and saves. Every section completed before the failure stays on the record. No risk score is written and the recommendation agent is not called.

The final `decision` belongs to the orchestrator. On success it copies the recommendation agent's decision. On escalation it writes refer. The recommendation section stays single-author, and a reader has one field to check. The rule that an upstream failure can never produce approve or deny lives in code, not in a prompt.

Missing required fields are not a failure. Intake records them in `missing_fields` and the chain continues, so the incomplete mock case exercises every agent. A code-level rule in the recommendation stage refers the case when required fields are missing.

## Budget

Cost per case is input tokens times the input price plus output tokens times the output price, summed over every call including failed and retried attempts, because those are billed too. Each per-agent budget is for one successful attempt. Retries count against the per-case total only. The Fable 5-1 prices are not guessed here. They go in a config file with the date I looked them up, and the cost column follows from them. The "actual" columns are filled at Milestone 5 from the traces by `scripts/cost_report.py`.

| Agent | Token budget (in / out) | Latency budget | Cost budget | Actual tokens | Actual latency | Actual cost |
|---|---|---|---|---|---|---|
| intake | 700 / 400 | 5 s | from prices | | | |
| enrichment | 900 / 500 | 5 s | from prices | | | |
| risk scoring | 1,200 / 1,000 | 5 s | from prices | | | |
| recommendation | 1,200 / 500 | 5 s | from prices | | | |
| **Per case** | **4,000 / 2,400** | **20 s** | from prices | | | |

**Revision, 2 December 2026 (Milestone 2, risk scoring).** The risk scoring output budget was 600 tokens. The first live run of the agent was cut off at a 1,024-token cap, and the second, with a prompt that limits the reply to three to five factors with one-sentence notes, was billed 658 output tokens for about 1,175 characters of JSON. On this Foundry deployment, billed output tokens run at roughly twice what the visible text suggests. Rather than squeeze the notes and rationale that make the score reviewable, the output budget is raised to 1,000 and the per-case output total to 2,400. The code cap for the agent is 2,048 tokens; it only stops a runaway reply, and the budget is what the cost report measures against.
