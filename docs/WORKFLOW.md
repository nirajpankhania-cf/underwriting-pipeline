# Working method: Zed, Claude agent, pstack

## 1. One-time setup

In Zed's terminal, inside your cloned repo. At Milestone 0 these commands ran on the starter zip; on a clone of the repo as it is now, skip the `unzip` line and everything after `pre-commit install`.

```
git checkout -b m0-scaffold                          # never work on main, even for the first commit
unzip ~/Downloads/underwriting-starter.zip -d .     # adjust the path to where you saved it
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]" -c constraints.txt
ruff check . && ruff format --check . && mypy && pyright && python scripts/check_tests.py && pytest
cp .env.example .env                                 # then fill in the three values

pre-commit install                                   # hooks now run on every commit

git add CLAUDE.md pyproject.toml .gitignore .env.example .pre-commit-config.yaml .github docs src tests
git status                                           # confirm .env is NOT listed
git commit -m "m0: add project scaffold, CI workflow and commit hooks"
git push -u origin m0-scaffold
```

Open a pull request on GitHub, wait for the green CI run, and squash-merge it. That is your first trip through the full loop.

Then set up the repo on GitHub, once:

| Setting | Where | Why |
|---|---|---|
| Protect `main`: require a pull request and require the `test` status check | Settings → Branches (or Rules) | Nothing unverified can reach `main`. The check only appears in the list after CI has run once |
| Allow squash merging only; automatically delete head branches | Settings → General → Pull Requests | One clean commit per branch on `main`; no stale branches |
| Secret scanning and push protection | Settings → Security (where your account offers it) | Stops a pushed key before it lands |

If the repo is empty and has no `main` yet, GitHub will make your first pushed branch the default. In that case create the repo with a README so `main` exists before you start.

## 2. First session with the Claude agent

Open the agent panel in Zed and start a Claude agent thread in this repo. Check three things before any work:

| Check | How | Expected |
|---|---|---|
| Model provider | `/status` | Microsoft Foundry |
| Project instructions loaded | Ask "what is the current milestone?" | "Milestone 0", from `CLAUDE.md` |
| pstack available | `/plugin`, then type `/pstack` and look at the suggestions | One pstack plugin; note the exact command names |

If the `/pstack:` commands do not appear in Zed's agent panel, open Zed's terminal and run `claude` there instead. That is the full Claude Code interface and will have every plugin command. Everything below works the same either way.

If your port has a one-time setup command (commonly `/pstack:setup-pstack`), run it now.

## 3. The loop for every branch

One branch has one purpose. A milestone is often several branches; the full list is in section 10 of `docs/PLAN.md`.

1. **Branch from fresh main.** `git checkout main && git pull && git checkout -b m2-intake-agent`
2. **Fresh context.** `/clear`. `CLAUDE.md` and `docs/PLAN.md` carry everything the agent needs, and a clean thread stops earlier work leaking into the next step.
3. **State the goal.** `/pstack:poteto-mode` followed by the prompt from section 4. pstack picks a playbook from the goal.
4. **Read its plan before it codes.** If it proposes anything beyond this branch's purpose, say no. This is the most common way the staged build gets lost.
5. **Run it yourself.** `ruff check . && ruff format --check . && mypy && pyright && python scripts/check_tests.py && pytest`, plus `pytest -m slow` when the branch has slow tests. Read the live output: "reasonable" is your judgment, not the agent's.
6. **Read the diff.** `git diff main`. You have to explain this code in a PDF. If you cannot explain a line, ask the agent or have it simplified.
7. **Screenshot** what section 5 lists, while it is on screen.
8. **Commit.** The agent makes small commits on the branch as it goes, following the Git rules in `CLAUDE.md`. Check them with `git log --oneline main..` and make sure each message says what and why.
9. **Push and open a pull request.** You do this, not the agent. Fill in the template honestly.
10. **Green CI, then squash-merge.** Edit the squash commit title to `m2: add intake agent with unit and live tests` style. The branch is deleted automatically.
11. **Sync.** `git checkout main && git pull`. If the branch completed a milestone, the "Current milestone" line in `CLAUDE.md` should have been updated in that pull request.

Git hygiene, and the reason for each rule:

| Rule | Reason |
|---|---|
| Never commit to `main`; the hook and branch protection both enforce it | `main` always passes CI, so the submitted state is always a working one |
| One purpose per branch and pull request | A small diff is one you can actually review and explain, and the history shows the staged build |
| Design document merged before any implementation | Timestamped proof for the "designed before implementation" rubric line |
| Stage files by name, read `git diff --staged` | Keeps keys, trace output and stray files out of history, where they are hard to remove |
| Squash-merge | Fix-up commits stay on the branch; `main` reads as one line per step |
| No `--no-verify`, no force-push, no rewriting pushed commits | A bypassed check is the one that would have caught the problem; rewritten history destroys the evidence trail |
| Undo with `git revert` in a new pull request | The mistake and its fix both stay visible |
| Tag the submitted commit `v1.0-submission` | The graded state is unambiguous |

If a hook blocks a commit, read its message and fix the cause. If it fixed a file for you (trailing whitespace, formatting), stage the file again and commit again.

Which pstack workflow, when (names vary a little between ports):

| Situation | Workflow |
|---|---|
| Normal milestone work | default `poteto-mode` with a goal |
| Milestone 1 design discussion | the design/architect playbook |
| A test fails and the cause is not obvious | the bug root-cause playbook |
| Before merging Milestone 6 (17 rubric points) | the diff review playbook ("interrogate") |
| Racing several candidate solutions ("arena") | avoid: all candidates run on the same model, so you pay several times for little variety |

## 4. Prompts for each milestone

Paste after `/pstack:poteto-mode`. Each assumes the agent has read `CLAUDE.md`.

**M0, setup verified**
> Milestone 0. Write `scripts/hello_foundry.py`: load `.env`, create `AnthropicFoundry(max_retries=0)`, send one short message to the model named in `UNDERWRITING_MODEL`, and print the reply, input tokens, output tokens, and elapsed milliseconds. Do not read or print `.env` yourself. Nothing else.

Run it yourself. If it prints a reply and three numbers, Foundry works for your own code.

**M1, state design** (the agent drafts the decision and builds the models; you review both)

Two branches, one prompt each. Merge `m1-design-doc` (only `docs/DESIGN.md`) first, then do the models on `m1-state-models` in a new thread, so the history shows design before implementation.

On `m1-design-doc`:
> Milestone 1, design doc only. Write `docs/DESIGN.md` for me to review. Base it on section 3 and the budget table in section 4 of `docs/PLAN.md`. Cover: the state decision (shared case record that only the orchestrator reads and writes), why not pure message passing, the reads/writes table per agent, what happens to the record on failure, and the per-agent token and latency budget with the "actual" columns left blank. Leave the cost budget as "from prices"; do not guess the model's prices. Keep it to about one page, in plain first-person prose, since it gets screenshotted for the PDF. Before writing, ask me any questions where the plan leaves a real gap. No code, no other files.

Read the document before merging. It is the graded design decision and you have to be able to explain it.

On `m1-state-models`:
> Milestone 1, state models. Read `docs/DESIGN.md`. Create `src/underwriting/state.py` with the case record and the per-agent input and output models, plus tests that the models validate and reject bad data. No agents, no orchestration. Update the "Current milestone" line in `CLAUDE.md` to Milestone 2.

Two branches: merge `m1-design-doc` (only `docs/DESIGN.md`) first, then do the models on `m1-state-models`, so the history shows design before implementation.

**M2, four standalone agents** (one branch and one prompt per agent, in order)
> Milestone 2, intake agent only. Create a minimal `call_llm` in `llm.py` (one call, parse JSON into a Pydantic model, return the parsed output with token counts; no retry and no tracing yet), a fake client in `tests/conftest.py`, and `agents/intake.py` as a standalone function with typed input and output. Add a unit test with a hardcoded personal auto application and a canned model reply, a test that a malformed reply raises, and one `@pytest.mark.slow` test using the same hardcoded input. No orchestration and no other agents.

Repeat for enrichment (add the fixture lookup data), risk scoring, and recommendation, replacing the agent name. Each is tested with a hand-written input, not another agent's output.

**M3, connect two agents with tracing and logging**
> Milestone 3. Create `tracing.py`, `logging_setup.py`, and `pipeline.py`. The orchestrator runs intake then enrichment through the case record, as in `CLAUDE.md` rule 2. Every model attempt writes a trace entry with all fields in rule 6, and stages emit the structlog events in section 5 of the plan. Add a pipeline test on the fake client asserting two trace entries with every field present, and a pretty-printer for a trace file. Do not add risk scoring or recommendation.

**M4, add the remaining two** (two separate prompts)
> Milestone 4. Add risk scoring to the pipeline, nothing else. Extend the pipeline test to three trace entries and check the risk agent's `input_source`.

Then the same for recommendation, including the code-level range check on the risk score.

**M5, three live cases and cost**
> Milestone 5. Add three contrasting synthetic personal auto applications to fixtures (clearly low risk, clearly high risk, borderline or incomplete), `scripts/run_case.py` to run one live and print its trace, and `scripts/cost_report.py` to read trace files and print tokens, cost, and latency per agent and per case next to the budget in `docs/DESIGN.md`. Prices come from a config file that I will fill in.

Run the three cases yourself, copy the traces to `docs/sample_traces/`, and write the Part 4 analysis yourself from the report.

**M6, failure handling**
> Milestone 6. Implement rule 9 of `CLAUDE.md` and the Milestone 6 design in the plan: per-call timeout, 3 attempts with 1 s then 2 s backoff, `AgentFailure`, orchestrator escalation to refer-to-human. Add `--inject-timeout <agent>` to `run_case.py`. Tests on fakes: fails once then succeeds (recovers, two trace entries); always times out in risk scoring (three trace entries, case referred, escalation reason present, no risk score written, recommendation agent not called, no exception escapes). Backoff waits must be skippable in tests so the suite stays fast.

Then run the review playbook on the diff, asking specifically: "is there any path where an upstream failure still produces approve or deny?"

**M7, submit**
> Milestone 7. Check the repo against the deliverable list in section 13 of the plan and tell me anything missing. Do not change code unless a check fails.

## 5. Screenshots to capture as you go

| PDF item | From | What to capture |
|---|---|---|
| 1. State design and rationale | M1 | `docs/DESIGN.md` |
| 2. Agent unit tests and passing output | M2 | Each of the four test files, then `pytest -v` in the terminal; also `pytest -m slow -v` |
| 3. Pipeline code and state mechanism | M4 | `pipeline.py` and `state.py` |
| 4. Tracing implementation | M3 | `tracing.py` and the trace call inside `llm.py` |
| 5. Three full traces | M5 | Pretty-printed trace for each case |
| 6. Cost and latency analysis | M5 | `cost_report.py` output and your written analysis |
| 7. Failure, handling code, output | M6 | The injection code, the retry and escalation code, and the `--inject-timeout` terminal run |
| 8. Passing pipeline run | M7 | Green GitHub Actions run on the final commit |

Before submitting, check every screenshot for the API key, the resource name, and the endpoint URL.
