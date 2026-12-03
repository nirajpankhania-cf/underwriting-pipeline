# Cost and latency analysis

Written 2 December 2026 from the three traces in `docs/sample_traces/`, after Milestone 5. The retry paragraphs were revised on 3 December 2026 for the fallback model and the later failure changes. Every measured number below is printed by `scripts/cost_report.py docs/sample_traces` or read from the trace entries it reports on; nothing is typed from memory. Numbers worked out from those are marked as arithmetic. Prices are those recorded in `src/underwriting/costs.py`: the `claude-fable-5-2` deployment on Microsoft Foundry, billed at $8 per million input tokens and $40 per million output tokens. All three cases ran once each with no retries, so every case is exactly four calls.

## The report

```
prices as of 2026-12-02 (USD per million tokens): claude-fable-5-2: in $8.00 / out $40.00

case borderline  model=claude-fable-5-2  env=local-live
agent          in (budget)   out (budget)  latency (budget)  cost (budget)         attempts
intake         518  (700)    228  (400)    2.5s  (5.0s)      $0.0133  ($0.0216)           1
enrichment     614  (900)    429  (500)    4.1s  (5.0s)      $0.0221  ($0.0272)           1
risk_scoring   907  (1200)   864  (1000)   8.4s! (5.0s)      $0.0418  ($0.0496)           1
recommendation 1115  (1200)  268  (500)    2.6s  (5.0s)      $0.0196  ($0.0296)           1
case total     3154  (4000)  1789  (2400)  17.6s  (20.0s)    $0.0968  ($0.1280)           4

case high-risk  model=claude-fable-5-2  env=local-live
agent          in (budget)   out (budget)  latency (budget)  cost (budget)         attempts
intake         536  (700)    239  (400)    2.7s  (5.0s)      $0.0138  ($0.0216)           1
enrichment     671  (900)    582! (500)    7.2s! (5.0s)      $0.0286! ($0.0272)           1
risk_scoring   1006  (1200)  827  (1000)   8.4s! (5.0s)      $0.0411  ($0.0496)           1
recommendation 1187  (1200)  279  (500)    2.9s  (5.0s)      $0.0207  ($0.0296)           1
case total     3400  (4000)  1927  (2400)  21.2s! (20.0s)    $0.1043  ($0.1280)           4

case low-risk  model=claude-fable-5-2  env=local-live
agent          in (budget)   out (budget)  latency (budget)  cost (budget)         attempts
intake         540  (700)    169  (400)    1.9s  (5.0s)      $0.0111  ($0.0216)           1
enrichment     671  (900)    188  (500)    1.8s  (5.0s)      $0.0129  ($0.0272)           1
risk_scoring   932  (1200)   686  (1000)   6.6s! (5.0s)      $0.0349  ($0.0496)           1
recommendation 1129  (1200)  146  (500)    1.9s  (5.0s)      $0.0149  ($0.0296)           1
case total     3272  (4000)  1189  (2400)  12.2s  (20.0s)    $0.0737  ($0.1280)           4

mean per agent across 3 cases (successful attempt only)
agent          in (budget)   out (budget)  latency (budget)  cost (budget)         attempts
intake         531  (700)    212  (400)    2.3s  (5.0s)      $0.0127  ($0.0216)           1
enrichment     652  (900)    400  (500)    4.4s  (5.0s)      $0.0212  ($0.0272)           1
risk_scoring   948  (1200)   792  (1000)   7.8s! (5.0s)      $0.0393  ($0.0496)           1
recommendation 1144  (1200)  231  (500)    2.5s  (5.0s)      $0.0184  ($0.0296)           1
```

## What the three cases cost

| Case | Decision | Tokens in / out | Latency | Cost |
|---|---|---|---|---|
| low-risk | approve | 3,272 / 1,189 | 12.2 s | $0.0737 |
| high-risk | deny | 3,400 / 1,927 | 21.2 s | $0.1043 |
| borderline | refer | 3,154 / 1,789 | 17.6 s | $0.0968 |
| **mean** | | **3,275 / 1,635** | **17.0 s** | **$0.0916** |

The budget of $0.128 per case holds with room to spare: the mean is 72 percent of it and the dearest case 81 percent. Tokens came in under budget too, at 82 percent of the input budget and 68 percent of the output budget. The token guesses made before any agent existed were therefore slightly generous but the right shape.

Output tokens are what cost money. They are a third of the tokens but 71 percent of the bill, because an output token costs five times an input token. Risk scoring, which writes the longest reply (three to five scored factors and a rationale), is 39 to 47 percent of each case's cost on its own. Intake and recommendation are cheap because they write little. The input side grows down the chain as expected, from about 530 tokens at intake to about 1,140 at recommendation, since each stage is sent the sections before it; that growth is visible but not expensive.

The cases differ in the way they should. The clean case is the cheapest and fastest because every agent has less to say: no gaps, no adverse findings, a short rationale. The borderline case costs 31 percent more and the high risk case 41 percent more, because the enrichment and risk agents have more findings and caveats to write. Their enrichment replies are 429 and 582 output tokens against 188, and their risk scoring replies 864 and 827 against 686. In these three cases, cost tracks how much there is to explain, not the decision itself.

## Where the time goes

Latency is the budget that failed. Risk scoring took 6.6 to 8.4 s in every case against a 5 s budget, and the high risk case's enrichment call took 7.2 s. The whole high risk case took 21.2 s against the 20 s budget.

The cause is in the same column as the cost: output length. The three risk scoring calls wrote 686 to 864 output tokens in 6.6 to 8.4 s, about 100 tokens per second, and those times include the network round trip. The 5 s per-agent budget was set before I knew the model's output rate; at that rate it was never achievable for an agent that is asked to write 800 tokens. Input size barely matters at these lengths: recommendation reads twice the input of intake, writes about as much, and takes 2.5 s against 2.3 s.

The fix is a choice, not a mystery. Either the risk scoring output budget is wrong and should be cut (fewer factors, one-line notes) or the latency budget is wrong and should be 10 s for that agent and about 25 s per case. Cutting the reply saves less than risk scoring's 43 percent share of the mean case suggests: its output tokens are 35 percent of the mean case cost ($0.032 of $0.092), so halving the reply would save about 17 percent (arithmetic). I would change the budget, not the prompt. The factor notes and rationale are what make a score reviewable by the underwriter the pipeline refers cases to, and the overnight batch described below does not care about ten seconds. I have left the budget table in `docs/DESIGN.md` as it was written so the comparison stays honest; that revision would be a dated note in the same place.

## Is it fast enough

My threshold for an interactive quote form is about ten seconds, which is already generous. No case met it: the fastest was 12.2 s and the slowest 21.2 s, and four sequential model calls cannot be made faster than the sum of their replies. So this pipeline is not a real-time system. For an overnight batch the threshold is whether the night is long enough, and the arithmetic below says it is.

## Scaling to 1,000 cases a night

| | Cost | Wall-clock time |
|---|---|---|
| One case | $0.09 | 17 s |
| 1,000 cases, one at a time | $92 | 4.7 hours |
| 1,000 cases, 10 at a time | $92 | 28 minutes |
| 1,000 cases, 50 at a time | $92 | 6 minutes |

The table is arithmetic on the mean case; no batch was run. Cost does not change with concurrency; only time does. The conclusion turns on latency, as expected: a thousand cases one at a time take 4.7 hours, more than half of an eight-hour night, while ten concurrent workers finish inside half an hour. The limit on concurrency is the Foundry rate limit for the deployment, not the code. In the integration pattern this is a queue: cases are placed on it as they arrive, a fixed number of workers pull from it at a rate the deployment can sustain, and the total run time is the queue length times the mean case time divided by the number of workers.

## What retries add

None of the three traces contains a retry, so everything in this section is arithmetic on the limits in the code and the measured means, not a measurement.

A stage gets three attempts on Foundry, with a 1 s wait after the first and 2 s after the second. With `UNDERWRITING_FALLBACK=1`, a stage whose three attempts fail gets three more on the fallback model, numbered 4 to 6, with no wait before attempt 4 and the same 1 s and 2 s after. A request the host rejects (a 4xx status other than 408, 409 or 429, such as a bad key) makes one attempt and escalates at once, with no wait and no fallback, so it adds almost nothing. A stage that runs out of attempts ends the case, so at most one stage per case escalates.

The slowest failure is a timeout: each attempt waits up to `TIMEOUT_SECONDS`, 30 s, in `src/underwriting/llm.py`. The SDKs apply the 30 s to each phase of a request, so these figures assume the connection itself is quick. The worst case for time is every failed attempt timing out:

| Worst case | Fallback off | Fallback on |
|---|---|---|
| One stage, answered on its last attempt | 63 s (2 × 30 s + 3 s) | 156 s (5 × 30 s + 6 s) |
| One stage, escalated | 93 s (3 × 30 s + 3 s) | 186 s (6 × 30 s + 6 s) |
| One case, three stages answered on their last attempt and the fourth escalated | 282 s | 654 s |

These are waits on failed attempts; the replies that do arrive come on top. A case that hits the last row takes about 5 minutes with the fallback off and about 11 minutes with it on, against 17 s for the mean case. Ten workers have 80 worker-hours in an eight-hour night and the normal load is 4.7 hours, so about 400 of the 1,000 cases could hit the 11-minute worst case before the night runs out. The traces give no failure rate. Four cases in ten failing that way would mean the deployment was down, so the overnight conclusion holds.

The worst case for cost is a different one. A timed-out attempt records no tokens, so the report counts it as free; whether Foundry bills a request the client gave up on is not measured here. A reply that fails the gate is billed in full. If risk scoring fails the gate twice at its mean length and passes on the third attempt, the case costs about $0.17 in total: the mean case, $0.0916, plus two extra attempts at $0.0393, with about 19 s more of reply time and backoff. The dearest failed attempt is a reply cut off at the agent's `max_tokens`: 1,024 output tokens for intake and enrichment and 2,048 for risk scoring and recommendation, or $0.045 to $0.091 at the mean input. One capped failure at each of the four stages costs $0.27. A case in which every stage failed twice at its cap before passing would cost about $0.64, seven times the mean. With the fallback on, every stage could fail three times at its cap and still complete on the fallback model, which `src/underwriting/costs.py` prices at $0, so the bound rises to about $0.82.

## Could any step run in parallel

Not within a case. Each agent reads the previous agent's section of the case record, so the chain is sequential by necessity, and the trace shows the input growing stage by stage for that reason. The one real option is inside enrichment: its three lookups (claims history, credit band, location hazard) are independent of each other and could run concurrently. In this build they are a fixture read that takes no measurable time, so there is nothing to gain; against real provider APIs with their own latencies it is the lever I would pull first if a real-time target ever mattered. Across cases, parallelism is free and is the whole answer to the batch question above.
