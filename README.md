# modelrouter

Cheapest model that still passes quality: a difficulty estimator and per-model quality predictor route each task to the cheapest simulated model predicted to clear a quality floor, with an optional confidence cascade that escalates to the premium tier — scored against always-premium, always-cheapest, and random baselines, including a measured distribution-shift failure case. Python standard library only.

**Everything here is synthetic and simulated.** Tasks are seeded feature vectors with a hidden difficulty, not real prompts. The four model profiles (nano / mini / mid / premium) are invented, with invented costs, latencies, and per-task-type capabilities; pass/fail outcomes are drawn from those capabilities. The numbers below describe routing-policy behaviour in a setting where ground truth is known. They say nothing about any real model.

## How it works

1. **Simulated models** (`modelrouter/models.py`) — four tiers spanning an ~83x cost range ($0.0003 to $0.025 per call, 180 ms to 1800 ms mean latency), each with a capability score per task type (classification, extraction, summarization, reasoning, coding). True pass probability is a logistic in capability minus difficulty. Cheap tiers are weakest exactly where it hurts (nano reasoning capability 0.42, coding 0.38) and the most overconfident in the confidence they emit.
2. **Synthetic tasks** (`modelrouter/tasks.py`) — seeded generation: a task type, a hidden difficulty, and four observable features (log length, rare-word rate, numeric density, instruction count) that rise with difficulty plus per-type offsets and noise. Default mix is 30% classification / 25% extraction / 20% summarization / 15% reasoning / 10% coding, mean difficulty ~0.43. Outcomes and emitted confidence are keyed by (seed, task, model), so every policy faces the *same* pass/fail for the same task-model pair: comparisons are paired, not luck.
3. **Difficulty estimator** (`modelrouter/estimator.py`) — ridge regression from observable features plus task type to difficulty, fitted on 3,000 labelled training tasks (normal equations, hand-written Gaussian elimination). Test MAE 0.074, bias -0.002.
4. **Quality predictor** (same file) — per (model, task type), a two-parameter logistic regression `logit P(pass) = a + b * estimated_difficulty`, fitted by gradient descent on simulated training outcomes (every training task run through every model in simulation). Calibration error (ECE) 0.021 on test. This fitted predictor is the router's only view of model quality.
5. **Routing policies** (`modelrouter/router.py`) — `QualityFloorRouter` picks the cheapest model whose *predicted* pass probability clears the floor (default 0.85); if none clears it, the highest-predicted model. `CascadeRouter` starts at the cheapest model predicted to clear a relaxed floor (floor - 0.15) and escalates straight to premium if the emitted confidence is below 0.75, paying for both calls. Baselines: always-premium, always-nano (cheapest), uniform random. `OracleRouter` uses true pass probabilities and is an upper bound, not a deployable policy.

## Results

Held-out test split (2,000 tasks, seed 20270101; estimator and predictor fitted on a separate 3,000). Fully deterministic: rerunning reproduces every number.

| Policy | Mean cost/call | Pass rate | Expected quality | Mean latency | Cost saved vs premium | Quality loss vs premium | Escalation |
|---|---|---|---|---|---|---|---|
| always-premium | $0.02500 | 0.936 | 0.940 | 1800 ms | — | — | 0.0% |
| always-nano | $0.00030 | 0.755 | 0.754 | 180 ms | 98.8% | 18.1 pts | 0.0% |
| random | $0.00769 | 0.848 | 0.865 | 773 ms | 69.2% | 8.9 pts | 0.0% |
| router (floor 0.85) | $0.00353 | 0.893 | 0.898 | 479 ms | 85.9% | 4.3 pts | 0.0% |
| cascade (floor 0.85) | $0.00601 | 0.890 | 0.880 | 634 ms | 75.9% | 4.6 pts | 20.4% |
| oracle (floor 0.85) | $0.00555 | 0.903 | 0.903 | 583 ms | 77.8% | 3.3 pts | 0.0% |

Router final-model mix: nano 43.5%, mini 30.8%, mid 17.0%, premium 8.7%.

Reading the numbers honestly:

- **The headline saving is bought with quality.** At floor 0.85 the router saves 85.9% of always-premium cost but loses 4.3 pass-rate points (0.893 vs 0.936). At matched quality the saving mostly evaporates: floor 0.95 matches premium's expected quality (0.940 vs 0.940) and saves only 6.8%. Routing is a dial for trading quality for cost, not a free lunch — the frontier below is the real result.
- **The floor is not actually held per task.** 21.8% of routed tasks end on a model whose *true* pass probability is below the 0.85 floor, because difficulty estimation noise (MAE 0.074) pushes some hard tasks under the line. The router is even cheaper than the oracle ($0.00353 vs $0.00555) precisely because it violates the floor the oracle respects; its lower pass rate is the receipt.
- **The cascade loses in-distribution.** It costs 70% more than the plain router ($0.00601 vs $0.00353) for a slightly *lower* pass rate (0.890 vs 0.893), escalating on 20.4% of tasks. Emitted confidence (true probability + overconfidence bias + noise, sd 0.13) is too weak a signal to pay for a second call when the estimator is already calibrated. Escalated tasks pass at 0.809 vs 0.911 for non-escalated — escalation fires on genuinely harder tasks, but premium cannot fully rescue them.
- **Against random, routing is decisive at matched quality:** floor 0.70 passes 0.849 at $0.00090 vs random's 0.848 at $0.00769 — 88.3% cheaper at the same pass rate. The value is in *which* tasks get the expensive model, not in spending less overall.

### Cost-quality frontier

| Quality floor | Mean cost/call | Pass rate | Expected quality | Cost saved vs premium | Quality loss |
|---|---|---|---|---|---|
| 0.70 | $0.00090 | 0.849 | 0.838 | 96.4% | 8.7 pts |
| 0.75 | $0.00115 | 0.861 | 0.851 | 95.4% | 7.6 pts |
| 0.80 | $0.00189 | 0.878 | 0.871 | 92.4% | 5.8 pts |
| 0.85 | $0.00353 | 0.893 | 0.898 | 85.9% | 4.3 pts |
| 0.90 | $0.00725 | 0.922 | 0.922 | 71.0% | 1.4 pts |
| 0.95 | $0.02330 | 0.935 | 0.940 | 6.8% | 0.1 pts |

The knee is around floor 0.90: 71.0% saved for 1.4 points. Past that, cost explodes toward premium because most tasks need the top tier to *predict* 0.95.

### Distribution shift (measured failure case)

Same fitted router, 2,000 shifted tasks: harder (mean difficulty up), mix tilted to reasoning/coding (70% vs 25% in training), and terse prompts whose features understate difficulty by construction.

| Policy | Mean cost/call | Pass rate | Expected quality | Cost saved vs premium | Quality loss | Escalation |
|---|---|---|---|---|---|---|
| always-premium | $0.02500 | 0.849 | 0.844 | — | — | 0.0% |
| always-nano | $0.00030 | 0.392 | 0.390 | 98.8% | 45.7 pts | 0.0% |
| random | $0.00785 | 0.637 | 0.642 | 68.6% | 21.2 pts | 0.0% |
| router (floor 0.85) | $0.00517 | 0.726 | 0.711 | 79.3% | 12.3 pts | 0.0% |
| cascade (floor 0.85) | $0.01862 | 0.795 | 0.793 | 25.5% | 5.3 pts | 69.2% |

What breaks, in order: estimator bias goes from -0.002 to **-0.309** (MAE 0.074 → 0.309) because terse prompts look easy; predictor calibration error goes 0.021 → **0.191**; floor violations go 21.8% → **74.7%**; router quality loss vs premium nearly triples (4.3 → 12.3 pts) while it still reports saving 79.3% — the cost dashboard looks fine while quality silently drops. The cascade is the insurance that pays out here: escalation jumps 20.4% → 69.2% (confidence, unlike the feature-based estimator, reacts to the actual task), quality loss is held to 5.3 pts, but the saving collapses to 25.5% and mean latency rises to 1580 ms, near premium's 1800 ms. Under shift you keep quality or keep the saving, not both.

Reproduce: `python3 -m modelrouter.benchmark` (prints all tables above).

## Failure modes

- **Distribution shift / miscalibration** (measured above): the estimator trusts surface features; when prompts get terser and harder, it underestimates difficulty by 0.31 on average and the router systematically under-routes. Nothing in the router detects this — no drift monitor, no recalibration, no abstention. A production version needs outcome logging and periodic refits, or the saving is fictional.
- **Floor violations from estimation noise:** even in-distribution, 21.8% of tasks land below the true floor. A predicted-probability floor is a statement about the estimate, not a guarantee; holding a true floor needs a safety margin (route at floor + margin), which the frontier shows is expensive.
- **Confidence is a weak escalation signal:** cheap models are overconfident by construction (+0.08 bias for nano) and confidence noise (sd 0.13) means many failures emit high confidence and never escalate, while some passes escalate wastefully. In-distribution the cascade is strictly worse than the router it wraps.
- **Binary pass/fail quality:** real quality is graded (partially correct, style, safety), and a floor on P(pass) ignores *how bad* failures are. A cheap model failing catastrophically and one failing gracefully look identical here.
- **Cost is per call, not per token:** real pricing scales with input/output length, and output length varies by model and task. Long-output tasks would change the tier economics; latency here is a fixed mean per tier, with no tail, queueing, rate limits, or retries.
- **Synthetic, single-author simulation:** capabilities, difficulty distribution, feature signal, and confidence noise were all chosen by the same author, and the estimator's feature family matches the generator's. Real difficulty signals (prompt semantics) are weaker and messier, real model quality varies within a task type in ways a capability scalar cannot express, and the ~83x cost span is assumed, not measured. Treat the frontier shape as the finding, not the exact percentages.
- **No per-task value:** every task counts equally. Routing a low-stakes task and a contract-review task at the same floor is wrong in both directions; the floor should be set by failure cost, which this simulation does not model.

## Design decisions

- **Paired outcomes:** pass/fail and confidence are keyed by (seed, task, model), so policies are compared on identical luck. Without this, 2,000-task pass-rate differences of ~1 point would be partly sampling noise between policies.
- **Predictor fitted on estimated difficulty, not true difficulty:** the router only ever sees estimates, so the logistic is fitted on the same noisy input it will get at route time. Fitting on true difficulty would overstate calibration and hide the floor-violation rate.
- **Baselines next to every number:** always-premium (quality ceiling, cost ceiling), always-cheapest (cost floor, quality floor), random (what uninformed mixing buys), plus an oracle upper bound. The router's claim is only meaningful between those posts, and the matched-quality comparisons (vs random, vs premium) are reported alongside the headline saving.
- **Cascade escalates straight to premium, not one tier up:** one-tier escalation would need a second confidence check and pays up to three calls; straight-to-premium bounds the cost at cheap + premium and makes the insurance interpretation clean. The margin (0.15) and threshold (0.75) are fixed a priori, not tuned on the test split — which is part of why the in-distribution cascade result is honestly bad.
- **Standard library only:** ridge regression via normal equations and logistic regression via gradient descent are ~100 lines total at this size; no numpy/sklearn dependency keeps the repo runnable anywhere and the maths inspectable.

## How to run

```bash
python3 -m modelrouter demo        # route 12 synthetic tasks, show decisions
python3 -m modelrouter benchmark   # full deterministic benchmark (tables above)
python3 examples/demo.py           # same demo via the examples folder
python3 -m unittest discover -s tests -v   # 81 tests
```

No dependencies; Python >= 3.10. MIT licensed.
