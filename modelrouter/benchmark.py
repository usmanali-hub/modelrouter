"""Deterministic benchmark. Run: python3 -m modelrouter.benchmark

Setup (all synthetic/simulated, seeds fixed):
- 3,000 training tasks fit the difficulty estimator and the per-model
  quality predictor.
- 2,000 held-out in-distribution test tasks score every policy.
- 2,000 distribution-shifted tasks (harder, reasoning/coding-heavy,
  terse prompts) score the same fitted router to measure shift damage.
Outcomes are paired across policies: the same task-model pair always
passes or fails the same way, so differences are policy, not luck.
"""
from __future__ import annotations

from .estimator import DifficultyEstimator, QualityPredictor
from .evaluate import escalation_stats, floor_violation_rate, frontier, run_policy
from .models import default_models
from .router import (
    CascadeRouter,
    OracleRouter,
    QualityFloorRouter,
    baseline_policies,
)
from .tasks import generate_shifted_tasks, generate_tasks

SEED = 20270101
N_TRAIN = 3000
N_TEST = 2000
DEFAULT_FLOOR = 0.85
FLOORS = (0.70, 0.75, 0.80, 0.85, 0.90, 0.95)


def build(seed=SEED):
    models = default_models()
    train = generate_tasks(N_TRAIN, seed=seed)
    estimator = DifficultyEstimator().fit(train)
    predictor = QualityPredictor().fit(train, models, estimator, seed=seed)
    return models, train, estimator, predictor


def run_benchmark(seed=SEED):
    models, train, estimator, predictor = build(seed)
    test = generate_tasks(N_TEST, seed=seed + 1, start_id=100000)
    shifted = generate_shifted_tasks(N_TEST, seed=seed + 2, start_id=200000)

    baselines = [run_policy(p, test) for p in baseline_policies(models, seed=seed)]
    premium = baselines[0]
    router = run_policy(
        QualityFloorRouter(models, estimator, predictor,
                           quality_floor=DEFAULT_FLOOR, seed=seed),
        test, keep_decisions=True,
    )
    cascade = run_policy(
        CascadeRouter(models, estimator, predictor,
                      quality_floor=DEFAULT_FLOOR, seed=seed),
        test, keep_decisions=True,
    )
    oracle = run_policy(
        OracleRouter(models, quality_floor=DEFAULT_FLOOR, seed=seed), test
    )
    frontier_rows = frontier(test, models, estimator, predictor, FLOORS, seed=seed)

    # Distribution shift: same fitted router/cascade, shifted tasks.
    shift_baselines = [run_policy(p, shifted)
                       for p in baseline_policies(models, seed=seed)]
    shift_router = run_policy(
        QualityFloorRouter(models, estimator, predictor,
                           quality_floor=DEFAULT_FLOOR, seed=seed),
        shifted, keep_decisions=True,
    )
    shift_cascade = run_policy(
        CascadeRouter(models, estimator, predictor,
                      quality_floor=DEFAULT_FLOOR, seed=seed),
        shifted, keep_decisions=True,
    )

    return {
        "seed": seed,
        "models": models,
        "estimator": estimator,
        "predictor": predictor,
        "train": train,
        "test": test,
        "shifted": shifted,
        "baselines": baselines,
        "premium": premium,
        "router": router,
        "cascade": cascade,
        "oracle": oracle,
        "frontier": frontier_rows,
        "shift_baselines": shift_baselines,
        "shift_router": shift_router,
        "shift_cascade": shift_cascade,
        "estimator_mae_test": estimator.mae(test),
        "estimator_bias_test": estimator.bias(test),
        "estimator_mae_shifted": estimator.mae(shifted),
        "estimator_bias_shifted": estimator.bias(shifted),
        "calibration_error_test": predictor.calibration_error(
            test, models, estimator, seed=seed),
        "calibration_error_shifted": predictor.calibration_error(
            shifted, models, estimator, seed=seed),
        "floor_violation_test": floor_violation_rate(router.decisions, DEFAULT_FLOOR),
        "floor_violation_shifted": floor_violation_rate(
            shift_router.decisions, DEFAULT_FLOOR),
        "cascade_stats": escalation_stats(cascade.decisions),
        "shift_cascade_stats": escalation_stats(shift_cascade.decisions),
    }


def _row(result, premium):
    return (
        f"| {result.name} | ${result.mean_cost:.5f} | {result.pass_rate:.3f} | "
        f"{result.expected_quality:.3f} | {result.mean_latency_ms:.0f} ms | "
        f"{result.cost_saved_vs(premium) * 100:+.1f}% | "
        f"{result.quality_loss_vs(premium) * 100:+.1f} pts | "
        f"{result.escalation_rate * 100:.1f}% |"
    )


def format_report(r):
    premium = r["premium"]
    lines = []
    lines.append("modelrouter benchmark (synthetic tasks, simulated models, "
                 f"seed {r['seed']})")
    lines.append(f"train {len(r['train'])} tasks fit estimator+predictor; "
                 f"test {len(r['test'])} held-out tasks; "
                 f"shifted {len(r['shifted'])} tasks")
    lines.append("")
    lines.append("Simulated model profiles:")
    for m in r["models"]:
        caps = ", ".join(f"{t} {c:.2f}" for t, c in m.capability.items())
        lines.append(f"  {m.name}: ${m.cost_per_call:.4f}/call, "
                     f"{m.latency_ms:.0f} ms, capability {caps}")
    lines.append("")
    lines.append(f"Difficulty estimator: test MAE {r['estimator_mae_test']:.3f} "
                 f"(bias {r['estimator_bias_test']:+.3f}); "
                 f"shifted MAE {r['estimator_mae_shifted']:.3f} "
                 f"(bias {r['estimator_bias_shifted']:+.3f})")
    lines.append(f"Quality predictor calibration error (ECE): "
                 f"test {r['calibration_error_test']:.3f}, "
                 f"shifted {r['calibration_error_shifted']:.3f}")
    lines.append("")
    lines.append("In-distribution test results (cost saved / quality loss "
                 "are vs always-premium):")
    lines.append("| Policy | Mean cost/call | Pass rate | Expected quality | "
                 "Mean latency | Cost saved | Quality loss | Escalation |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for b in r["baselines"]:
        lines.append(_row(b, premium))
    lines.append(_row(r["router"], premium))
    lines.append(_row(r["cascade"], premium))
    lines.append(_row(r["oracle"], premium))
    lines.append("")
    lines.append(f"Router final-model mix: {r['router'].final_model_mix}")
    lines.append(f"Cascade final-model mix: {r['cascade'].final_model_mix}")
    lines.append(f"Floor violation (true pass prob < {DEFAULT_FLOOR}): "
                 f"router test {r['floor_violation_test'] * 100:.1f}%, "
                 f"shifted {r['floor_violation_shifted'] * 100:.1f}%")
    cs = r["cascade_stats"]
    lines.append(f"Cascade: escalation {cs['escalation_rate'] * 100:.1f}%, "
                 f"pass rate escalated {cs['pass_rate_escalated']:.3f} vs "
                 f"not escalated {cs['pass_rate_not_escalated']:.3f}")
    lines.append("")
    lines.append("Cost-quality frontier (quality floor sweep, in-distribution):")
    lines.append("| Floor | Mean cost/call | Pass rate | Expected quality | "
                 "Cost saved vs premium | Quality loss |")
    lines.append("|---|---|---|---|---|---|")
    for f, row in zip(FLOORS, r["frontier"]):
        lines.append(
            f"| {f:.2f} | ${row.mean_cost:.5f} | {row.pass_rate:.3f} | "
            f"{row.expected_quality:.3f} | {row.cost_saved_vs(premium) * 100:+.1f}% | "
            f"{row.quality_loss_vs(premium) * 100:+.1f} pts |"
        )
    # Matched-quality comparisons: same quality, what does routing cost?
    random_row = r["baselines"][2]
    low = r["frontier"][0]  # floor 0.70
    high = r["frontier"][-1]  # floor 0.95
    lines.append("")
    lines.append("Matched-quality comparisons:")
    lines.append(
        f"  floor 0.70 router pass {low.pass_rate:.3f} at ${low.mean_cost:.5f} vs "
        f"random pass {random_row.pass_rate:.3f} at ${random_row.mean_cost:.5f}: "
        f"{low.cost_saved_vs(random_row) * 100:.1f}% cheaper than random at "
        "the same pass rate"
    )
    lines.append(
        f"  floor 0.95 router expected quality {high.expected_quality:.3f} at "
        f"${high.mean_cost:.5f} vs always-premium expected quality "
        f"{premium.expected_quality:.3f} at ${premium.mean_cost:.5f}: only "
        f"{high.cost_saved_vs(premium) * 100:.1f}% saved when quality is "
        "matched to premium"
    )
    lines.append("")
    shift_premium = r["shift_baselines"][0]
    lines.append("Distribution shift (harder, reasoning/coding-heavy, terse "
                 "prompts; same fitted router):")
    lines.append("| Policy | Mean cost/call | Pass rate | Expected quality | "
                 "Mean latency | Cost saved | Quality loss | Escalation |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for b in r["shift_baselines"]:
        lines.append(_row(b, shift_premium))
    lines.append(_row(r["shift_router"], shift_premium))
    lines.append(_row(r["shift_cascade"], shift_premium))
    scs = r["shift_cascade_stats"]
    lines.append(f"Shifted cascade escalation: {scs['escalation_rate'] * 100:.1f}% "
                 f"(vs {cs['escalation_rate'] * 100:.1f}% in-distribution)")
    return "\n".join(lines)


def main():
    print(format_report(run_benchmark()))


if __name__ == "__main__":
    main()
