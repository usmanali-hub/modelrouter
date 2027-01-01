"""CLI demo: route a handful of synthetic tasks and show the decisions,
or run the full benchmark.

  python3 -m modelrouter demo
  python3 -m modelrouter benchmark
"""
from __future__ import annotations

import argparse

from .benchmark import DEFAULT_FLOOR, SEED, build, format_report, run_benchmark
from .router import CascadeRouter, QualityFloorRouter
from .tasks import generate_tasks


def demo(n=12, floor=DEFAULT_FLOOR, seed=SEED):
    models, _train, estimator, predictor = build(seed)
    router = QualityFloorRouter(models, estimator, predictor,
                                quality_floor=floor, seed=seed)
    cascade = CascadeRouter(models, estimator, predictor,
                            quality_floor=floor, seed=seed)
    tasks = generate_tasks(n, seed=seed + 99, start_id=900000)
    print(f"Routing {n} synthetic tasks at quality floor {floor:.2f} "
          "(difficulty shown for inspection; the router never sees it)")
    print(f"{'type':<15}{'true_d':>7}{'est_d':>7}  {'router':<9}{'pred_q':>7}  "
          f"{'cascade calls':<22}{'cost':>9}  passed")
    total_router = total_cascade = 0.0
    for task in tasks:
        d = router.route(task)
        c = cascade.route(task)
        total_router += d.cost
        total_cascade += c.cost
        print(f"{task.task_type:<15}{task.difficulty:>7.2f}"
              f"{d.estimated_difficulty:>7.2f}  {d.final_model:<9}"
              f"{d.predicted_quality:>7.2f}  "
              f"{' -> '.join(c.models_called):<22}{d.cost:>9.5f}  "
              f"{'yes' if d.passed else 'no'}")
    premium_cost = n * max(m.cost_per_call for m in models)
    print(f"\nRouter total ${total_router:.5f} vs always-premium "
          f"${premium_cost:.5f}; cascade total ${total_cascade:.5f} "
          "(simulated costs, tiny sample — see benchmark for real numbers)")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="modelrouter")
    sub = parser.add_subparsers(dest="command")
    demo_p = sub.add_parser("demo", help="route a few synthetic tasks")
    demo_p.add_argument("--n", type=int, default=12)
    demo_p.add_argument("--floor", type=float, default=DEFAULT_FLOOR)
    sub.add_parser("benchmark", help="run the full deterministic benchmark")
    args = parser.parse_args(argv)
    if args.command == "benchmark":
        print(format_report(run_benchmark()))
    else:
        demo(n=getattr(args, "n", 12), floor=getattr(args, "floor", DEFAULT_FLOOR))


if __name__ == "__main__":
    main()
