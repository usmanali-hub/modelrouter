"""Evaluation harness: run a policy over tasks, summarise, compare."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass


@dataclass
class PolicyResult:
    name: str
    n: int
    mean_cost: float
    total_cost: float
    pass_rate: float  # realised pass fraction
    expected_quality: float  # mean true pass prob of final model
    mean_latency_ms: float
    escalation_rate: float
    final_model_mix: dict  # model name -> fraction of tasks ending there
    decisions: list = None

    def cost_saved_vs(self, other):
        """Fraction of ``other``'s mean cost saved (negative = costlier)."""
        if other.mean_cost == 0:
            raise ValueError("baseline mean cost is zero")
        return 1.0 - self.mean_cost / other.mean_cost

    def quality_loss_vs(self, other):
        """Pass-rate points lost vs ``other`` (negative = better)."""
        return other.pass_rate - self.pass_rate


def run_policy(policy, tasks, keep_decisions=False):
    if not tasks:
        raise ValueError("cannot evaluate on zero tasks")
    decisions = [policy.route(t) for t in tasks]
    n = len(decisions)
    mix = Counter(d.final_model for d in decisions)
    return PolicyResult(
        name=policy.name,
        n=n,
        mean_cost=sum(d.cost for d in decisions) / n,
        total_cost=sum(d.cost for d in decisions),
        pass_rate=sum(1 for d in decisions if d.passed) / n,
        expected_quality=sum(d.expected_quality for d in decisions) / n,
        mean_latency_ms=sum(d.latency_ms for d in decisions) / n,
        escalation_rate=sum(1 for d in decisions if d.escalated) / n,
        final_model_mix={k: v / n for k, v in sorted(mix.items())},
        decisions=decisions if keep_decisions else None,
    )


def frontier(tasks, models, estimator, predictor, floors, seed=0):
    """Cost-quality frontier: one QualityFloorRouter per floor, plus the
    always-premium reference row handled by the caller."""
    from .router import QualityFloorRouter

    return [
        run_policy(
            QualityFloorRouter(models, estimator, predictor,
                               quality_floor=f, seed=seed),
            tasks,
        )
        for f in floors
    ]


def floor_violation_rate(decisions, floor):
    """Fraction of decisions whose final model's TRUE pass probability
    was below the floor the router was asked to hold. This is the
    honesty check on the estimator: predicted >= floor does not mean
    true >= floor."""
    if not decisions:
        raise ValueError("no decisions")
    return sum(1 for d in decisions if d.expected_quality < floor) / len(decisions)


def escalation_stats(decisions):
    """For cascade decisions: how often escalation fired, and whether it
    fired on tasks the first model would have failed (using ground
    truth for the first model via its expected quality is not possible
    post-hoc, so this reports escalation rate and final pass rate split
    by escalated vs not)."""
    if not decisions:
        raise ValueError("no decisions")
    esc = [d for d in decisions if d.escalated]
    not_esc = [d for d in decisions if not d.escalated]
    return {
        "escalation_rate": len(esc) / len(decisions),
        "pass_rate_escalated": (
            sum(1 for d in esc if d.passed) / len(esc) if esc else None
        ),
        "pass_rate_not_escalated": (
            sum(1 for d in not_esc if d.passed) / len(not_esc) if not_esc else None
        ),
        "mean_cost_escalated": (
            sum(d.cost for d in esc) / len(esc) if esc else None
        ),
        "mean_cost_not_escalated": (
            sum(d.cost for d in not_esc) / len(not_esc) if not_esc else None
        ),
    }
