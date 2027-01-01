"""Simulated model profiles.

These are invented profiles for a routing simulation, not measurements of
any real model. Each model has a cost per call, a mean latency, and a
capability score per task type in [0, 1]. Capability is compared against a
task's difficulty to get a true pass probability (see ``tasks.py``); the
router never sees capability or difficulty directly, only estimates fitted
on labelled training data.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

TASK_TYPES = ("classification", "extraction", "summarization", "reasoning", "coding")

# Steepness of the capability-vs-difficulty logistic. k=7 means a model
# whose capability equals the difficulty passes with p=0.5, and one 0.3
# above the difficulty passes with p ~= 0.89.
LOGISTIC_K = 7.0


@dataclass(frozen=True)
class ModelProfile:
    name: str
    cost_per_call: float  # USD, simulated
    latency_ms: float  # mean simulated latency
    capability: dict  # task_type -> capability in [0, 1]
    overconfidence: float = 0.0  # bias added to emitted confidence

    def __post_init__(self):
        if self.cost_per_call < 0:
            raise ValueError("cost_per_call must be >= 0")
        if self.latency_ms < 0:
            raise ValueError("latency_ms must be >= 0")
        missing = [t for t in TASK_TYPES if t not in self.capability]
        if missing:
            raise ValueError(f"capability missing task types: {missing}")
        for t, c in self.capability.items():
            if not 0.0 <= c <= 1.0:
                raise ValueError(f"capability[{t}]={c} outside [0, 1]")

    def true_pass_probability(self, task_type: str, difficulty: float) -> float:
        """Ground-truth pass probability. Simulation only; the router
        must not call this (it uses fitted estimates instead)."""
        if task_type not in self.capability:
            raise ValueError(f"unknown task type: {task_type}")
        z = LOGISTIC_K * (self.capability[task_type] - difficulty)
        return 1.0 / (1.0 + math.exp(-z))


def default_models() -> list:
    """Four simulated tiers, cheapest first. Costs span ~80x, which is
    the whole reason routing can save money: most tasks are easy enough
    for a cheap tier, and a minority genuinely need the premium tier.
    Cheap tiers are also the most overconfident, which is what makes
    confidence-based escalation unreliable (measured in the benchmark)."""
    return [
        ModelProfile(
            name="nano",
            cost_per_call=0.0003,
            latency_ms=180.0,
            capability={
                "classification": 0.82,
                "extraction": 0.78,
                "summarization": 0.74,
                "reasoning": 0.42,
                "coding": 0.38,
            },
            overconfidence=0.08,
        ),
        ModelProfile(
            name="mini",
            cost_per_call=0.0012,
            latency_ms=350.0,
            capability={
                "classification": 0.90,
                "extraction": 0.88,
                "summarization": 0.85,
                "reasoning": 0.62,
                "coding": 0.58,
            },
            overconfidence=0.05,
        ),
        ModelProfile(
            name="mid",
            cost_per_call=0.005,
            latency_ms=800.0,
            capability={
                "classification": 0.95,
                "extraction": 0.94,
                "summarization": 0.92,
                "reasoning": 0.80,
                "coding": 0.78,
            },
            overconfidence=0.02,
        ),
        ModelProfile(
            name="premium",
            cost_per_call=0.025,
            latency_ms=1800.0,
            capability={
                "classification": 0.98,
                "extraction": 0.97,
                "summarization": 0.96,
                "reasoning": 0.93,
                "coding": 0.91,
            },
            overconfidence=0.0,
        ),
    ]


def cheapest(models):
    return min(models, key=lambda m: m.cost_per_call)


def premium(models):
    return max(models, key=lambda m: m.cost_per_call)


def sorted_by_cost(models):
    return sorted(models, key=lambda m: m.cost_per_call)
