"""Routing policies.

Every policy takes a task and returns a ``Decision``: the ordered list of
models actually called (more than one only when a cascade escalates), the
total cost and latency, and whether the final answer passed in simulation.
Policies that need estimates receive a fitted estimator + quality
predictor; baselines do not.

Policies:
- ``AlwaysModel``: always-premium and always-cheapest baselines.
- ``RandomRouter``: uniform random tier, seeded.
- ``QualityFloorRouter``: cheapest model whose *predicted* pass
  probability clears the quality floor; if none clears it, the model
  with the highest predicted quality (not automatically premium, though
  in practice it usually is).
- ``CascadeRouter``: start at the cheapest model predicted to clear a
  relaxed floor (floor - margin), then escalate straight to premium if
  the emitted confidence is below a threshold. Pays for both calls.
- ``OracleRouter``: cheapest model whose *true* pass probability clears
  the floor. Uses ground truth, so it is an upper bound on routing, not
  a deployable policy.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from .models import cheapest, premium, sorted_by_cost
from .tasks import simulate_confidence, simulate_outcome


@dataclass
class Decision:
    task_id: int
    task_type: str
    models_called: list  # names, in call order
    final_model: str
    cost: float
    latency_ms: float
    passed: bool
    expected_quality: float  # true pass prob of final model (ground truth)
    escalated: bool = False
    estimated_difficulty: float = None
    predicted_quality: float = None  # predicted pass prob of first choice
    confidence: float = None  # emitted confidence of first call, if any


def _finish(task, called, seed, escalated=False, est_difficulty=None,
            predicted_quality=None, confidence=None):
    final = called[-1]
    return Decision(
        task_id=task.task_id,
        task_type=task.task_type,
        models_called=[m.name for m in called],
        final_model=final.name,
        cost=sum(m.cost_per_call for m in called),
        latency_ms=sum(m.latency_ms for m in called),
        passed=simulate_outcome(task, final, seed=seed),
        expected_quality=final.true_pass_probability(task.task_type, task.difficulty),
        escalated=escalated,
        estimated_difficulty=est_difficulty,
        predicted_quality=predicted_quality,
        confidence=confidence,
    )


class AlwaysModel:
    def __init__(self, model, seed=0):
        self.model = model
        self.seed = seed
        self.name = f"always-{model.name}"

    def route(self, task):
        return _finish(task, [self.model], self.seed)


class RandomRouter:
    def __init__(self, models, seed=0):
        if not models:
            raise ValueError("RandomRouter needs at least one model")
        self.models = list(models)
        self.seed = seed
        self.name = "random"

    def route(self, task):
        rng = random.Random(f"random-route:{self.seed}:{task.task_id}")
        return _finish(task, [rng.choice(self.models)], self.seed)


class QualityFloorRouter:
    def __init__(self, models, estimator, predictor, quality_floor=0.85, seed=0):
        if not models:
            raise ValueError("QualityFloorRouter needs at least one model")
        if not 0.0 < quality_floor < 1.0:
            raise ValueError("quality_floor must be in (0, 1)")
        self.models = sorted_by_cost(models)
        self.estimator = estimator
        self.predictor = predictor
        self.quality_floor = quality_floor
        self.seed = seed
        self.name = f"router(floor={quality_floor:.2f})"

    def predicted_qualities(self, task):
        d = self.estimator.predict(task)
        return d, {
            m.name: self.predictor.predict(m.name, task.task_type, d)
            for m in self.models
        }

    def choose(self, task):
        """Return (model, estimated_difficulty, predicted_quality)."""
        d, preds = self.predicted_qualities(task)
        for model in self.models:  # cheapest first
            if preds[model.name] >= self.quality_floor:
                return model, d, preds[model.name]
        best = max(self.models, key=lambda m: preds[m.name])
        return best, d, preds[best.name]

    def route(self, task):
        model, d, pred = self.choose(task)
        return _finish(task, [model], self.seed,
                       est_difficulty=d, predicted_quality=pred)


class CascadeRouter:
    """Cheap first, escalate to premium on low emitted confidence.

    The first call is the cheapest model predicted to clear
    ``quality_floor - margin`` (the margin is the bet that escalation
    will catch the failures). If that model already is premium, or its
    confidence clears ``confidence_threshold``, its answer stands.
    """

    def __init__(self, models, estimator, predictor, quality_floor=0.85,
                 margin=0.15, confidence_threshold=0.75, seed=0):
        if not models:
            raise ValueError("CascadeRouter needs at least one model")
        if not 0.0 < quality_floor < 1.0:
            raise ValueError("quality_floor must be in (0, 1)")
        if margin < 0:
            raise ValueError("margin must be >= 0")
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be in [0, 1]")
        self.models = sorted_by_cost(models)
        self.premium = premium(models)
        self.estimator = estimator
        self.predictor = predictor
        self.quality_floor = quality_floor
        self.margin = margin
        self.confidence_threshold = confidence_threshold
        self.seed = seed
        self.name = f"cascade(floor={quality_floor:.2f})"

    def route(self, task):
        d = self.estimator.predict(task)
        preds = {
            m.name: self.predictor.predict(m.name, task.task_type, d)
            for m in self.models
        }
        relaxed = self.quality_floor - self.margin
        first = None
        for model in self.models:
            if preds[model.name] >= relaxed:
                first = model
                break
        if first is None:
            first = max(self.models, key=lambda m: preds[m.name])
        confidence = simulate_confidence(task, first, seed=self.seed)
        if first.name != self.premium.name and confidence < self.confidence_threshold:
            return _finish(task, [first, self.premium], self.seed, escalated=True,
                           est_difficulty=d, predicted_quality=preds[first.name],
                           confidence=confidence)
        return _finish(task, [first], self.seed, escalated=False,
                       est_difficulty=d, predicted_quality=preds[first.name],
                       confidence=confidence)


class OracleRouter:
    """Upper bound: cheapest model whose TRUE pass probability clears
    the floor. Not deployable; quantifies how much the estimator loses."""

    def __init__(self, models, quality_floor=0.85, seed=0):
        if not models:
            raise ValueError("OracleRouter needs at least one model")
        if not 0.0 < quality_floor < 1.0:
            raise ValueError("quality_floor must be in (0, 1)")
        self.models = sorted_by_cost(models)
        self.quality_floor = quality_floor
        self.seed = seed
        self.name = f"oracle(floor={quality_floor:.2f})"

    def route(self, task):
        chosen = None
        for model in self.models:
            if model.true_pass_probability(task.task_type, task.difficulty) >= self.quality_floor:
                chosen = model
                break
        if chosen is None:
            chosen = max(
                self.models,
                key=lambda m: m.true_pass_probability(task.task_type, task.difficulty),
            )
        return _finish(task, [chosen], self.seed)


def baseline_policies(models, seed=0):
    """The three baselines every number is reported against."""
    return [
        AlwaysModel(premium(models), seed=seed),
        AlwaysModel(cheapest(models), seed=seed),
        RandomRouter(models, seed=seed),
    ]
