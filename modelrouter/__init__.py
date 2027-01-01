"""modelrouter: cheapest model that still passes quality.

A routing-policy simulation over synthetic tasks and simulated model
profiles: estimate task difficulty from observable features, predict each
model's pass probability, pick the cheapest model predicted to clear a
quality floor, optionally escalate on low confidence. Scored against
always-premium, always-cheapest, and random baselines, with a measured
distribution-shift failure case. Standard library only.
"""
from .estimator import DifficultyEstimator, QualityPredictor
from .evaluate import PolicyResult, run_policy
from .models import ModelProfile, default_models
from .router import (
    AlwaysModel,
    CascadeRouter,
    Decision,
    OracleRouter,
    QualityFloorRouter,
    RandomRouter,
)
from .tasks import Task, generate_shifted_tasks, generate_tasks

__all__ = [
    "AlwaysModel",
    "CascadeRouter",
    "Decision",
    "DifficultyEstimator",
    "ModelProfile",
    "OracleRouter",
    "PolicyResult",
    "QualityFloorRouter",
    "QualityPredictor",
    "RandomRouter",
    "Task",
    "default_models",
    "generate_shifted_tasks",
    "generate_tasks",
    "run_policy",
]

__version__ = "0.1.0"
