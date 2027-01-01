"""Seeded synthetic task generation and outcome simulation.

Everything here is synthetic and simulated: tasks are feature vectors with
a hidden difficulty, not real prompts, and pass/fail outcomes are drawn
from each model's true pass probability. The point is to study routing
policy behaviour (cost vs quality, escalation, shift sensitivity) in a
setting where ground truth is known, not to claim anything about real
models.

A task exposes only observable features to the router:

- ``log_length``: log prompt length proxy
- ``rare_word_rate``: fraction of uncommon vocabulary
- ``numeric_density``: fraction of numeric tokens
- ``instruction_count``: number of sub-instructions (normalised)

In-distribution, each feature rises with difficulty (plus per-type offsets
and noise), so difficulty is learnable but not perfectly. The shifted
generator breaks that: prompts get terser (features drop) while tasks get
harder and the mix tilts toward reasoning/coding, where cheap models are
weakest. That is the distribution-shift failure case in the benchmark.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

from .models import TASK_TYPES

FEATURE_NAMES = ("log_length", "rare_word_rate", "numeric_density", "instruction_count")

# Per-type feature offsets (in-distribution): coding prompts are numeric,
# summarization prompts are long, classification prompts are short, etc.
_TYPE_OFFSETS = {
    "classification": (-0.6, -0.05, 0.00, -0.10),
    "extraction": (0.0, 0.00, 0.10, 0.05),
    "summarization": (0.8, 0.02, -0.03, -0.05),
    "reasoning": (0.1, 0.08, 0.06, 0.15),
    "coding": (0.3, 0.05, 0.12, 0.10),
}

DEFAULT_MIX = {
    "classification": 0.30,
    "extraction": 0.25,
    "summarization": 0.20,
    "reasoning": 0.15,
    "coding": 0.10,
}

# Shifted mix: reasoning/coding dominate.
SHIFTED_MIX = {
    "classification": 0.10,
    "extraction": 0.10,
    "summarization": 0.10,
    "reasoning": 0.40,
    "coding": 0.30,
}


@dataclass(frozen=True)
class Task:
    task_id: int
    task_type: str
    difficulty: float  # hidden ground truth in [0, 1]; router must not use it
    features: tuple  # observable, aligned with FEATURE_NAMES

    def feature_dict(self):
        return dict(zip(FEATURE_NAMES, self.features))


def _clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def _make_features(rng, task_type, difficulty, terse_shift=0.0):
    off = _TYPE_OFFSETS[task_type]
    # terse_shift > 0 makes prompts look easier than they are: every
    # difficulty signal in the features is damped and shifted down.
    signal = difficulty - terse_shift
    log_length = 4.5 + 2.2 * signal + off[0] + rng.gauss(0, 0.45)
    rare = _clip(0.05 + 0.35 * signal + off[1] + rng.gauss(0, 0.07), 0.0, 1.0)
    numeric = _clip(0.02 + 0.25 * signal + off[2] + rng.gauss(0, 0.06), 0.0, 1.0)
    instr = _clip(0.10 + 0.70 * signal + off[3] + rng.gauss(0, 0.14), 0.0, 1.5)
    return (log_length, rare, numeric, instr)


def generate_tasks(n, seed, mix=None, difficulty_beta=(2.0, 2.6),
                   terse_shift=0.0, start_id=0):
    """Generate ``n`` synthetic tasks. Deterministic for a given seed.

    difficulty_beta: (alpha, beta) for the difficulty distribution.
    Default mean difficulty is 2/(2+2.6) ~= 0.43.
    terse_shift: subtracts from the difficulty signal in the features
    only (true difficulty unchanged) to simulate prompts that understate
    how hard the task is.
    """
    if n < 0:
        raise ValueError("n must be >= 0")
    mix = dict(mix or DEFAULT_MIX)
    unknown = set(mix) - set(TASK_TYPES)
    if unknown:
        raise ValueError(f"unknown task types in mix: {sorted(unknown)}")
    total = sum(mix.values())
    if total <= 0:
        raise ValueError("mix weights must sum to > 0")
    types = list(mix)
    weights = [mix[t] / total for t in types]
    rng = random.Random(seed)
    tasks = []
    for i in range(n):
        task_type = rng.choices(types, weights=weights)[0]
        difficulty = _clip(rng.betavariate(*difficulty_beta), 0.0, 1.0)
        features = _make_features(rng, task_type, difficulty, terse_shift)
        tasks.append(Task(start_id + i, task_type, difficulty, features))
    return tasks


def generate_shifted_tasks(n, seed, start_id=0):
    """Distribution-shifted test set: harder tasks, reasoning/coding-heavy
    mix, and terse prompts whose features understate difficulty by 0.35.
    An estimator fitted on the default mix will systematically
    underestimate difficulty here."""
    return generate_tasks(
        n, seed, mix=SHIFTED_MIX, difficulty_beta=(3.2, 2.0),
        terse_shift=0.35, start_id=start_id,
    )


def simulate_outcome(task, model, seed=0):
    """Draw pass/fail for (task, model). The draw is keyed by
    (seed, task_id, model name) so every policy faces the *same* outcome
    for the same task-model pair: comparisons are paired, not luck."""
    p = model.true_pass_probability(task.task_type, task.difficulty)
    rng = random.Random(f"outcome:{seed}:{task.task_id}:{model.name}")
    return rng.random() < p


def simulate_confidence(task, model, seed=0):
    """Confidence the model emits with its answer, in [0, 1]. Centred on
    the true pass probability plus the model's overconfidence bias and
    noise (sd 0.13), so it is informative but far from a correctness
    oracle. Keyed like outcomes, so it is consistent across policies."""
    p = model.true_pass_probability(task.task_type, task.difficulty)
    rng = random.Random(f"confidence:{seed}:{task.task_id}:{model.name}")
    return _clip(p + model.overconfidence + rng.gauss(0, 0.13), 0.0, 1.0)
