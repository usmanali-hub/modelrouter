"""Difficulty estimation and per-model quality prediction.

Two fitted pieces, both plain stdlib:

1. ``DifficultyEstimator`` — ridge regression from observable task
   features (plus a one-hot task type) to hidden difficulty, fitted on
   labelled synthetic training tasks. Solved via the normal equations
   with Gaussian elimination; no numpy needed at this size.

2. ``QualityPredictor`` — for each (model, task type), a two-parameter
   logistic regression ``logit P(pass) = a + b * estimated_difficulty``
   fitted by gradient descent on simulated training outcomes (every
   training task is run through every model in simulation, giving a
   labelled pass/fail per pair). This is the router's only view of model
   quality: fitted, fallible, and exactly what breaks under shift.
"""
from __future__ import annotations

import math

from .models import TASK_TYPES
from .tasks import FEATURE_NAMES, simulate_outcome


def _sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _solve_linear(a, b):
    """Solve a x = b by Gaussian elimination with partial pivoting."""
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[pivot][col]) < 1e-12:
            raise ValueError("singular matrix")
        m[col], m[pivot] = m[pivot], m[col]
        for r in range(col + 1, n):
            factor = m[r][col] / m[col][col]
            for c in range(col, n + 1):
                m[r][c] -= factor * m[col][c]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = m[i][n] - sum(m[i][j] * x[j] for j in range(i + 1, n))
        x[i] = s / m[i][i]
    return x


def design_row(task):
    """Feature vector for the difficulty estimator: intercept, the four
    observable features, and a one-hot task type (first type is the
    reference level, dropped to avoid collinearity with the intercept)."""
    row = [1.0] + list(task.features)
    row += [1.0 if task.task_type == t else 0.0 for t in TASK_TYPES[1:]]
    return row


class DifficultyEstimator:
    def __init__(self, ridge=1.0):
        if ridge < 0:
            raise ValueError("ridge must be >= 0")
        self.ridge = ridge
        self.weights = None
        self.train_mae = None

    def fit(self, tasks):
        if not tasks:
            raise ValueError("cannot fit on zero tasks")
        rows = [design_row(t) for t in tasks]
        y = [t.difficulty for t in tasks]
        d = len(rows[0])
        # Normal equations (X^T X + ridge I) w = X^T y, intercept unpenalised.
        xtx = [[0.0] * d for _ in range(d)]
        xty = [0.0] * d
        for row, yi in zip(rows, y):
            for i in range(d):
                xty[i] += row[i] * yi
                ri = row[i]
                for j in range(d):
                    xtx[i][j] += ri * row[j]
        for i in range(1, d):
            xtx[i][i] += self.ridge
        self.weights = _solve_linear(xtx, xty)
        self.train_mae = sum(
            abs(self.predict(t) - t.difficulty) for t in tasks
        ) / len(tasks)
        return self

    def predict(self, task):
        if self.weights is None:
            raise RuntimeError("DifficultyEstimator is not fitted")
        row = design_row(task)
        est = sum(w * x for w, x in zip(self.weights, row))
        return min(1.0, max(0.0, est))

    def mae(self, tasks):
        if not tasks:
            raise ValueError("mae of zero tasks")
        return sum(abs(self.predict(t) - t.difficulty) for t in tasks) / len(tasks)

    def bias(self, tasks):
        """Mean signed error (estimate - truth). Negative under shift
        means the router thinks tasks are easier than they are."""
        if not tasks:
            raise ValueError("bias of zero tasks")
        return sum(self.predict(t) - t.difficulty for t in tasks) / len(tasks)


class QualityPredictor:
    """Fitted P(pass) per (model, task type) as a logistic in estimated
    difficulty. Fitted on simulated outcomes over the training tasks."""

    def __init__(self, learning_rate=0.5, epochs=300, l2=1e-4):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.l2 = l2
        self.params = {}  # (model_name, task_type) -> (a, b)
        self.model_names = []

    def fit(self, tasks, models, estimator, seed=0):
        if not tasks:
            raise ValueError("cannot fit on zero tasks")
        if not models:
            raise ValueError("cannot fit with zero models")
        est = {t.task_id: estimator.predict(t) for t in tasks}
        self.model_names = [m.name for m in models]
        for model in models:
            for task_type in TASK_TYPES:
                subset = [t for t in tasks if t.task_type == task_type]
                if not subset:
                    # No training signal for this type: fall back to a
                    # neutral prior rather than crashing.
                    self.params[(model.name, task_type)] = (0.0, 0.0)
                    continue
                xs = [est[t.task_id] for t in subset]
                ys = [1.0 if simulate_outcome(t, model, seed=seed) else 0.0
                      for t in subset]
                self.params[(model.name, task_type)] = self._fit_logistic(xs, ys)
        return self

    def _fit_logistic(self, xs, ys):
        a, b = 0.0, 0.0
        n = len(xs)
        for _ in range(self.epochs):
            ga = gb = 0.0
            for x, y in zip(xs, ys):
                err = _sigmoid(a + b * x) - y
                ga += err
                gb += err * x
            a -= self.learning_rate * (ga / n + self.l2 * a)
            b -= self.learning_rate * (gb / n + self.l2 * b)
        return a, b

    def predict(self, model_name, task_type, estimated_difficulty):
        if not self.params:
            raise RuntimeError("QualityPredictor is not fitted")
        try:
            a, b = self.params[(model_name, task_type)]
        except KeyError:
            raise ValueError(
                f"no fitted parameters for model={model_name!r} type={task_type!r}"
            ) from None
        return _sigmoid(a + b * estimated_difficulty)

    def calibration_error(self, tasks, models, estimator, seed=0, bins=10):
        """Expected calibration error of predicted pass probabilities
        against simulated outcomes, pooled over all models. 0 is perfect;
        in practice the two-parameter logistic plus difficulty-estimation
        noise leaves a few points of error, worse under shift."""
        if not tasks or not models:
            raise ValueError("calibration_error needs tasks and models")
        buckets = [[0.0, 0.0, 0] for _ in range(bins)]  # pred sum, outcome sum, n
        for task in tasks:
            d = estimator.predict(task)
            for model in models:
                p = self.predict(model.name, task.task_type, d)
                y = 1.0 if simulate_outcome(task, model, seed=seed) else 0.0
                idx = min(bins - 1, int(p * bins))
                buckets[idx][0] += p
                buckets[idx][1] += y
                buckets[idx][2] += 1
        total = sum(b[2] for b in buckets)
        return sum(
            (b[2] / total) * abs(b[0] / b[2] - b[1] / b[2])
            for b in buckets if b[2]
        )
