import unittest

from modelrouter.models import (
    TASK_TYPES,
    ModelProfile,
    cheapest,
    default_models,
    premium,
    sorted_by_cost,
)
from modelrouter.tasks import (
    FEATURE_NAMES,
    Task,
    generate_shifted_tasks,
    generate_tasks,
    simulate_confidence,
    simulate_outcome,
)


def make_model(**kw):
    base = dict(
        name="m",
        cost_per_call=0.01,
        latency_ms=100.0,
        capability={t: 0.8 for t in TASK_TYPES},
    )
    base.update(kw)
    return ModelProfile(**base)


class TestModelProfile(unittest.TestCase):
    def test_default_models_four_tiers(self):
        self.assertEqual([m.name for m in default_models()],
                         ["nano", "mini", "mid", "premium"])

    def test_default_models_costs_increase(self):
        costs = [m.cost_per_call for m in default_models()]
        self.assertEqual(costs, sorted(costs))
        self.assertGreater(costs[-1] / costs[0], 50)  # ~83x span

    def test_default_models_capability_increases_with_cost(self):
        models = default_models()
        for t in TASK_TYPES:
            caps = [m.capability[t] for m in models]
            self.assertEqual(caps, sorted(caps), t)

    def test_cheapest_and_premium(self):
        models = default_models()
        self.assertEqual(cheapest(models).name, "nano")
        self.assertEqual(premium(models).name, "premium")

    def test_sorted_by_cost_reorders(self):
        models = list(reversed(default_models()))
        self.assertEqual([m.name for m in sorted_by_cost(models)],
                         ["nano", "mini", "mid", "premium"])

    def test_negative_cost_rejected(self):
        with self.assertRaises(ValueError):
            make_model(cost_per_call=-1)

    def test_negative_latency_rejected(self):
        with self.assertRaises(ValueError):
            make_model(latency_ms=-1)

    def test_missing_capability_type_rejected(self):
        with self.assertRaises(ValueError):
            make_model(capability={"classification": 0.5})

    def test_capability_out_of_range_rejected(self):
        cap = {t: 0.8 for t in TASK_TYPES}
        cap["coding"] = 1.5
        with self.assertRaises(ValueError):
            make_model(capability=cap)

    def test_pass_probability_at_capability_equals_difficulty(self):
        m = make_model()
        self.assertAlmostEqual(m.true_pass_probability("coding", 0.8), 0.5)

    def test_pass_probability_decreases_with_difficulty(self):
        m = make_model()
        ps = [m.true_pass_probability("coding", d) for d in (0.0, 0.3, 0.6, 0.9)]
        self.assertEqual(ps, sorted(ps, reverse=True))

    def test_pass_probability_bounds(self):
        m = make_model()
        for d in (0.0, 0.5, 1.0):
            p = m.true_pass_probability("reasoning", d)
            self.assertGreater(p, 0.0)
            self.assertLess(p, 1.0)

    def test_pass_probability_unknown_type(self):
        with self.assertRaises(ValueError):
            make_model().true_pass_probability("poetry", 0.5)

    def test_premium_beats_nano_on_hard_reasoning(self):
        models = {m.name: m for m in default_models()}
        self.assertGreater(
            models["premium"].true_pass_probability("reasoning", 0.8),
            models["nano"].true_pass_probability("reasoning", 0.8) + 0.3,
        )


class TestTaskGeneration(unittest.TestCase):
    def test_count_and_ids(self):
        tasks = generate_tasks(50, seed=1, start_id=100)
        self.assertEqual(len(tasks), 50)
        self.assertEqual([t.task_id for t in tasks], list(range(100, 150)))

    def test_deterministic_same_seed(self):
        a = generate_tasks(30, seed=7)
        b = generate_tasks(30, seed=7)
        self.assertEqual(a, b)

    def test_different_seed_differs(self):
        a = generate_tasks(30, seed=7)
        b = generate_tasks(30, seed=8)
        self.assertNotEqual([t.difficulty for t in a],
                            [t.difficulty for t in b])

    def test_difficulty_in_unit_interval(self):
        for t in generate_tasks(500, seed=3):
            self.assertGreaterEqual(t.difficulty, 0.0)
            self.assertLessEqual(t.difficulty, 1.0)

    def test_task_types_valid_and_features_shaped(self):
        for t in generate_tasks(200, seed=3):
            self.assertIn(t.task_type, TASK_TYPES)
            self.assertEqual(len(t.features), len(FEATURE_NAMES))
            self.assertEqual(set(t.feature_dict()), set(FEATURE_NAMES))

    def test_default_mix_roughly_matches(self):
        tasks = generate_tasks(4000, seed=11)
        frac_class = sum(t.task_type == "classification" for t in tasks) / 4000
        self.assertAlmostEqual(frac_class, 0.30, delta=0.04)

    def test_custom_mix_single_type(self):
        tasks = generate_tasks(20, seed=1, mix={"coding": 1.0})
        self.assertTrue(all(t.task_type == "coding" for t in tasks))

    def test_unknown_mix_type_rejected(self):
        with self.assertRaises(ValueError):
            generate_tasks(5, seed=1, mix={"poetry": 1.0})

    def test_zero_weight_mix_rejected(self):
        with self.assertRaises(ValueError):
            generate_tasks(5, seed=1, mix={"coding": 0.0})

    def test_negative_n_rejected(self):
        with self.assertRaises(ValueError):
            generate_tasks(-1, seed=1)

    def test_zero_n_is_empty(self):
        self.assertEqual(generate_tasks(0, seed=1), [])

    def test_features_rise_with_difficulty(self):
        tasks = generate_tasks(3000, seed=5)
        easy = [t for t in tasks if t.difficulty < 0.25]
        hard = [t for t in tasks if t.difficulty > 0.75]
        mean = lambda ts, i: sum(t.features[i] for t in ts) / len(ts)
        for i in range(len(FEATURE_NAMES)):
            self.assertGreater(mean(hard, i), mean(easy, i), FEATURE_NAMES[i])

    def test_shifted_tasks_harder(self):
        normal = generate_tasks(2000, seed=9)
        shifted = generate_shifted_tasks(2000, seed=9)
        mean_d = lambda ts: sum(t.difficulty for t in ts) / len(ts)
        self.assertGreater(mean_d(shifted), mean_d(normal) + 0.1)

    def test_shifted_mix_reasoning_coding_heavy(self):
        shifted = generate_shifted_tasks(4000, seed=9)
        frac = sum(t.task_type in ("reasoning", "coding")
                   for t in shifted) / 4000
        self.assertGreater(frac, 0.6)

    def test_terse_shift_lowers_features_not_difficulty(self):
        plain = generate_tasks(1000, seed=13)
        terse = generate_tasks(1000, seed=13, terse_shift=0.35)
        # Same seed: same types and difficulties, lower feature signal.
        self.assertEqual([t.difficulty for t in plain],
                         [t.difficulty for t in terse])
        mean_len = lambda ts: sum(t.features[0] for t in ts) / len(ts)
        self.assertLess(mean_len(terse), mean_len(plain) - 0.5)


class TestSimulation(unittest.TestCase):
    def setUp(self):
        self.models = {m.name: m for m in default_models()}
        self.task = Task(1, "reasoning", 0.5, (5.0, 0.2, 0.1, 0.4))

    def test_outcome_deterministic_and_paired(self):
        a = simulate_outcome(self.task, self.models["mini"], seed=42)
        b = simulate_outcome(self.task, self.models["mini"], seed=42)
        self.assertEqual(a, b)

    def test_outcome_rate_tracks_probability(self):
        # Premium on easy classification: p ~= 0.99, almost always passes.
        tasks = [Task(i, "classification", 0.1, (4.0, 0.05, 0.02, 0.1))
                 for i in range(500)]
        rate = sum(simulate_outcome(t, self.models["premium"], seed=1)
                   for t in tasks) / 500
        self.assertGreater(rate, 0.95)

    def test_nano_fails_hard_coding_often(self):
        tasks = [Task(i, "coding", 0.9, (6.0, 0.4, 0.3, 0.8))
                 for i in range(500)]
        rate = sum(simulate_outcome(t, self.models["nano"], seed=1)
                   for t in tasks) / 500
        self.assertLess(rate, 0.1)

    def test_confidence_in_unit_interval(self):
        for i in range(200):
            task = Task(i, "coding", 0.5, (5.0, 0.2, 0.1, 0.4))
            c = simulate_confidence(task, self.models["nano"], seed=2)
            self.assertGreaterEqual(c, 0.0)
            self.assertLessEqual(c, 1.0)

    def test_confidence_deterministic(self):
        a = simulate_confidence(self.task, self.models["mid"], seed=3)
        b = simulate_confidence(self.task, self.models["mid"], seed=3)
        self.assertEqual(a, b)

    def test_confidence_higher_on_easy_tasks(self):
        easy = [Task(i, "classification", 0.1, (4.0, 0.05, 0.02, 0.1))
                for i in range(300)]
        hard = [Task(i, "classification", 0.95, (6.0, 0.4, 0.3, 0.8))
                for i in range(300)]
        mean_c = lambda ts: sum(
            simulate_confidence(t, self.models["mini"], seed=4) for t in ts) / len(ts)
        self.assertGreater(mean_c(easy), mean_c(hard) + 0.3)

    def test_cheap_model_overconfident_on_average(self):
        # Same true p would need same capability; instead check the bias
        # directly: nano confidence minus its true p averages near +0.08
        # (before clipping), premium near 0.
        tasks = [Task(i, "summarization", 0.74, (5.0, 0.2, 0.1, 0.4))
                 for i in range(1000)]
        nano = self.models["nano"]
        bias = sum(simulate_confidence(t, nano, seed=5)
                   - nano.true_pass_probability(t.task_type, t.difficulty)
                   for t in tasks) / len(tasks)
        self.assertGreater(bias, 0.03)


if __name__ == "__main__":
    unittest.main()
