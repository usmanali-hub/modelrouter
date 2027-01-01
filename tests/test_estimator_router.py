import unittest

from modelrouter.estimator import DifficultyEstimator, QualityPredictor, design_row
from modelrouter.evaluate import (
    escalation_stats,
    floor_violation_rate,
    frontier,
    run_policy,
)
from modelrouter.models import TASK_TYPES, default_models
from modelrouter.router import (
    AlwaysModel,
    CascadeRouter,
    OracleRouter,
    QualityFloorRouter,
    RandomRouter,
    baseline_policies,
)
from modelrouter.tasks import Task, generate_shifted_tasks, generate_tasks


class FittedBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = default_models()
        cls.train = generate_tasks(1500, seed=101)
        cls.estimator = DifficultyEstimator().fit(cls.train)
        cls.predictor = QualityPredictor(epochs=200).fit(
            cls.train, cls.models, cls.estimator, seed=101)
        cls.test = generate_tasks(800, seed=102, start_id=50000)


class TestDifficultyEstimator(FittedBase):
    def test_predict_in_unit_interval(self):
        for t in self.test:
            p = self.estimator.predict(t)
            self.assertGreaterEqual(p, 0.0)
            self.assertLessEqual(p, 1.0)

    def test_mae_reasonable_in_distribution(self):
        self.assertLess(self.estimator.mae(self.test), 0.12)

    def test_bias_small_in_distribution(self):
        self.assertLess(abs(self.estimator.bias(self.test)), 0.03)

    def test_hard_tasks_estimated_harder(self):
        easy = Task(1, "classification", 0.1, (3.8, 0.02, 0.01, 0.05))
        hard = Task(2, "classification", 0.9, (6.6, 0.38, 0.25, 0.75))
        self.assertGreater(self.estimator.predict(hard),
                           self.estimator.predict(easy) + 0.3)

    def test_shift_bias_strongly_negative(self):
        shifted = generate_shifted_tasks(800, seed=103, start_id=60000)
        self.assertLess(self.estimator.bias(shifted), -0.15)
        self.assertGreater(self.estimator.mae(shifted),
                           self.estimator.mae(self.test) + 0.1)

    def test_unfitted_predict_raises(self):
        with self.assertRaises(RuntimeError):
            DifficultyEstimator().predict(self.test[0])

    def test_fit_empty_raises(self):
        with self.assertRaises(ValueError):
            DifficultyEstimator().fit([])

    def test_negative_ridge_rejected(self):
        with self.assertRaises(ValueError):
            DifficultyEstimator(ridge=-1)

    def test_design_row_shape(self):
        row = design_row(self.test[0])
        # intercept + 4 features + (5-1) type dummies
        self.assertEqual(len(row), 1 + 4 + len(TASK_TYPES) - 1)
        self.assertEqual(row[0], 1.0)

    def test_mae_empty_raises(self):
        with self.assertRaises(ValueError):
            self.estimator.mae([])


class TestQualityPredictor(FittedBase):
    def test_predict_in_unit_interval(self):
        for m in self.models:
            for t in TASK_TYPES:
                p = self.predictor.predict(m.name, t, 0.5)
                self.assertGreater(p, 0.0)
                self.assertLess(p, 1.0)

    def test_predicted_quality_falls_with_difficulty(self):
        for m in self.models:
            easy = self.predictor.predict(m.name, "reasoning", 0.1)
            hard = self.predictor.predict(m.name, "reasoning", 0.9)
            self.assertGreater(easy, hard, m.name)

    def test_premium_predicted_above_nano(self):
        for t in TASK_TYPES:
            self.assertGreater(
                self.predictor.predict("premium", t, 0.5),
                self.predictor.predict("nano", t, 0.5), t)

    def test_unknown_model_raises(self):
        with self.assertRaises(ValueError):
            self.predictor.predict("huge", "coding", 0.5)

    def test_unfitted_predict_raises(self):
        with self.assertRaises(RuntimeError):
            QualityPredictor().predict("nano", "coding", 0.5)

    def test_fit_empty_tasks_raises(self):
        with self.assertRaises(ValueError):
            QualityPredictor().fit([], self.models, self.estimator)

    def test_calibration_error_small_in_distribution(self):
        ece = self.predictor.calibration_error(
            self.test, self.models, self.estimator, seed=102)
        self.assertLess(ece, 0.06)

    def test_calibration_worse_under_shift(self):
        shifted = generate_shifted_tasks(800, seed=103, start_id=60000)
        ece_test = self.predictor.calibration_error(
            self.test, self.models, self.estimator, seed=102)
        ece_shift = self.predictor.calibration_error(
            shifted, self.models, self.estimator, seed=103)
        self.assertGreater(ece_shift, ece_test + 0.05)


class TestRouters(FittedBase):
    def router(self, floor=0.85):
        return QualityFloorRouter(self.models, self.estimator, self.predictor,
                                  quality_floor=floor, seed=7)

    def test_router_picks_cheap_for_easy_task(self):
        easy = Task(1, "classification", 0.05, (3.6, 0.01, 0.0, 0.02))
        model, _d, pred = self.router().choose(easy)
        self.assertEqual(model.name, "nano")
        self.assertGreaterEqual(pred, 0.85)

    def test_router_picks_premium_for_hard_task(self):
        hard = Task(2, "coding", 0.95, (7.0, 0.45, 0.35, 0.9))
        model, _d, _pred = self.router().choose(hard)
        self.assertEqual(model.name, "premium")

    def test_router_decision_fields(self):
        d = self.router().route(self.test[0])
        self.assertEqual(d.models_called, [d.final_model])
        self.assertFalse(d.escalated)
        self.assertIsNotNone(d.estimated_difficulty)
        self.assertIsNotNone(d.predicted_quality)
        self.assertGreater(d.cost, 0)

    def test_higher_floor_costs_more_and_passes_more(self):
        low = run_policy(self.router(0.70), self.test)
        high = run_policy(self.router(0.95), self.test)
        self.assertGreater(high.mean_cost, low.mean_cost)
        self.assertGreater(high.expected_quality, low.expected_quality)

    def test_router_beats_random_on_cost_at_similar_quality(self):
        routed = run_policy(self.router(0.70), self.test)
        random_r = run_policy(RandomRouter(self.models, seed=7), self.test)
        self.assertLess(routed.mean_cost, random_r.mean_cost)
        self.assertGreater(routed.pass_rate, random_r.pass_rate - 0.03)

    def test_router_saves_vs_premium_with_quality_loss(self):
        routed = run_policy(self.router(0.85), self.test)
        premium_r = run_policy(AlwaysModel(self.models[-1], seed=7), self.test)
        self.assertGreater(routed.cost_saved_vs(premium_r), 0.5)
        self.assertGreater(routed.quality_loss_vs(premium_r), 0.0)
        self.assertLess(routed.quality_loss_vs(premium_r), 0.10)

    def test_invalid_floor_rejected(self):
        for bad in (0.0, 1.0, 1.5, -0.2):
            with self.assertRaises(ValueError):
                self.router(bad)

    def test_empty_models_rejected(self):
        with self.assertRaises(ValueError):
            QualityFloorRouter([], self.estimator, self.predictor)
        with self.assertRaises(ValueError):
            RandomRouter([])
        with self.assertRaises(ValueError):
            OracleRouter([])

    def test_always_model_cost_and_latency(self):
        premium_m = self.models[-1]
        r = run_policy(AlwaysModel(premium_m, seed=7), self.test)
        self.assertAlmostEqual(r.mean_cost, premium_m.cost_per_call)
        self.assertAlmostEqual(r.mean_latency_ms, premium_m.latency_ms)
        self.assertEqual(r.final_model_mix, {"premium": 1.0})

    def test_random_router_deterministic(self):
        a = run_policy(RandomRouter(self.models, seed=7), self.test)
        b = run_policy(RandomRouter(self.models, seed=7), self.test)
        self.assertEqual(a.pass_rate, b.pass_rate)
        self.assertEqual(a.final_model_mix, b.final_model_mix)

    def test_random_router_uses_all_tiers(self):
        r = run_policy(RandomRouter(self.models, seed=7), self.test)
        self.assertEqual(set(r.final_model_mix),
                         {"nano", "mini", "mid", "premium"})

    def test_baseline_policies_three(self):
        names = [p.name for p in baseline_policies(self.models, seed=7)]
        self.assertEqual(names, ["always-premium", "always-nano", "random"])

    def test_oracle_holds_floor_in_truth(self):
        oracle = OracleRouter(self.models, quality_floor=0.85, seed=7)
        decisions = [oracle.route(t) for t in self.test]
        # Oracle violates only when even premium's true p < floor.
        violations = [d for d in decisions if d.expected_quality < 0.85]
        for d in violations:
            self.assertEqual(d.final_model, "premium")

    def test_oracle_cheaper_than_premium_better_than_cheapest(self):
        oracle = run_policy(OracleRouter(self.models, 0.85, seed=7), self.test)
        premium_r = run_policy(AlwaysModel(self.models[-1], seed=7), self.test)
        nano_r = run_policy(AlwaysModel(self.models[0], seed=7), self.test)
        self.assertLess(oracle.mean_cost, premium_r.mean_cost)
        self.assertGreater(oracle.pass_rate, nano_r.pass_rate)


class TestCascade(FittedBase):
    def cascade(self, **kw):
        return CascadeRouter(self.models, self.estimator, self.predictor,
                             quality_floor=0.85, seed=7, **kw)

    def test_escalation_pays_both_calls(self):
        # Threshold 1.0 forces escalation whenever first call isn't premium.
        c = self.cascade(confidence_threshold=1.0)
        decisions = [c.route(t) for t in self.test[:200]]
        escalated = [d for d in decisions if d.escalated]
        self.assertTrue(escalated)
        for d in escalated:
            self.assertEqual(len(d.models_called), 2)
            self.assertEqual(d.final_model, "premium")
            first = next(m for m in self.models if m.name == d.models_called[0])
            self.assertAlmostEqual(
                d.cost, first.cost_per_call + self.models[-1].cost_per_call)
            self.assertAlmostEqual(
                d.latency_ms, first.latency_ms + self.models[-1].latency_ms)

    def test_zero_threshold_never_escalates(self):
        c = self.cascade(confidence_threshold=0.0)
        r = run_policy(c, self.test)
        self.assertEqual(r.escalation_rate, 0.0)

    def test_escalation_rate_between(self):
        r = run_policy(self.cascade(), self.test)
        self.assertGreater(r.escalation_rate, 0.0)
        self.assertLess(r.escalation_rate, 0.6)

    def test_escalation_rate_rises_under_shift(self):
        shifted = generate_shifted_tasks(800, seed=103, start_id=60000)
        normal = run_policy(self.cascade(), self.test)
        shifted_r = run_policy(self.cascade(), shifted)
        self.assertGreater(shifted_r.escalation_rate,
                           normal.escalation_rate + 0.2)

    def test_cascade_rescues_quality_under_shift(self):
        shifted = generate_shifted_tasks(800, seed=103, start_id=60000)
        router = QualityFloorRouter(self.models, self.estimator, self.predictor,
                                     quality_floor=0.85, seed=7)
        routed = run_policy(router, shifted)
        cascaded = run_policy(self.cascade(), shifted)
        self.assertGreater(cascaded.pass_rate, routed.pass_rate + 0.02)
        self.assertGreater(cascaded.mean_cost, routed.mean_cost)

    def test_invalid_cascade_params(self):
        with self.assertRaises(ValueError):
            self.cascade(margin=-0.1)
        with self.assertRaises(ValueError):
            self.cascade(confidence_threshold=1.5)
        with self.assertRaises(ValueError):
            CascadeRouter([], self.estimator, self.predictor)


class TestEvaluate(FittedBase):
    def test_run_policy_empty_raises(self):
        with self.assertRaises(ValueError):
            run_policy(RandomRouter(self.models, seed=7), [])

    def test_cost_saved_and_quality_loss_signs(self):
        premium_r = run_policy(AlwaysModel(self.models[-1], seed=7), self.test)
        nano_r = run_policy(AlwaysModel(self.models[0], seed=7), self.test)
        self.assertGreater(nano_r.cost_saved_vs(premium_r), 0.9)
        self.assertGreater(nano_r.quality_loss_vs(premium_r), 0.05)
        self.assertAlmostEqual(premium_r.cost_saved_vs(premium_r), 0.0)

    def test_frontier_monotonic(self):
        rows = frontier(self.test, self.models, self.estimator, self.predictor,
                        (0.70, 0.80, 0.90, 0.95), seed=7)
        costs = [r.mean_cost for r in rows]
        quals = [r.expected_quality for r in rows]
        self.assertEqual(costs, sorted(costs))
        self.assertEqual(quals, sorted(quals))

    def test_floor_violation_rate_bounds(self):
        router = QualityFloorRouter(self.models, self.estimator, self.predictor,
                                     quality_floor=0.85, seed=7)
        decisions = [router.route(t) for t in self.test]
        rate = floor_violation_rate(decisions, 0.85)
        self.assertGreater(rate, 0.0)  # estimator noise: floor not truly held
        self.assertLess(rate, 0.5)
        with self.assertRaises(ValueError):
            floor_violation_rate([], 0.85)

    def test_floor_violation_worse_under_shift(self):
        router = QualityFloorRouter(self.models, self.estimator, self.predictor,
                                     quality_floor=0.85, seed=7)
        shifted = generate_shifted_tasks(800, seed=103, start_id=60000)
        normal = floor_violation_rate([router.route(t) for t in self.test], 0.85)
        shifted_rate = floor_violation_rate(
            [router.route(t) for t in shifted], 0.85)
        self.assertGreater(shifted_rate, normal + 0.2)

    def test_escalation_stats_shape(self):
        cascade = CascadeRouter(self.models, self.estimator, self.predictor,
                                quality_floor=0.85, seed=7)
        stats = escalation_stats([cascade.route(t) for t in self.test])
        self.assertIn("escalation_rate", stats)
        self.assertGreater(stats["mean_cost_escalated"],
                           stats["mean_cost_not_escalated"])
        with self.assertRaises(ValueError):
            escalation_stats([])

    def test_final_model_mix_sums_to_one(self):
        router = QualityFloorRouter(self.models, self.estimator, self.predictor,
                                     quality_floor=0.85, seed=7)
        r = run_policy(router, self.test)
        self.assertAlmostEqual(sum(r.final_model_mix.values()), 1.0)


if __name__ == "__main__":
    unittest.main()
