"""Unit tests for slm_frontier_cascade_router."""
import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout

from slm_frontier_cascade_router import (
    ModelTier,
    QueryProfile,
    RouterError,
    RouterPolicy,
    pareto_sweep,
    route_batch,
    route_query,
)
from slm_frontier_cascade_router.cli import main


class TestSlmFrontierCascadeRouter(unittest.TestCase):
    def setUp(self) -> None:
        self.slm = ModelTier("slm-8b", 0.0002, 0.0006, 150.0, 0.78, is_frontier=False)
        self.frontier = ModelTier("frontier-r1", 0.005, 0.015, 2000.0, 0.95, is_frontier=True)

    def test_routes_simple_to_slm_and_complex_directly_to_frontier(self) -> None:
        easy = QueryProfile("e1", "Lowercase this name.", 40, 20, slm_confidence=0.95, slm_margin=0.6)
        hard = QueryProfile(
            "h1",
            "Prove correctness and optimize concurrent deadlock in ```def lock(): pass```",
            1500,
            500,
            domain="coding",
            requires_multi_step=True,
            has_code=True,
        )
        d_easy = route_query(easy, self.slm, self.frontier)
        d_hard = route_query(hard, self.slm, self.frontier)
        self.assertEqual(d_easy.selected_model, "slm-8b")
        self.assertFalse(d_easy.escalated)
        self.assertEqual(d_hard.selected_model, "frontier-r1")
        self.assertTrue(d_hard.bypassed_slm)

    def test_low_margin_triggers_escalation_with_combined_cost(self) -> None:
        ambig = QueryProfile("a1", "Classify item", 100, 50, slm_confidence=0.82, slm_margin=0.05)
        dec = route_query(ambig, self.slm, self.frontier, RouterPolicy(min_slm_margin=0.20))
        self.assertTrue(dec.escalated)
        self.assertEqual(dec.selected_model, "frontier-r1")
        self.assertGreater(dec.estimated_latency_ms, self.frontier.avg_latency_ms)

    def test_pareto_sweep_returns_sorted_non_dominated_frontier(self) -> None:
        queries = [
            QueryProfile("q1", "Simple task", 100, 40, slm_confidence=0.9, slm_margin=0.4),
            QueryProfile("q2", "Medium task", 300, 100, slm_confidence=0.65, slm_margin=0.15),
            QueryProfile("q3", "Optimize theorem proof", 800, 300, requires_multi_step=True),
        ]
        pts = pareto_sweep(queries, self.slm, self.frontier)
        self.assertGreaterEqual(len(pts), 1)
        for i in range(len(pts) - 1):
            self.assertLessEqual(pts[i].avg_cost, pts[i + 1].avg_cost)

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(RouterError):
            route_query(
                QueryProfile("x", "hi", 10, 10),
                self.slm,
                self.frontier,
                RouterPolicy(min_slm_confidence=1.5),
            )
        with self.assertRaises(RouterError):
            pareto_sweep([], self.slm, self.frontier)

        empty_batch = route_batch([], self.slm, self.frontier)
        self.assertEqual(empty_batch.total_cost, 0.0)

    def test_cli_demo_and_error(self) -> None:
        out = io.StringIO()
        with redirect_stdout(out):
            rc = main(["--demo"])
        self.assertEqual(rc, 0)
        data = json.loads(out.getvalue())
        self.assertEqual(data["status"], "ok")
        self.assertGreater(data["cost_savings_vs_frontier"], 0.0)

        err = io.StringIO()
        with redirect_stderr(err):
            rc_err = main(["--conf-thresh", "2.0"])
        self.assertEqual(rc_err, 1)
