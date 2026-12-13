"""CLI entrypoint for slm-frontier-cascade-router."""
import argparse
import json
import sys
from typing import List, Optional

from .core import ModelTier, QueryProfile, RouterError, RouterPolicy, pareto_sweep, route_batch


def _demo_workload() -> List[QueryProfile]:
    return [
        QueryProfile("q1", "Format this date string to ISO-8601.", 80, 40, slm_confidence=0.93, slm_margin=0.50),
        QueryProfile("q2", "Classify customer support ticket priority.", 150, 30, slm_confidence=0.88, slm_margin=0.35),
        QueryProfile("q3", "Prove invariant and refactor concurrent lock deadlock.", 900, 400, domain="coding", requires_multi_step=True, has_code=True),
        QueryProfile("q4", "Draft SQL migration for sharded index.", 300, 160, domain="coding", slm_confidence=0.58, slm_margin=0.10),
    ]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="slm-frontier-cascade-router",
        description="Route queries between SLM and frontier reasoning models with Pareto analysis.",
    )
    parser.add_argument("--complexity-thresh", type=float, default=0.72, help="Direct frontier threshold")
    parser.add_argument("--conf-thresh", type=float, default=0.75, help="SLM confidence threshold")
    parser.add_argument("--margin-thresh", type=float, default=0.20, help="SLM probability margin threshold")
    parser.add_argument("--demo", action="store_true", help="Run built-in cascade routing demo")
    args = parser.parse_args(argv)

    try:
        slm = ModelTier("slm-8b", 0.0002, 0.0006, 160.0, 0.78, is_frontier=False)
        frontier = ModelTier("frontier-r1", 0.005, 0.015, 1800.0, 0.95, is_frontier=True)
        queries = _demo_workload()
        rep = route_batch(
            queries,
            slm,
            frontier,
            RouterPolicy(args.complexity_thresh, args.conf_thresh, args.margin_thresh),
        )
        pareto = pareto_sweep(queries, slm, frontier)
        print(
            json.dumps(
                {
                    "status": "ok",
                    "slm_only_rate": rep.slm_only_rate,
                    "escalation_rate": rep.escalation_rate,
                    "direct_frontier_rate": rep.direct_frontier_rate,
                    "cost_savings_vs_frontier": rep.cost_savings_vs_frontier,
                    "expected_accuracy": rep.expected_accuracy,
                    "pareto_points": len(pareto),
                },
                indent=2,
            )
        )
        return 0
    except RouterError as exc:
        print(json.dumps({"status": "error", "error": str(exc)}, indent=2), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
