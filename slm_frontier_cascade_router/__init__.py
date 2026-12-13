"""SLM Frontier Cascade Router: complexity + confidence cascade and Pareto tuner."""
from .core import (
    BatchRoutingReport,
    ModelTier,
    ParetoPoint,
    QueryProfile,
    RouterError,
    RouterPolicy,
    RoutingDecision,
    pareto_sweep,
    route_batch,
    route_query,
    score_query_complexity,
)

__version__ = "0.1.0"
__all__ = [
    "BatchRoutingReport",
    "ModelTier",
    "ParetoPoint",
    "QueryProfile",
    "RouterError",
    "RouterPolicy",
    "RoutingDecision",
    "pareto_sweep",
    "route_batch",
    "route_query",
    "score_query_complexity",
]
