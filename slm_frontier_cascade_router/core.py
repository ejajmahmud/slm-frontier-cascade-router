"""Core SLM-to-frontier cascade routing, complexity scoring, and Pareto frontier solver."""
import re
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple


HARD_CUE_RE = re.compile(
    r"\b(prove|theorem|derive|optimize|concurrent|deadlock|refactor|architecture|tradeoff|invariant|sql|regex)\b",
    re.IGNORECASE,
)
CODE_CUE_RE = re.compile(r"(```|def\s+\w+|class\s+\w+|SELECT\s+|=>|\{\s*\n)")


class RouterError(ValueError):
    """Raised on invalid model tiers, router policies, or query profiles."""


@dataclass(frozen=True)
class ModelTier:
    """Cost, latency, and accuracy profile for an LLM tier."""

    name: str
    cost_per_1k_input: float
    cost_per_1k_output: float
    avg_latency_ms: float
    base_accuracy: float
    is_frontier: bool = False

    def estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        return (
            (input_tokens / 1000.0) * self.cost_per_1k_input
            + (output_tokens / 1000.0) * self.cost_per_1k_output
        )


@dataclass(frozen=True)
class QueryProfile:
    """Incoming query metadata and optional SLM confidence probe."""

    query_id: str
    prompt: str
    estimated_input_tokens: int
    estimated_output_tokens: int
    domain: str = "general"
    requires_multi_step: bool = False
    has_code: bool = False
    slm_confidence: Optional[float] = None
    slm_margin: Optional[float] = None


@dataclass(frozen=True)
class RouterPolicy:
    """Thresholds governing direct frontier bypass and SLM-to-frontier escalation."""

    direct_frontier_complexity: float = 0.72
    min_slm_confidence: float = 0.75
    min_slm_margin: float = 0.20


@dataclass(frozen=True)
class RoutingDecision:
    """Routing outcome for a single query."""

    query_id: str
    selected_model: str
    complexity_score: float
    bypassed_slm: bool
    escalated: bool
    reason: str
    estimated_cost: float
    estimated_latency_ms: float
    expected_accuracy: float


@dataclass(frozen=True)
class BatchRoutingReport:
    """Aggregated routing metrics across a query workload."""

    decisions: Tuple[RoutingDecision, ...]
    slm_only_rate: float
    escalation_rate: float
    direct_frontier_rate: float
    total_cost: float
    avg_cost: float
    avg_latency_ms: float
    expected_accuracy: float
    cost_savings_vs_frontier: float


@dataclass(frozen=True)
class ParetoPoint:
    """Non-dominated (complexity_threshold, confidence_threshold) operating point."""

    direct_frontier_complexity: float
    min_slm_confidence: float
    avg_cost: float
    expected_accuracy: float
    avg_latency_ms: float
    slm_only_rate: float


def _validate_tier(tier: ModelTier) -> None:
    if tier.cost_per_1k_input < 0 or tier.cost_per_1k_output < 0 or tier.avg_latency_ms <= 0:
        raise RouterError(f"Invalid cost or latency on tier {tier.name}")
    if not (0.0 <= tier.base_accuracy <= 1.0):
        raise RouterError(f"base_accuracy must be in [0, 1] on tier {tier.name}")


def _validate_policy(policy: RouterPolicy) -> None:
    for val, name in (
        (policy.direct_frontier_complexity, "direct_frontier_complexity"),
        (policy.min_slm_confidence, "min_slm_confidence"),
        (policy.min_slm_margin, "min_slm_margin"),
    ):
        if not (0.0 <= val <= 1.0):
            raise RouterError(f"{name} must be in [0.0, 1.0].")


def score_query_complexity(query: QueryProfile) -> float:
    """Heuristic complexity score in [0.0, 1.0] based on cues, structure, and length."""
    score = 0.15
    if query.requires_multi_step:
        score += 0.30
    if query.has_code or CODE_CUE_RE.search(query.prompt):
        score += 0.22
    hard_hits = len(HARD_CUE_RE.findall(query.prompt))
    score += min(0.28, hard_hits * 0.11)
    if query.domain.lower() in {"math", "coding", "security", "reasoning", "legal"}:
        score += 0.12
    token_factor = min(0.15, (query.estimated_input_tokens / 4000.0) * 0.15)
    score += token_factor
    return round(min(1.0, max(0.0, score)), 4)


def _effective_accuracy(tier: ModelTier, complexity: float) -> float:
    penalty = complexity * (0.06 if tier.is_frontier else 0.32)
    return round(max(0.05, min(1.0, tier.base_accuracy - penalty)), 4)


def route_query(
    query: QueryProfile,
    slm: ModelTier,
    frontier: ModelTier,
    policy: Optional[RouterPolicy] = None,
) -> RoutingDecision:
    """Route a single query using pre-flight complexity gate and SLM confidence cascade."""
    cfg = policy or RouterPolicy()
    _validate_tier(slm)
    _validate_tier(frontier)
    _validate_policy(cfg)
    if query.estimated_input_tokens < 0 or query.estimated_output_tokens < 0:
        raise RouterError(f"Token estimates cannot be negative on query {query.query_id}")

    complexity = score_query_complexity(query)
    slm_cost = slm.estimate_cost(query.estimated_input_tokens, query.estimated_output_tokens)
    frontier_cost = frontier.estimate_cost(query.estimated_input_tokens, query.estimated_output_tokens)

    if complexity >= cfg.direct_frontier_complexity:
        return RoutingDecision(
            query_id=query.query_id,
            selected_model=frontier.name,
            complexity_score=complexity,
            bypassed_slm=True,
            escalated=False,
            reason="complexity_gate_bypass",
            estimated_cost=round(frontier_cost, 6),
            estimated_latency_ms=round(frontier.avg_latency_ms, 4),
            expected_accuracy=_effective_accuracy(frontier, complexity),
        )

    # Probe SLM confidence & margin (fallback heuristic from complexity if not provided)
    conf = (
        query.slm_confidence
        if query.slm_confidence is not None
        else max(0.1, min(0.98, 0.95 - 0.55 * complexity))
    )
    margin = (
        query.slm_margin
        if query.slm_margin is not None
        else max(0.02, min(0.85, 0.55 - 0.50 * complexity))
    )

    if conf < cfg.min_slm_confidence or margin < cfg.min_slm_margin:
        return RoutingDecision(
            query_id=query.query_id,
            selected_model=frontier.name,
            complexity_score=complexity,
            bypassed_slm=False,
            escalated=True,
            reason="low_slm_confidence_or_margin",
            estimated_cost=round(slm_cost + frontier_cost, 6),
            estimated_latency_ms=round(slm.avg_latency_ms + frontier.avg_latency_ms, 4),
            expected_accuracy=_effective_accuracy(frontier, complexity),
        )

    return RoutingDecision(
        query_id=query.query_id,
        selected_model=slm.name,
        complexity_score=complexity,
        bypassed_slm=False,
        escalated=False,
        reason="slm_confident_accept",
        estimated_cost=round(slm_cost, 6),
        estimated_latency_ms=round(slm.avg_latency_ms, 4),
        expected_accuracy=_effective_accuracy(slm, complexity),
    )


def route_batch(
    queries: Sequence[QueryProfile],
    slm: ModelTier,
    frontier: ModelTier,
    policy: Optional[RouterPolicy] = None,
) -> BatchRoutingReport:
    """Route a batch of queries and aggregate cost, latency, and accuracy metrics."""
    cfg = policy or RouterPolicy()
    if not queries:
        return BatchRoutingReport((), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    decisions = tuple(route_query(q, slm, frontier, cfg) for q in queries)
    n = len(decisions)
    slm_only = sum(1 for d in decisions if not d.bypassed_slm and not d.escalated)
    escalated = sum(1 for d in decisions if d.escalated)
    bypassed = sum(1 for d in decisions if d.bypassed_slm)
    total_cost = sum(d.estimated_cost for d in decisions)
    always_frontier_cost = sum(
        frontier.estimate_cost(q.estimated_input_tokens, q.estimated_output_tokens)
        for q in queries
    )
    savings = (
        (always_frontier_cost - total_cost) / always_frontier_cost
        if always_frontier_cost > 0
        else 0.0
    )

    return BatchRoutingReport(
        decisions=decisions,
        slm_only_rate=round(slm_only / n, 4),
        escalation_rate=round(escalated / n, 4),
        direct_frontier_rate=round(bypassed / n, 4),
        total_cost=round(total_cost, 6),
        avg_cost=round(total_cost / n, 6),
        avg_latency_ms=round(sum(d.estimated_latency_ms for d in decisions) / n, 4),
        expected_accuracy=round(sum(d.expected_accuracy for d in decisions) / n, 4),
        cost_savings_vs_frontier=round(savings, 4),
    )


def pareto_sweep(
    queries: Sequence[QueryProfile],
    slm: ModelTier,
    frontier: ModelTier,
    complexity_grid: Sequence[float] = (0.4, 0.55, 0.7, 0.85),
    confidence_grid: Sequence[float] = (0.55, 0.70, 0.85),
    margin_threshold: float = 0.20,
) -> Tuple[ParetoPoint, ...]:
    """Sweep threshold combinations and return Pareto-optimal cost vs accuracy points."""
    if not queries:
        raise RouterError("queries cannot be empty for pareto_sweep.")

    candidates: List[ParetoPoint] = []
    for c_th in complexity_grid:
        for k_th in confidence_grid:
            rep = route_batch(
                queries,
                slm,
                frontier,
                RouterPolicy(
                    direct_frontier_complexity=c_th,
                    min_slm_confidence=k_th,
                    min_slm_margin=margin_threshold,
                ),
            )
            candidates.append(
                ParetoPoint(
                    direct_frontier_complexity=c_th,
                    min_slm_confidence=k_th,
                    avg_cost=rep.avg_cost,
                    expected_accuracy=rep.expected_accuracy,
                    avg_latency_ms=rep.avg_latency_ms,
                    slm_only_rate=rep.slm_only_rate,
                )
            )

    # Filter to non-dominated points (lower cost, higher accuracy)
    pareto: List[ParetoPoint] = []
    for pt in candidates:
        dominated = False
        for other in candidates:
            if (
                other.avg_cost <= pt.avg_cost
                and other.expected_accuracy >= pt.expected_accuracy
                and (other.avg_cost < pt.avg_cost or other.expected_accuracy > pt.expected_accuracy)
            ):
                dominated = True
                break
        if not dominated and not any(
            abs(p.avg_cost - pt.avg_cost) < 1e-9 and abs(p.expected_accuracy - pt.expected_accuracy) < 1e-9
            for p in pareto
        ):
            pareto.append(pt)

    pareto.sort(key=lambda p: (p.avg_cost, -p.expected_accuracy))
    return tuple(pareto)
