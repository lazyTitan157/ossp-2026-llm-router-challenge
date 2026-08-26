#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 ossp-2026-llm-router-challenge contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline simulation helpers shared by training, calibration and stress tests.

Every simulation here drives the **runtime** allocator in
``ossp_router.route``.  Re-implementing the allocation rule for offline
evaluation would let the measured numbers drift away from what the container
actually does, which is the specific way a calibration can look healthy and
still miss the budget in the scored run.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ossp_router.protocol import MODEL_IDS, TIERS, RoutingPolicy  # noqa: E402
from ossp_router.route.allocate import allocate  # noqa: E402
from ossp_router.route.cost import build_ratio_table  # noqa: E402

TIER_WEIGHTS = {"fast": 0.4, "balanced": 0.3, "premium": 0.3}


def simulate_tier(
    head_values: Sequence[Sequence[float]],
    content_keys: Sequence[int],
    true_scores: Any,
    true_costs: Any,
    *,
    tier: str,
    policy: RoutingPolicy,
    tier_parameters: Mapping[str, float],
    tail_z: Mapping[str, float],
    tail_weight_threshold: float,
    weights: Sequence[float] | None = None,
) -> Dict[str, Any]:
    """Route one tier on predicted values and score it on the true outcomes.

    ``weights`` optionally reweights episodes for a resampling scenario; the
    router itself never sees them, they only change how the realised ratio and
    score are aggregated (an episode with weight 2 counts twice).
    """

    multiplier = float(policy.tiers[tier].budget_multiplier)
    table = build_ratio_table(
        head_values,
        policy=policy,
        tail_z=tail_z,
        tail_weight_threshold=tail_weight_threshold,
    )
    selection = allocate(
        table,
        content_keys,
        budget_multiplier=multiplier,
        utilization=tier_parameters["utilization"],
        hard_margin=tier_parameters["hard_margin"],
        leverage_cap_fraction=tier_parameters["leverage_cap_fraction"],
    )

    if weights is None:
        multiplicity = [1.0] * len(selection)
    else:
        multiplicity = list(weights)

    light_total = math.fsum(
        count * true_costs[index][0]
        for index, count in enumerate(multiplicity)
    )
    chosen_total = math.fsum(
        count * true_costs[index][model]
        for index, (model, count) in enumerate(zip(selection, multiplicity))
    )
    score_total = math.fsum(
        count * true_scores[index][model]
        for index, (model, count) in enumerate(zip(selection, multiplicity))
    )
    episodes = math.fsum(multiplicity)

    realized_ratio = chosen_total / light_total if light_total > 0 else 1.0
    realized_score = score_total / episodes if episodes > 0 else 0.0
    passed = realized_ratio <= multiplier

    counts = [0, 0, 0]
    for model in selection:
        counts[model] += 1

    return {
        "tier": tier,
        "multiplier": multiplier,
        "predicted_ratio": table.total_ratio(selection),
        "realized_ratio": realized_ratio,
        "realized_score": realized_score,
        "budget_passed": passed,
        "tier_points": realized_score if passed else 0.0,
        "utilization": realized_ratio / multiplier,
        "counts": {MODEL_IDS[index]: counts[index] for index in range(3)},
        "selection": selection,
    }


def simulate_all_tiers(
    head_values: Sequence[Sequence[float]],
    content_keys: Sequence[int],
    true_scores: Any,
    true_costs: Any,
    *,
    policy: RoutingPolicy,
    tier_policy: Mapping[str, Mapping[str, float]],
    tail_z: Mapping[str, float],
    tail_weight_threshold: float,
    weights: Sequence[float] | None = None,
) -> Dict[str, Any]:
    results = {
        tier: simulate_tier(
            head_values,
            content_keys,
            true_scores,
            true_costs,
            tier=tier,
            policy=policy,
            tier_parameters=tier_policy[tier],
            tail_z=tail_z,
            tail_weight_threshold=tail_weight_threshold,
            weights=weights,
        )
        for tier in TIERS
    }
    final = math.fsum(
        TIER_WEIGHTS[tier] * results[tier]["tier_points"] for tier in TIERS
    )
    return {"tiers": results, "final_score": final}


def match_budget(
    head_values: Sequence[Sequence[float]],
    content_keys: Sequence[int],
    true_scores: Any,
    true_costs: Any,
    *,
    tier: str,
    policy: RoutingPolicy,
    tier_parameters: Mapping[str, float],
    tail_z: Mapping[str, float],
    tail_weight_threshold: float,
    target_utilization: float = 0.97,
    steps: int = 24,
) -> Dict[str, Any]:
    """Spend the tier budget up to ``target_utilization`` of the *realised* ratio.

    Comparing two head banks at a fixed ``utilization`` parameter compares two
    things at once: how well each predicts, and how much budget each happens to
    spend.  A model whose cost head is biased low spends more and scores higher
    for a reason that has nothing to do with prediction quality.  Searching for
    the parameter that lands both models on the same realised spend removes
    that confound, so the remaining difference is prediction quality.
    """

    multiplier = float(policy.tiers[tier].budget_multiplier)
    low, high = 0.0, 1.6
    best: Dict[str, Any] | None = None
    for _step in range(steps):
        middle = (low + high) / 2.0
        parameters = dict(tier_parameters)
        parameters["utilization"] = middle
        parameters["hard_margin"] = max(middle, parameters["hard_margin"])
        result = simulate_tier(
            head_values,
            content_keys,
            true_scores,
            true_costs,
            tier=tier,
            policy=policy,
            tier_parameters=parameters,
            tail_z=tail_z,
            tail_weight_threshold=tail_weight_threshold,
        )
        if result["realized_ratio"] <= multiplier * target_utilization:
            best = result
            best["matched_utilization"] = middle
            low = middle
        else:
            high = middle
    if best is None:
        parameters = dict(tier_parameters)
        parameters["utilization"] = 1e-6
        best = simulate_tier(
            head_values,
            content_keys,
            true_scores,
            true_costs,
            tier=tier,
            policy=policy,
            tier_parameters=parameters,
            tail_z=tail_z,
            tail_weight_threshold=tail_weight_threshold,
        )
        best["matched_utilization"] = 0.0
    return best


def match_budget_all_tiers(
    head_values: Sequence[Sequence[float]],
    content_keys: Sequence[int],
    true_scores: Any,
    true_costs: Any,
    *,
    policy: RoutingPolicy,
    tier_policy: Mapping[str, Mapping[str, float]],
    tail_z: Mapping[str, float],
    tail_weight_threshold: float,
    target_utilization: float = 0.97,
) -> Dict[str, Any]:
    results = {
        tier: match_budget(
            head_values,
            content_keys,
            true_scores,
            true_costs,
            tier=tier,
            policy=policy,
            tier_parameters=tier_policy[tier],
            tail_z=tail_z,
            tail_weight_threshold=tail_weight_threshold,
            target_utilization=target_utilization,
        )
        for tier in TIERS
    }
    final = math.fsum(
        TIER_WEIGHTS[tier] * results[tier]["tier_points"] for tier in TIERS
    )
    return {"tiers": results, "final_score": final}


def baseline_scores(true_scores: Any, true_costs: Any) -> Dict[str, Any]:
    """Return the all-light / all-ax31 / all-k1 reference points."""

    episodes = len(true_scores)
    light_total = math.fsum(row[0] for row in true_costs)
    summary = {}
    for model in range(3):
        summary[MODEL_IDS[model]] = {
            "score": math.fsum(row[model] for row in true_scores) / episodes,
            "ratio": math.fsum(row[model] for row in true_costs) / light_total,
        }
    return summary
