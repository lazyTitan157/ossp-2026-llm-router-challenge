#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 ossp-2026-llm-router-challenge contributors
# SPDX-License-Identifier: Apache-2.0

"""Knapsack upper bound with perfect knowledge of scores and costs.

This is the yardstick the rest of the project reports against.  A routing
score in isolation says very little: ``all-light`` already scores 0.619 on the
public Dev split and the reachable maximum is 0.803, so the informative number
is the fraction of that 0.184 gap a router actually recovers.

    recovery = (score - all_light) / (oracle - all_light)

The bound is the Lagrangian relaxation of the multiple-choice knapsack, which
is the LP optimum; the integrality gap is under one episode on both public
splits, so it is tight enough to treat as the true ceiling.
"""

from __future__ import annotations

import argparse
import json
import sys
from decimal import Decimal, getcontext
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ossp_router.protocol import (  # noqa: E402
    MODEL_IDS,
    TIERS,
    RoutingPolicy,
    load_bundled_policy,
    load_outcomes,
)

getcontext().prec = 160

TIER_WEIGHTS = {"fast": 0.4, "balanced": 0.3, "premium": 0.3}
BISECTION_STEPS = 200


def load_truth(
    split: str,
    policy: RoutingPolicy,
    episode_ids: Sequence[str] | None = None,
) -> Tuple[List[List[float]], List[List[float]]]:
    """Return per-episode ``(scores, costs)`` from a public outcome file.

    ``episode_ids`` restricts and orders the result, which is how the oracle is
    kept comparable with a router evaluated on the same subset.
    """

    batch = load_outcomes(ROOT / "data" / split / "outcomes.json")
    unit = Decimal(policy.token_unit)
    grouped: Dict[str, Dict[str, Tuple[float, float]]] = {}
    order: List[str] = []
    for outcome in batch.outcomes:
        if outcome.episode_id not in grouped:
            grouped[outcome.episode_id] = {}
            order.append(outcome.episode_id)
        rates = policy.models[outcome.model_id]
        grouped[outcome.episode_id][outcome.model_id] = (
            float(outcome.score),
            float(
                (
                    Decimal(outcome.input_tokens) * rates.input_token_rate
                    + Decimal(outcome.output_tokens) * rates.output_token_rate
                )
                / unit
            ),
        )

    wanted = list(episode_ids) if episode_ids is not None else order
    scores: List[List[float]] = []
    costs: List[List[float]] = []
    for episode_id in wanted:
        record = grouped[episode_id]
        scores.append([record[model_id][0] for model_id in MODEL_IDS])
        costs.append([record[model_id][1] for model_id in MODEL_IDS])
    return scores, costs


def oracle_tier(
    scores: Sequence[Sequence[float]],
    costs: Sequence[Sequence[float]],
    multiplier: float,
) -> Dict[str, Any]:
    """Return the best reachable score for one budget multiplier."""

    episodes = len(scores)
    light_total = sum(row[0] for row in costs)
    cap = light_total * multiplier

    def solve(penalty: float) -> Tuple[List[int], float, float]:
        selection: List[int] = []
        for score_row, cost_row in zip(scores, costs):
            best_model = 0
            best_value = score_row[0] - penalty * cost_row[0] / light_total
            for model in (1, 2):
                value = score_row[model] - penalty * cost_row[model] / light_total
                if value > best_value:
                    best_value = value
                    best_model = model
            selection.append(best_model)
        total_cost = sum(
            costs[index][model] for index, model in enumerate(selection)
        )
        total_score = sum(
            scores[index][model] for index, model in enumerate(selection)
        )
        return selection, total_cost, total_score

    low, high = 0.0, 1.0
    selection, total_cost, total_score = solve(high)
    while total_cost > cap and high < 2.0 ** 40:
        low = high
        high *= 2.0
        selection, total_cost, total_score = solve(high)

    best: Tuple[List[int], float, float] | None = None
    for _step in range(BISECTION_STEPS):
        middle = (low + high) / 2.0
        candidate = solve(middle)
        if candidate[1] <= cap:
            high = middle
            best = candidate
        else:
            low = middle
    if best is None:
        candidate = solve(0.0)
        best = candidate if candidate[1] <= cap else ([0] * episodes, light_total, sum(row[0] for row in scores))

    selection, total_cost, total_score = best
    _unused, upper_cost, upper_score = solve(high)
    bound = (
        upper_score - high * upper_cost / light_total + high * multiplier
    ) / episodes

    counts = [0, 0, 0]
    for model in selection:
        counts[model] += 1
    return {
        "multiplier": multiplier,
        "score": total_score / episodes,
        "ratio": total_cost / light_total,
        "lp_upper_bound": bound,
        "counts": {MODEL_IDS[index]: counts[index] for index in range(3)},
    }


def oracle_report(
    scores: Sequence[Sequence[float]], costs: Sequence[Sequence[float]], policy: RoutingPolicy
) -> Dict[str, Any]:
    episodes = len(scores)
    light_total = sum(row[0] for row in costs)
    baselines = {
        MODEL_IDS[model]: {
            "score": sum(row[model] for row in scores) / episodes,
            "ratio": sum(row[model] for row in costs) / light_total,
        }
        for model in range(3)
    }
    tiers = {
        tier: oracle_tier(
            scores, costs, float(policy.tiers[tier].budget_multiplier)
        )
        for tier in TIERS
    }
    final = sum(TIER_WEIGHTS[tier] * tiers[tier]["score"] for tier in TIERS)
    all_light = baselines[MODEL_IDS[0]]["score"]
    return {
        "episodes": episodes,
        "baselines": baselines,
        "best_of_three": sum(max(row) for row in scores) / episodes,
        "tiers": tiers,
        "weighted_final": final,
        "all_light_final": all_light,
        "recovery_denominator": final - all_light,
    }


def recovery(final_score: float, report: Mapping[str, Any]) -> float:
    """Fraction of the reachable gap over all-light that ``final_score`` covers."""

    denominator = report["recovery_denominator"]
    if denominator <= 0:
        return 0.0
    return (final_score - report["all_light_final"]) / denominator


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", nargs="*", default=["train", "dev"])
    parser.add_argument("--report", type=Path)
    parser.add_argument(
        "--dataset",
        type=Path,
        help=(
            "build_dataset.py 출력 경로. 지정하면 그 데이터셋에 실제로 들어간 "
            "문항으로만 상한을 계산해 라우터 결과와 직접 비교할 수 있게 합니다."
        ),
    )
    args = parser.parse_args(argv)

    policy = load_bundled_policy()
    document: Dict[str, Any] = {}
    for split in args.splits:
        episode_ids = None
        if args.dataset is not None:
            import numpy as np

            archive = np.load(args.dataset / f"{split}.npz", allow_pickle=False)
            episode_ids = [str(value) for value in archive["episode_ids"]]
        scores, costs = load_truth(split, policy, episode_ids)
        report = oracle_report(scores, costs, policy)
        document[split] = report
        print(f"=== {split}  n={report['episodes']}")
        for model_id, values in report["baselines"].items():
            print(
                f"  all-{model_id:<12s} score={values['score']:.6f} "
                f"ratio={values['ratio']:.4f}"
            )
        print(f"  best-of-three        score={report['best_of_three']:.6f}")
        for tier in TIERS:
            entry = report["tiers"][tier]
            counts = entry["counts"]
            print(
                f"  ORACLE {tier:<9s} score={entry['score']:.6f} "
                f"ratio={entry['ratio']:.4f} "
                f"(light/ax31/k1 = {counts['ax31-light']}/{counts['ax31']}/"
                f"{counts['axk1-think']})"
            )
        print(f"  ORACLE weighted final = {report['weighted_final']:.6f}")

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(document, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
