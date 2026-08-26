#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 ossp-2026-llm-router-challenge contributors
# SPDX-License-Identifier: Apache-2.0

"""Choose the tier safety parameters and write them into the artifact.

The public ``hash-regex`` baseline picked its safety factors so that the public
Dev split *just* passed — Premium landed at 3.985 against a 4.0 limit — and
then came out at roughly 4.2 on the scored split, which zeroed the tier.  The
margin had been spent fitting Dev.

This calibration is built to not repeat that:

* it runs on **out-of-fold Train predictions**, never on Dev, so Dev stays a
  genuine held-out check;
* a configuration is accepted only if it keeps the realised ratio inside the
  limit across **every** resampling scenario in ``stress_test.py``, not merely
  on the nominal split; and
* the objective is the score at the *most conservative* setting that still
  passes, so the margin is decided by the error distribution rather than by how
  close to the line the nominal split happens to sit.

Per-tier parameters (``utilization``, ``hard_margin``,
``leverage_cap_fraction``) are independent and are searched per tier.  The two
global knobs — which episodes get upper-quantile accounting, and how far the
upper quantile reaches — are searched in an outer loop because they are shared
by all three tiers.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "training"))

from ossp_router.protocol import MODEL_IDS, TIERS, load_bundled_policy  # noqa: E402
from ossp_router.route.predict import HEAD_NAMES  # noqa: E402

from build_dataset import DEFAULT_OUTPUT, load_split  # noqa: E402
from evaluate import TIER_WEIGHTS, simulate_tier  # noqa: E402
from stress_test import build_scenarios, describe  # noqa: E402

TAIL_WEIGHT_THRESHOLDS = (0.0, 0.005)
TAIL_Z_MULTIPLIERS = (1.0, 1.5)
LEVERAGE_CAPS = (0.04, 0.08, 0.15)
UTILIZATION_LOW = 0.20
UTILIZATION_HIGH = 1.00
UTILIZATION_BISECTION_STEPS = 7
MARGIN_GAP = 0.03
# The stress suite resamples Train, so it measures sampling variation but not
# the error of transferring a model fitted on Train to a genuinely new split.
# A 3% ceiling proved too thin for that second gap: a configuration whose worst
# Train scenario sat at 96.8% of the Fast limit came out at 102% on held-out
# Dev.  Ten percent is the allowance for model transfer on top of resampling.
MAX_WORST_UTILIZATION = 0.90


def load_oof(path: Path) -> List[List[float]]:
    archive = np.load(path, allow_pickle=False)
    columns = [archive[name] for name in HEAD_NAMES]
    rows = columns[0].shape[0]
    return [[float(column[row]) for column in columns] for row in range(rows)]


def _tier_parameters(utilization: float, cap: float) -> Dict[str, float]:
    return {
        "utilization": utilization,
        "hard_margin": min(1.0, utilization + MARGIN_GAP),
        "leverage_cap_fraction": cap,
    }


def evaluate_configuration(
    head_values: Sequence[Sequence[float]],
    content_keys: Sequence[int],
    true_scores: Sequence[Sequence[float]],
    true_costs: Sequence[Sequence[float]],
    scenarios: Sequence[Tuple[str, np.ndarray]],
    *,
    tier: str,
    policy: Any,
    parameters: Mapping[str, float],
    tail_z: Mapping[str, float],
    tail_weight_threshold: float,
    max_worst_utilization: float = MAX_WORST_UTILIZATION,
    stop_on_failure: bool = False,
) -> Dict[str, Any]:
    """Run one tier configuration over every scenario."""

    worst_ratio = 0.0
    worst_name = ""
    nominal_score = 0.0
    failures: List[str] = []
    multiplier = float(policy.tiers[tier].budget_multiplier)
    ceiling = multiplier * max_worst_utilization

    for name, indices in scenarios:
        subset_heads = [head_values[int(row)] for row in indices]
        subset_keys = [content_keys[int(row)] for row in indices]
        subset_scores = [true_scores[int(row)] for row in indices]
        subset_costs = [true_costs[int(row)] for row in indices]
        result = simulate_tier(
            subset_heads,
            subset_keys,
            subset_scores,
            subset_costs,
            tier=tier,
            policy=policy,
            tier_parameters=parameters,
            tail_z=tail_z,
            tail_weight_threshold=tail_weight_threshold,
        )
        if result["realized_ratio"] > worst_ratio:
            worst_ratio = result["realized_ratio"]
            worst_name = name
        if result["realized_ratio"] > ceiling:
            failures.append(name)
            if stop_on_failure:
                break
        if name == "nominal":
            nominal_score = result["realized_score"]

    return {
        "worst_ratio": worst_ratio,
        "worst_scenario": worst_name,
        "worst_utilization": worst_ratio / multiplier,
        "failures": failures,
        "passed": not failures,
        "nominal_score": nominal_score,
    }


def calibrate_tier(
    head_values: Sequence[Sequence[float]],
    content_keys: Sequence[int],
    true_scores: Sequence[Sequence[float]],
    true_costs: Sequence[Sequence[float]],
    scenarios: Sequence[Tuple[str, np.ndarray]],
    *,
    tier: str,
    policy: Any,
    tail_z: Mapping[str, float],
    tail_weight_threshold: float,
) -> Dict[str, Any] | None:
    """Return the highest-scoring tier configuration that survives every scenario.

    Realised spend rises monotonically with ``utilization``, so the largest
    safe value is found by bisection rather than by walking a grid.  Failing
    configurations abandon the scenario loop at the first breach, which is
    what keeps the search affordable over the full suite.
    """

    best: Dict[str, Any] | None = None
    for cap in LEVERAGE_CAPS:
        low, high = 0.0, UTILIZATION_HIGH
        accepted: Dict[str, Any] | None = None
        for step in range(UTILIZATION_BISECTION_STEPS):
            middle = UTILIZATION_HIGH if step == 0 else (low + high) / 2.0
            if middle < UTILIZATION_LOW and step:
                break
            parameters = _tier_parameters(float(middle), cap)
            outcome = evaluate_configuration(
                head_values,
                content_keys,
                true_scores,
                true_costs,
                scenarios,
                tier=tier,
                policy=policy,
                parameters=parameters,
                tail_z=tail_z,
                tail_weight_threshold=tail_weight_threshold,
                stop_on_failure=True,
            )
            if outcome["passed"]:
                accepted = {"parameters": parameters, **outcome}
                if step == 0:
                    break
                low = middle
            else:
                high = middle
        if accepted is None:
            continue
        if best is None or accepted["nominal_score"] > best["nominal_score"]:
            best = accepted
    return best


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--oof", type=Path, default=ROOT / "build" / "train-oof.npz")
    parser.add_argument(
        "--artifact",
        type=Path,
        default=ROOT / "src" / "ossp_router" / "resources" / "router-artifact.v1.json",
    )
    parser.add_argument(
        "--report", type=Path, default=ROOT / "build" / "calibrate-report.json"
    )
    parser.add_argument("--bootstrap", type=int, default=24)
    args = parser.parse_args(argv)

    policy = load_bundled_policy()
    payload = load_split("train", args.dataset)
    head_values = load_oof(args.oof)
    content_keys = [int(value) for value in payload["content_keys"]]
    true_scores = payload["scores"].tolist()
    true_costs = payload["costs"].tolist()

    document = json.loads(args.artifact.read_text(encoding="utf-8"))
    base_tail_z = {key: float(value) for key, value in document["tail_z"].items()}

    all_scenarios = build_scenarios(payload, bootstrap=args.bootstrap)
    # Search and verification use the same suite: a smaller search set let a
    # configuration through that the full suite then rejected.
    search_set = all_scenarios
    print(f"시나리오 {len(all_scenarios)}개 {describe(all_scenarios)}")

    best_global: Dict[str, Any] | None = None
    trials: List[Dict[str, Any]] = []

    for threshold in TAIL_WEIGHT_THRESHOLDS:
        for multiplier in TAIL_Z_MULTIPLIERS:
            tail_z = {
                key: value * multiplier for key, value in base_tail_z.items()
            }
            tiers: Dict[str, Any] = {}
            feasible = True
            for tier in TIERS:
                outcome = calibrate_tier(
                    head_values,
                    content_keys,
                    true_scores,
                    true_costs,
                    search_set,
                    tier=tier,
                    policy=policy,
                    tail_z=tail_z,
                    tail_weight_threshold=threshold,
                )
                if outcome is None:
                    feasible = False
                    break
                tiers[tier] = outcome
            if not feasible:
                continue
            final = sum(
                TIER_WEIGHTS[tier] * tiers[tier]["nominal_score"] for tier in TIERS
            )
            trial = {
                "tail_weight_threshold": threshold,
                "tail_z_multiplier": multiplier,
                "oof_final_score": final,
                "tiers": {
                    tier: {
                        "parameters": tiers[tier]["parameters"],
                        "nominal_score": tiers[tier]["nominal_score"],
                        "worst_utilization": tiers[tier]["worst_utilization"],
                        "worst_scenario": tiers[tier]["worst_scenario"],
                    }
                    for tier in TIERS
                },
            }
            trials.append(trial)
            print(
                f"  threshold={threshold} z×{multiplier}: OOF final={final:.6f} "
                + " ".join(
                    f"{tier}(u={tiers[tier]['parameters']['utilization']:.2f},"
                    f"cap={tiers[tier]['parameters']['leverage_cap_fraction']},"
                    f"worst={tiers[tier]['worst_utilization']:.3f})"
                    for tier in TIERS
                )
            )
            if best_global is None or final > best_global["oof_final_score"]:
                best_global = trial

    if best_global is None:
        print("오류: 모든 시나리오를 통과하는 조합이 없습니다.", file=sys.stderr)
        return 2

    tail_z = {
        key: value * best_global["tail_z_multiplier"]
        for key, value in base_tail_z.items()
    }
    threshold = best_global["tail_weight_threshold"]

    verification: Dict[str, Any] = {}
    for tier in TIERS:
        verification[tier] = evaluate_configuration(
            head_values,
            content_keys,
            true_scores,
            true_costs,
            all_scenarios,
            tier=tier,
            policy=policy,
            parameters=best_global["tiers"][tier]["parameters"],
            tail_z=tail_z,
            tail_weight_threshold=threshold,
        )
        state = "통과" if verification[tier]["passed"] else "실패"
        print(
            f"검증 {tier}: {state} 최악 사용률={verification[tier]['worst_utilization']:.4f} "
            f"({verification[tier]['worst_scenario']})"
        )

    if not all(verification[tier]["passed"] for tier in TIERS):
        print(
            "오류: 전체 시나리오 검증에 실패했습니다. 아티팩트를 갱신하지 않습니다.",
            file=sys.stderr,
        )
        return 2

    document["tier_policy"] = {
        tier: dict(best_global["tiers"][tier]["parameters"]) for tier in TIERS
    }
    document["tail_z"] = tail_z
    document["tail_weight_threshold"] = threshold
    document["training_summary"]["calibration"] = {
        "source": "train-out-of-fold",
        "scenarios_total": len(all_scenarios),
        "scenarios_searched": len(search_set),
        "scenario_families": describe(all_scenarios),
        "tail_z_multiplier": best_global["tail_z_multiplier"],
        "worst_case_utilization": {
            tier: verification[tier]["worst_utilization"] for tier in TIERS
        },
    }
    args.artifact.write_text(
        json.dumps(document, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        + "\n",
        encoding="utf-8",
    )

    report = {
        "selected": best_global,
        "verification": {
            tier: {
                key: value
                for key, value in verification[tier].items()
                if key != "failures"
            }
            for tier in TIERS
        },
        "trials": trials,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"artifact tier_policy 갱신 완료 → {args.artifact}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
