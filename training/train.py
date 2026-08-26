#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 ossp-2026-llm-router-challenge contributors
# SPDX-License-Identifier: Apache-2.0

"""Fit the ridge head bank on public Train and export the runtime artifact.

Ten heads share one design matrix ``[standardised dense | scaled hashed bins]``:

===========================  ==========================================
head                         target
===========================  ==========================================
score_light                  s_light
gain_ax31                    s_ax31 - s_light
gain_k1                      s_k1 - s_ax31
log_input_tokens             log(input_tokens of light)
log_output_tokens_light      log(output_tokens of light)
log_ratio_ax31_mu            log(c_ax31 / c_light)
log_ratio_k1_mu              log(c_k1 / c_light)
runaway_light                1[output_tokens of light >= theta]
log_ratio_ax31_sigma         |out-of-fold residual of the ax31 mu head|
log_ratio_k1_sigma           |out-of-fold residual of the k1 mu head|
===========================  ==========================================

**On regressing gains rather than absolute scores.**  It is tempting to argue
that fitting ``s_light`` and ``s_ax31`` separately and subtracting loses the
increment signal, so the increment should be the regression target.  For this
estimator that argument is simply wrong, and the grid search confirmed it by
returning bit-identical results for both: ridge is a *linear* operator on the
target, so with one shared design matrix and one shared alpha, fitting
``s_ax31 - s_light`` and subtracting two fits give the same coefficients.  The
choice would only matter with per-head regularisation or a non-linear learner.
The heads below are therefore written in increment form purely because that is
what the allocator consumes.

**Relative cost, not absolute cost.**  The heads predict ``log r`` directly.
A multiplicative bias in the light-cost model then cancels between the ratio
and the weight (see ``ossp_router.route.cost``), which is the property that has
to hold when the scored split's length distribution is not published.

The ``sigma`` heads turn the point predictions into an upper quantile: the
budget is accounted with ``exp(mu + z * sigma)`` on the heavy tail, where ``z``
is calibrated out-of-fold to the requested coverage.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "training"))

from ossp_router.protocol import (  # noqa: E402
    MODEL_IDS,
    TIERS,
    load_bundled_policy,
    policy_sha256,
)
from ossp_router.route import ARTIFACT_SCHEMA_VERSION, ARTIFACT_TYPE  # noqa: E402
from ossp_router.route.features import (  # noqa: E402
    DENSE_FEATURE_NAMES,
    FEATURE_VERSION,
    HASH_ALGORITHM,
)
from ossp_router.route.predict import HEAD_NAMES  # noqa: E402

from build_dataset import DEFAULT_OUTPUT, load_split  # noqa: E402
from evaluate import match_budget_all_tiers  # noqa: E402

STAGE_ONE_HEADS = (
    "score_light",
    "gain_ax31",
    "gain_k1",
    "log_input_tokens",
    "log_output_tokens_light",
    "log_ratio_ax31_mu",
    "log_ratio_k1_mu",
    "runaway_light",
)
STAGE_TWO_HEADS = ("log_ratio_ax31_sigma", "log_ratio_k1_sigma")

DEFAULT_ALPHAS = (0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0)
DEFAULT_BIN_SCALES = (0.5, 1.0, 2.0, 4.0, 8.0)
DEFAULT_FOLDS = 5
DEFAULT_TAIL_QUANTILE = 0.90
DEFAULT_TAIL_WEIGHT_THRESHOLD = 0.005
RUNAWAY_QUANTILE = 0.95
# Width of the plateau treated as a tie when selecting hyperparameters.
SELECTION_TOLERANCE = 0.002

# Reference parameters used only while selecting (alpha, bin_scale).  The
# shipped values are chosen later by calibrate.py against the stress suite.
REFERENCE_TIER_POLICY = {
    "fast": {"utilization": 0.94, "hard_margin": 0.97, "leverage_cap_fraction": 0.08},
    "balanced": {"utilization": 0.90, "hard_margin": 0.94, "leverage_cap_fraction": 0.06},
    "premium": {"utilization": 0.84, "hard_margin": 0.88, "leverage_cap_fraction": 0.05},
}


def expand_bins(payload: Mapping[str, Any], hash_bins: int) -> np.ndarray:
    rows = payload["dense"].shape[0]
    matrix = np.zeros((rows, hash_bins), dtype=np.float64)
    indptr = payload["indptr"]
    indices = payload["indices"]
    values = payload["values"]
    for row in range(rows):
        start, stop = int(indptr[row]), int(indptr[row + 1])
        matrix[row, indices[start:stop]] = values[start:stop]
    return matrix


def build_targets(payload: Mapping[str, Any], runaway_threshold: float) -> Dict[str, np.ndarray]:
    """Return the stage-one targets in head space."""

    scores = payload["scores"]
    costs = payload["costs"]
    tokens = payload["tokens"]
    light_cost = np.maximum(costs[:, 0], 1e-12)
    return {
        "score_light": scores[:, 0],
        "gain_ax31": scores[:, 1] - scores[:, 0],
        "gain_k1": scores[:, 2] - scores[:, 1],
        "log_input_tokens": np.log(np.maximum(tokens[:, 0], 1.0)),
        "log_output_tokens_light": np.log(np.maximum(tokens[:, 1], 1.0)),
        "log_ratio_ax31_mu": np.log(np.maximum(costs[:, 1], 1e-12) / light_cost),
        "log_ratio_k1_mu": np.log(np.maximum(costs[:, 2], 1e-12) / light_cost),
        "runaway_light": (tokens[:, 1] >= runaway_threshold).astype(np.float64),
    }


def _fold_ids(rows: int, folds: int) -> np.ndarray:
    return np.arange(rows) % folds


def _dual_oof(
    gram: np.ndarray, targets: np.ndarray, alpha: float, folds: int
) -> np.ndarray:
    """Out-of-fold predictions of a dual-form ridge over a shared Gram matrix."""

    rows = gram.shape[0]
    ids = _fold_ids(rows, folds)
    predictions = np.zeros_like(targets)
    identity = np.eye(rows, dtype=bool)  # placeholder, replaced per fold below
    del identity
    for fold in range(folds):
        validation = ids == fold
        training = ~validation
        block = gram[np.ix_(training, training)].copy()
        block[np.diag_indices_from(block)] += alpha
        offset = targets[training].mean(axis=0)
        dual = np.linalg.solve(block, targets[training] - offset)
        predictions[validation] = (
            gram[np.ix_(validation, training)] @ dual + offset
        )
    return predictions


def _dual_full(
    gram: np.ndarray, targets: np.ndarray, alpha: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(dual coefficients, target means)`` fitted on every row."""

    block = gram.copy()
    block[np.diag_indices_from(block)] += alpha
    offset = targets.mean(axis=0)
    return np.linalg.solve(block, targets - offset), offset


def calibrate_tail_z(
    actual: np.ndarray, mu: np.ndarray, sigma: np.ndarray, quantile: float
) -> float:
    """Smallest ``z >= 0`` whose ``mu + z*sigma`` covers ``quantile`` of ``actual``."""

    scale = np.clip(np.abs(sigma), 0.05, 3.0)
    low, high = 0.0, 12.0
    for _step in range(60):
        middle = (low + high) / 2.0
        coverage = float(np.mean(actual <= mu + middle * scale))
        if coverage >= quantile:
            high = middle
        else:
            low = middle
    return high


def spearman(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Rank correlation: the allocator only needs the ordering to be right."""

    if np.std(actual) <= 0 or np.std(predicted) <= 0:
        return 0.0
    left = np.argsort(np.argsort(actual)).astype(np.float64)
    right = np.argsort(np.argsort(predicted)).astype(np.float64)
    return float(np.corrcoef(left, right)[0, 1])


def normalized_mse(actual: np.ndarray, predicted: np.ndarray) -> float:
    variance = float(np.var(actual))
    if variance <= 0:
        return 0.0
    return float(np.mean((actual - predicted) ** 2) / variance)


def head_matrix(oof: Mapping[str, np.ndarray], rows: int) -> List[List[float]]:
    """Stack per-head vectors into the row-major layout the runtime expects."""

    return [
        [float(oof[name][row]) for name in HEAD_NAMES] for row in range(rows)
    ]


def fit(
    payload: Mapping[str, Any],
    *,
    alphas: Sequence[float],
    bin_scales: Sequence[float],
    folds: int,
    tail_quantile: float,
    tail_weight_threshold: float,
    match_target: float,
) -> Dict[str, Any]:
    policy = load_bundled_policy()
    hash_bins = int(payload["meta"]["hash_bins"])
    dense_raw = payload["dense"]
    rows = dense_raw.shape[0]

    mean = dense_raw.mean(axis=0)
    scale = dense_raw.std(axis=0)
    scale[scale < 1e-9] = 1.0
    dense = (dense_raw - mean) / scale
    bins = expand_bins(payload, hash_bins)

    runaway_threshold = float(np.quantile(payload["tokens"][:, 1], RUNAWAY_QUANTILE))
    targets = build_targets(payload, runaway_threshold)

    gram_dense = dense @ dense.T
    gram_bins = bins @ bins.T

    content_keys = [int(value) for value in payload["content_keys"]]
    true_scores = payload["scores"].tolist()
    true_costs = payload["costs"].tolist()

    best: Dict[str, Any] | None = None
    trials: List[Dict[str, Any]] = []

    stage_one_raw = np.column_stack([targets[name] for name in STAGE_ONE_HEADS])
    if True:
        for bin_scale in bin_scales:
            gram = gram_dense + (bin_scale ** 2) * gram_bins
            for alpha in alphas:
                oof_one = _dual_oof(gram, stage_one_raw, alpha, folds)
                oof: Dict[str, np.ndarray] = {
                    name: oof_one[:, index]
                    for index, name in enumerate(STAGE_ONE_HEADS)
                }
                stage_two_raw = np.column_stack(
                    [
                        np.abs(targets["log_ratio_ax31_mu"] - oof["log_ratio_ax31_mu"]),
                        np.abs(targets["log_ratio_k1_mu"] - oof["log_ratio_k1_mu"]),
                    ]
                )
                oof_two = _dual_oof(gram, stage_two_raw, alpha, folds)
                oof["log_ratio_ax31_sigma"] = oof_two[:, 0]
                oof["log_ratio_k1_sigma"] = oof_two[:, 1]

                tail_z = {
                    MODEL_IDS[1]: calibrate_tail_z(
                        targets["log_ratio_ax31_mu"],
                        oof["log_ratio_ax31_mu"],
                        oof["log_ratio_ax31_sigma"],
                        tail_quantile,
                    ),
                    MODEL_IDS[2]: calibrate_tail_z(
                        targets["log_ratio_k1_mu"],
                        oof["log_ratio_k1_mu"],
                        oof["log_ratio_k1_sigma"],
                        tail_quantile,
                    ),
                }

                matched = match_budget_all_tiers(
                    head_matrix(oof, rows),
                    content_keys,
                    true_scores,
                    true_costs,
                    policy=policy,
                    tier_policy=REFERENCE_TIER_POLICY,
                    tail_z=tail_z,
                    tail_weight_threshold=tail_weight_threshold,
                    target_utilization=match_target,
                )
                error = float(
                    np.mean(
                        [
                            normalized_mse(targets[name], oof[name])
                            for name in STAGE_ONE_HEADS
                        ]
                    )
                )
                trial = {
                    "alpha": alpha,
                    "bin_scale": bin_scale,
                    "oof_normalized_mse": error,
                    "oof_matched_final_score": matched["final_score"],
                    "oof_matched_utilization": {
                        tier: matched["tiers"][tier]["matched_utilization"]
                        for tier in TIERS
                    },
                }
                trials.append(trial)
                # The top of the grid is a plateau a few thousandths wide, and
                # picking the single best out-of-fold score there is selection
                # noise.  Bucket the objective and prefer the simpler fit —
                # lower out-of-fold error — inside the winning bucket.
                rank = (
                    -round(matched["final_score"] / SELECTION_TOLERANCE),
                    error,
                )
                if best is None or rank < best["rank"]:
                    best = {
                        "rank": rank,
                        "alpha": alpha,
                        "bin_scale": bin_scale,
                        "gram": gram,
                        "oof": oof,
                        "tail_z": tail_z,
                        "trial": trial,
                    }

    assert best is not None
    alpha = best["alpha"]
    bin_scale = best["bin_scale"]
    gram = best["gram"]
    oof = best["oof"]

    design = np.hstack([dense, bin_scale * bins])
    stage_two_full = np.column_stack(
        [
            np.abs(targets["log_ratio_ax31_mu"] - oof["log_ratio_ax31_mu"]),
            np.abs(targets["log_ratio_k1_mu"] - oof["log_ratio_k1_mu"]),
        ]
    )
    dual_one, offset_one = _dual_full(gram, stage_one_raw, alpha)
    dual_two, offset_two = _dual_full(gram, stage_two_full, alpha)

    coefficients_one = design.T @ dual_one
    intercepts_one = offset_one
    coefficients_two = design.T @ dual_two
    intercepts_two = offset_two

    coefficients = np.hstack([coefficients_one, coefficients_two])
    intercepts = np.concatenate([intercepts_one, intercepts_two])

    order = list(STAGE_ONE_HEADS) + list(STAGE_TWO_HEADS)
    index_of = {name: position for position, name in enumerate(order)}
    permutation = [index_of[name] for name in HEAD_NAMES]
    coefficients = coefficients[:, permutation]
    intercepts = intercepts[permutation]

    dense_count = len(DENSE_FEATURE_NAMES)
    dense_coefficients = coefficients[:dense_count, :] / scale[:, None]
    bin_coefficients = coefficients[dense_count:, :] * bin_scale
    folded_intercepts = intercepts - (
        coefficients[:dense_count, :] * (mean / scale)[:, None]
    ).sum(axis=0)

    diagnostics = {
        name: {
            "oof_normalized_mse": normalized_mse(targets[name], oof[name]),
            "oof_spearman": spearman(targets[name], oof[name]),
        }
        for name in STAGE_ONE_HEADS
    }
    for model_id, mu_name, sigma_name in (
        (MODEL_IDS[1], "log_ratio_ax31_mu", "log_ratio_ax31_sigma"),
        (MODEL_IDS[2], "log_ratio_k1_mu", "log_ratio_k1_sigma"),
    ):
        upper = oof[mu_name] + best["tail_z"][model_id] * np.clip(
            np.abs(oof[sigma_name]), 0.05, 3.0
        )
        diagnostics[sigma_name] = {
            "oof_upper_quantile_coverage": float(
                np.mean(targets[mu_name] <= upper)
            ),
            "tail_z": best["tail_z"][model_id],
        }

    return {
        "alpha": alpha,
        "bin_scale": bin_scale,
        "hash_bins": hash_bins,
        "intercepts": folded_intercepts,
        "dense_coefficients": dense_coefficients,
        "bin_coefficients": bin_coefficients,
        "tail_z": best["tail_z"],
        "tail_weight_threshold": tail_weight_threshold,
        "runaway_threshold": runaway_threshold,
        "oof": oof,
        "diagnostics": diagnostics,
        "trials": trials,
        "selected_trial": best["trial"],
        "policy_id": policy.policy_id,
        "policy_sha256": policy_sha256(policy),
    }


def artifact_document(
    model: Mapping[str, Any], payload: Mapping[str, Any], folds: int
) -> Dict[str, Any]:
    return {
        "artifact_type": ARTIFACT_TYPE,
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "feature_version": FEATURE_VERSION,
        "hash_algorithm": HASH_ALGORITHM,
        "hash_bins": int(model["hash_bins"]),
        "dense_feature_names": list(DENSE_FEATURE_NAMES),
        "head_names": list(HEAD_NAMES),
        "model_ids": list(MODEL_IDS),
        "policy_id": model["policy_id"],
        "policy_sha256": model["policy_sha256"],
        "intercepts": [float(value) for value in model["intercepts"]],
        "dense_coefficients": [
            [float(value) for value in row] for row in model["dense_coefficients"]
        ],
        "bin_coefficients": [
            [float(value) for value in row] for row in model["bin_coefficients"]
        ],
        "tail_z": {key: float(value) for key, value in model["tail_z"].items()},
        "tail_weight_threshold": float(model["tail_weight_threshold"]),
        "runaway_threshold_tokens": float(model["runaway_threshold"]),
        "tier_policy": {
            tier: dict(values) for tier, values in REFERENCE_TIER_POLICY.items()
        },
        "training_summary": {
            "optimizer": "numpy-dual-ridge-oof-grid-v1",
            "folds": folds,
            "ridge_alpha": float(model["alpha"]),
            "bin_scale": float(model["bin_scale"]),
            "hash_bins": int(model["hash_bins"]),
            "train_episodes": int(payload["meta"]["episodes"]),
            "train_input_path": payload["meta"]["input_path"],
            "train_input_sha256": payload["meta"]["input_sha256"],
            "train_outcomes_sha256": payload["meta"]["outcomes_sha256"],
            "complete_public_split": bool(payload["meta"]["complete_public_split"]),
            "tail_quantile_target": DEFAULT_TAIL_QUANTILE,
            "runaway_quantile": RUNAWAY_QUANTILE,
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--artifact",
        type=Path,
        default=ROOT / "src" / "ossp_router" / "resources" / "router-artifact.v1.json",
    )
    parser.add_argument("--report", type=Path, default=ROOT / "build" / "train-report.json")
    parser.add_argument("--oof", type=Path, default=ROOT / "build" / "train-oof.npz")
    parser.add_argument("--folds", type=int, default=DEFAULT_FOLDS)
    parser.add_argument("--alphas", type=float, nargs="*", default=list(DEFAULT_ALPHAS))
    parser.add_argument(
        "--bin-scales", type=float, nargs="*", default=list(DEFAULT_BIN_SCALES)
    )
    parser.add_argument("--match-target", type=float, default=0.97)
    parser.add_argument("--tail-quantile", type=float, default=DEFAULT_TAIL_QUANTILE)
    parser.add_argument(
        "--tail-weight-threshold",
        type=float,
        default=DEFAULT_TAIL_WEIGHT_THRESHOLD,
    )
    args = parser.parse_args(argv)

    payload = load_split("train", args.dataset)
    model = fit(
        payload,
        alphas=args.alphas,
        bin_scales=args.bin_scales,
        folds=args.folds,
        tail_quantile=args.tail_quantile,
        tail_weight_threshold=args.tail_weight_threshold,
        match_target=args.match_target,
    )

    document = artifact_document(model, payload, args.folds)
    args.artifact.parent.mkdir(parents=True, exist_ok=True)
    args.artifact.write_text(
        json.dumps(document, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        + "\n",
        encoding="utf-8",
    )

    args.oof.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.oof,
        **{name: model["oof"][name] for name in HEAD_NAMES},
    )

    report = {
        "selected": model["selected_trial"],
        "diagnostics": model["diagnostics"],
        "trials": model["trials"],
        "artifact_path": str(args.artifact.relative_to(ROOT)),
        "artifact_bytes": args.artifact.stat().st_size,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    print(
        f"선택: alpha={model['alpha']} "
        f"bin_scale={model['bin_scale']} "
        f"OOF matched final={model['selected_trial']['oof_matched_final_score']:.6f}"
    )
    for name in HEAD_NAMES:
        entry = model["diagnostics"].get(name)
        if entry and "oof_normalized_mse" in entry:
            print(
                f"  {name:<24s} nMSE={entry['oof_normalized_mse']:.4f} "
                f"spearman={entry['oof_spearman']:+.4f}"
            )
        elif entry:
            print(
                f"  {name:<24s} coverage={entry['oof_upper_quantile_coverage']:.4f} "
                f"z={entry['tail_z']:.3f}"
            )
    print(f"artifact → {args.artifact}  ({args.artifact.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
