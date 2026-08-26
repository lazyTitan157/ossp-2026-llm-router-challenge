#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 ossp-2026-llm-router-challenge contributors
# SPDX-License-Identifier: Apache-2.0

"""Resampling scenarios for budget-safety validation.

A scenario is a list of row indices, so the router is re-run on a genuinely
different batch rather than having its result reweighted afterwards.  That
distinction matters: the router normalises the weights ``w_i`` over whatever
batch it receives, so changing the batch composition changes the allocation
itself, not only how the outcome is scored.

Three families, in increasing order of how much they hurt:

``subgroup``
    Over- and under-represent content clusters (mathematics, code, long
    context, Korean).  Models the scored split having a different task mix.

``heavy``
    Vary how many of the heaviest episodes appear, from none to three copies.
    This is the family that matters most.  On public Dev the three heaviest
    episodes hold 12.7% of the entire baseline budget, and a single mis-priced
    upgrade on the heaviest one adds 47.6% of the light total — nearly twice
    the whole Fast headroom.  Budget overruns come from this tail, not from
    gentle distribution drift.

``bootstrap``
    Plain resampling with replacement, for the ordinary sampling variation of
    a split of this size.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ossp_router.route.features import DENSE_FEATURE_NAMES  # noqa: E402

_FEATURE_INDEX = {name: index for index, name in enumerate(DENSE_FEATURE_NAMES)}

SUBGROUP_FEATURES = (
    ("math", "log_math_verb_count"),
    ("code", "log_code_keyword_count"),
    ("long_context", "long_context_4k"),
    ("korean", "hangul_ratio"),
    ("reasoning", "log_reasoning_count"),
)
SUBGROUP_MULTIPLIERS = (0.25, 0.5, 2.0, 3.0)
HEAVY_COPIES = (0, 2, 3)
HEAVY_FRACTIONS = (0.005, 0.01, 0.02)


def _subgroup_mask(dense: np.ndarray, feature: str) -> np.ndarray:
    column = dense[:, _FEATURE_INDEX[feature]]
    threshold = float(np.quantile(column, 0.75))
    if threshold <= float(column.min()):
        threshold = float(column.mean())
    return column > threshold


def subgroup_scenarios(dense: np.ndarray) -> List[Tuple[str, np.ndarray]]:
    rows = dense.shape[0]
    base = np.arange(rows)
    scenarios: List[Tuple[str, np.ndarray]] = []
    for name, feature in SUBGROUP_FEATURES:
        mask = _subgroup_mask(dense, feature)
        inside = base[mask]
        outside = base[~mask]
        if inside.size == 0 or outside.size == 0:
            continue
        for multiplier in SUBGROUP_MULTIPLIERS:
            if multiplier >= 1.0:
                repeats = int(multiplier)
                indices = np.concatenate([outside] + [inside] * repeats)
            else:
                keep = max(1, int(inside.size * multiplier))
                indices = np.concatenate([outside, inside[:keep]])
            scenarios.append((f"subgroup:{name}x{multiplier}", np.sort(indices)))
    return scenarios


def heavy_scenarios(
    costs: np.ndarray,
) -> List[Tuple[str, np.ndarray]]:
    rows = costs.shape[0]
    order = np.argsort(-costs[:, 0])
    scenarios: List[Tuple[str, np.ndarray]] = []
    for fraction in HEAVY_FRACTIONS:
        count = max(1, int(rows * fraction))
        heavy = order[:count]
        rest = np.setdiff1d(np.arange(rows), heavy)
        for copies in HEAVY_COPIES:
            indices = np.concatenate([rest] + [heavy] * copies)
            scenarios.append(
                (f"heavy:top{fraction}x{copies}", np.sort(indices))
            )
    return scenarios


def bootstrap_scenarios(
    rows: int, count: int, seed: int
) -> List[Tuple[str, np.ndarray]]:
    generator = np.random.default_rng(seed)
    return [
        (
            f"bootstrap:{index}",
            np.sort(generator.integers(0, rows, size=rows)),
        )
        for index in range(count)
    ]


def build_scenarios(
    payload: Mapping[str, Any],
    *,
    bootstrap: int = 24,
    seed: int = 20260827,
) -> List[Tuple[str, np.ndarray]]:
    dense = payload["dense"]
    costs = payload["costs"]
    scenarios: List[Tuple[str, np.ndarray]] = [
        ("nominal", np.arange(dense.shape[0]))
    ]
    scenarios.extend(heavy_scenarios(costs))
    scenarios.extend(subgroup_scenarios(dense))
    scenarios.extend(bootstrap_scenarios(dense.shape[0], bootstrap, seed))
    return scenarios


def search_subset(
    scenarios: Sequence[Tuple[str, np.ndarray]], limit: int
) -> List[Tuple[str, np.ndarray]]:
    """A smaller, tail-weighted subset used inside the calibration search.

    The full suite is reserved for verifying the chosen configuration; running
    all of it inside the search would be the same evidence at several times the
    cost, because the heavy family is what binds.
    """

    heavy = [item for item in scenarios if item[0].startswith("heavy:")]
    other = [item for item in scenarios if not item[0].startswith("heavy:")]
    subset = heavy + other[: max(0, limit - len(heavy))]
    return subset[:limit] if limit < len(subset) else subset


def describe(scenarios: Sequence[Tuple[str, np.ndarray]]) -> Dict[str, int]:
    families: Dict[str, int] = {}
    for name, _indices in scenarios:
        family = name.split(":", 1)[0]
        families[family] = families.get(family, 0) + 1
    return families
