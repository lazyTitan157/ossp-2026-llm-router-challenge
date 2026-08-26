# SPDX-FileCopyrightText: Copyright 2026 ossp-2026-llm-router-challenge contributors
# SPDX-License-Identifier: Apache-2.0

"""Batch-global budget allocation.

The router receives the whole tier input at once, so the choice is a
multiple-choice knapsack rather than a per-episode threshold:

    maximise  sum_i s_{i,m_i}   subject to   sum_i w_i * r_{i,m_i} <= mult

solved by Lagrangian relaxation with a bisection on the multiplier.  Two
guards sit on top of the relaxation:

* a **per-episode leverage cap** that refuses any upgrade whose own
  upper-quantile marginal cost exceeds a fraction of the tier's headroom, and
* a **recovery pass** that demotes the worst gain-per-cost upgrades if the
  tail-aware accounting still lands above the hard margin.

Order independence is a rule requirement: the operator may re-run the router
on the same episodes with shuffled identifiers and positions, and every
decision must be unchanged.  Three things keep that true here.  Batch sums use
:func:`math.fsum`, which is exactly rounded and therefore independent of
summation order.  Ties inside one episode are broken by model index.  Ties
*between* episodes are broken by a hash of the prompt text, and exact ties are
demoted as a whole group, so no comparison ever falls through to the list
position.
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

from .cost import RatioTable


LAMBDA_LIMIT = 2.0 ** 48
BISECTION_STEPS = 64
MODEL_COUNT = 3


def _solve(
    table: RatioTable,
    allowed: Sequence[Tuple[bool, bool, bool]],
    penalty: float,
) -> List[int]:
    """Pick the model maximising ``score - penalty * w_i * r_i`` per episode."""

    selection: List[int] = []
    scores = table.scores
    mean = table.mean
    weights = table.weights
    for index in range(len(weights)):
        row_scores = scores[index]
        row_ratio = mean[index]
        weight = weights[index]
        best_model = 0
        best_value = row_scores[0] - penalty * weight * row_ratio[0]
        row_allowed = allowed[index]
        for model in (1, 2):
            if not row_allowed[model]:
                continue
            value = row_scores[model] - penalty * weight * row_ratio[model]
            # Strict ``>`` keeps the cheaper model on a tie: the model index is
            # an intrinsic ordering, not an input-order artefact.
            if value > best_value:
                best_value = value
                best_model = model
        selection.append(best_model)
    return selection


def _leverage_allowance(
    table: RatioTable, cap: float
) -> List[Tuple[bool, bool, bool]]:
    """Return, per episode, which models survive the single-episode cap.

    The cap is evaluated with the **upper-quantile** ratio.  Screening with the
    mean would let exactly the high-variance upgrades through, which is the
    failure this guard exists to prevent.
    """

    allowance: List[Tuple[bool, bool, bool]] = []
    for index, weight in enumerate(table.weights):
        upper = table.upper[index]
        allowance.append(
            (
                True,
                weight * (upper[1] - 1.0) <= cap,
                weight * (upper[2] - 1.0) <= cap,
            )
        )
    return allowance


def _recovery_pass(
    table: RatioTable,
    selection: List[int],
    content_keys: Sequence[int],
    limit: float,
) -> List[int]:
    """Demote the worst gain-per-cost upgrades until the ratio fits ``limit``."""

    total = table.total_ratio(selection)
    if total <= limit:
        return selection

    for _round in range(MODEL_COUNT):
        groups: Dict[Tuple[float, int, int], List[int]] = {}
        for index, model in enumerate(selection):
            if model == 0:
                continue
            weight = table.weights[index]
            saving = weight * (
                table.ratio(index, model) - table.ratio(index, model - 1)
            )
            if saving <= 0.0:
                # Demoting would cost budget rather than release it.
                continue
            gain = table.scores[index][model] - table.scores[index][model - 1]
            key = (gain / saving, content_keys[index], model)
            groups.setdefault(key, []).append(index)

        if not groups:
            break
        for key in sorted(groups):
            if total <= limit:
                break
            for index in groups[key]:
                model = selection[index]
                total -= table.weights[index] * (
                    table.ratio(index, model) - table.ratio(index, model - 1)
                )
                selection[index] = model - 1
        total = table.total_ratio(selection)
        if total <= limit:
            break

    return selection


def allocate(
    table: RatioTable,
    content_keys: Sequence[int],
    *,
    budget_multiplier: float,
    utilization: float,
    hard_margin: float,
    leverage_cap_fraction: float,
) -> List[int]:
    """Return one model index per episode, guaranteed inside the hard margin."""

    episodes = len(table)
    if episodes == 0:
        return []

    headroom = max(0.0, budget_multiplier - 1.0)
    cap = leverage_cap_fraction * headroom
    allowed = _leverage_allowance(table, cap)

    target = budget_multiplier * utilization
    hard_limit = budget_multiplier * hard_margin

    all_light = [0] * episodes
    selection = _solve(table, allowed, 0.0)
    if table.total_ratio(selection) > target:
        low = 0.0
        high = 1.0
        feasible = all_light
        while high < LAMBDA_LIMIT:
            candidate = _solve(table, allowed, high)
            if table.total_ratio(candidate) <= target:
                feasible = candidate
                break
            low = high
            high *= 2.0
        selection = feasible
        for _step in range(BISECTION_STEPS):
            middle = (low + high) / 2.0
            candidate = _solve(table, allowed, middle)
            if table.total_ratio(candidate) <= target:
                high = middle
                selection = candidate
            else:
                low = middle

    selection = _recovery_pass(table, list(selection), content_keys, hard_limit)
    if table.total_ratio(selection) > hard_limit:
        # Unreachable with a well-formed artifact; the all-light ratio is
        # exactly 1.0 and every tier multiplier is at least 1.25.
        return all_light
    return selection


def selection_ratio(table: RatioTable, selection: Sequence[int]) -> float:
    return table.total_ratio(selection)


def selection_score(table: RatioTable, selection: Sequence[int]) -> float:
    if not selection:
        return 0.0
    return math.fsum(
        table.scores[index][model] for index, model in enumerate(selection)
    ) / len(selection)
