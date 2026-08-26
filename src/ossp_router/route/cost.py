# SPDX-FileCopyrightText: Copyright 2026 ossp-2026-llm-router-challenge contributors
# SPDX-License-Identifier: Apache-2.0

"""Turn head outputs into the relative-cost quantities the allocator uses.

The budget constraint is handled in **relative** form.  With

    r_{i,m} = c_{i,m} / c_{i,light}      and      w_i = c_{i,light} / sum_j c_{j,light}

the tier constraint ``sum_i c_{i,m_i} <= mult * sum_i c_{i,light}`` becomes

    sum_i w_i * r_{i,m_i} <= mult

which has two properties that matter here.  A multiplicative bias in the light
cost predictor cancels, because the same prediction appears in the denominator
of ``r`` and in the numerator of ``w``.  And the constraint no longer depends on
the absolute token scale or the episode count of the evaluation split, which is
not published for the scored set.

What does *not* cancel is the error in ``r`` itself, and the light-cost weights
are heavily concentrated: on the public Dev split the three heaviest episodes
carry 12.7% of the whole baseline budget.  Two mitigations follow from that and
both live here: an upper-quantile ``r`` for the heavy tail (see
:func:`RatioTable.ratio`) and the per-episode leverage cap enforced in
``allocate.py``.
"""

from __future__ import annotations

import math
from typing import List, Mapping, Sequence, Tuple

from ..protocol import MODEL_IDS, RoutingPolicy
from .predict import HEAD_INDEX


# Guard rails for the exponentials.  The observed public range of
# r_{axk1-think} reaches four digits, so the ceiling is deliberately generous;
# the floor keeps a pathological prediction from turning into free budget.
MIN_LOG_RATIO = -3.0
MAX_LOG_RATIO = 9.0
MIN_LOG_TOKENS = 0.0
MAX_LOG_TOKENS = 13.0
MIN_SIGMA = 0.05
MAX_SIGMA = 3.0


class RatioTable:
    """Per-episode relative costs, weights and predicted scores for a batch."""

    __slots__ = ("scores", "mean", "upper", "weights", "runaway", "tail_mask")

    def __init__(
        self,
        scores: Sequence[Tuple[float, float, float]],
        mean: Sequence[Tuple[float, float, float]],
        upper: Sequence[Tuple[float, float, float]],
        weights: Sequence[float],
        runaway: Sequence[float],
        tail_mask: Sequence[bool],
    ) -> None:
        self.scores = scores
        self.mean = mean
        self.upper = upper
        self.weights = weights
        self.runaway = runaway
        self.tail_mask = tail_mask

    def __len__(self) -> int:
        return len(self.weights)

    def ratio(self, index: int, model: int) -> float:
        """Return the ``r`` used for budget accounting for one episode.

        Heavy episodes are accounted with the upper-quantile prediction and the
        rest with the mean.  Summing an upper quantile over *every* episode
        would be both more conservative in aggregate and less protective where
        it matters, because the quantile of a sum is not the sum of quantiles
        and the variance of the total is dominated by the few heavy terms.
        """

        if self.tail_mask[index]:
            return self.upper[index][model]
        return self.mean[index][model]

    def total_ratio(self, selection: Sequence[int]) -> float:
        """Return ``sum_i w_i * r_i`` with an order-independent summation."""

        return math.fsum(
            self.weights[index] * self.ratio(index, model)
            for index, model in enumerate(selection)
        )


def _clip(value: float, low: float, high: float) -> float:
    if value < low:
        return low
    if value > high:
        return high
    return value


def build_ratio_table(
    head_values: Sequence[Sequence[float]],
    *,
    policy: RoutingPolicy,
    tail_z: Mapping[str, float],
    tail_weight_threshold: float,
) -> RatioTable:
    """Assemble the batch view from raw head outputs."""

    light_rates = policy.models[MODEL_IDS[0]]
    input_rate = float(light_rates.input_token_rate)
    output_rate = float(light_rates.output_token_rate)

    score_light_index = HEAD_INDEX["score_light"]
    gain_ax31_index = HEAD_INDEX["gain_ax31"]
    gain_k1_index = HEAD_INDEX["gain_k1"]
    log_input_index = HEAD_INDEX["log_input_tokens"]
    log_output_index = HEAD_INDEX["log_output_tokens_light"]
    mu_ax31_index = HEAD_INDEX["log_ratio_ax31_mu"]
    sigma_ax31_index = HEAD_INDEX["log_ratio_ax31_sigma"]
    mu_k1_index = HEAD_INDEX["log_ratio_k1_mu"]
    sigma_k1_index = HEAD_INDEX["log_ratio_k1_sigma"]
    runaway_index = HEAD_INDEX["runaway_light"]

    z_ax31 = tail_z[MODEL_IDS[1]]
    z_k1 = tail_z[MODEL_IDS[2]]

    scores: List[Tuple[float, float, float]] = []
    mean: List[Tuple[float, float, float]] = []
    upper: List[Tuple[float, float, float]] = []
    light_costs: List[float] = []
    runaway: List[float] = []

    for values in head_values:
        score_light = _clip(values[score_light_index], 0.0, 1.0)
        score_ax31 = _clip(score_light + values[gain_ax31_index], 0.0, 1.0)
        score_k1 = _clip(score_ax31 + values[gain_k1_index], 0.0, 1.0)
        scores.append((score_light, score_ax31, score_k1))

        input_tokens = math.exp(
            _clip(values[log_input_index], MIN_LOG_TOKENS, MAX_LOG_TOKENS)
        )
        output_tokens = math.exp(
            _clip(values[log_output_index], MIN_LOG_TOKENS, MAX_LOG_TOKENS)
        )
        light_costs.append(
            input_tokens * input_rate + output_tokens * output_rate
        )

        mu_ax31 = _clip(values[mu_ax31_index], MIN_LOG_RATIO, MAX_LOG_RATIO)
        mu_k1 = _clip(values[mu_k1_index], MIN_LOG_RATIO, MAX_LOG_RATIO)
        sigma_ax31 = _clip(
            abs(values[sigma_ax31_index]), MIN_SIGMA, MAX_SIGMA
        )
        sigma_k1 = _clip(abs(values[sigma_k1_index]), MIN_SIGMA, MAX_SIGMA)
        mean.append((1.0, math.exp(mu_ax31), math.exp(mu_k1)))
        upper.append(
            (
                1.0,
                math.exp(
                    _clip(
                        mu_ax31 + z_ax31 * sigma_ax31,
                        MIN_LOG_RATIO,
                        MAX_LOG_RATIO,
                    )
                ),
                math.exp(
                    _clip(
                        mu_k1 + z_k1 * sigma_k1, MIN_LOG_RATIO, MAX_LOG_RATIO
                    )
                ),
            )
        )
        runaway.append(_clip(values[runaway_index], 0.0, 1.0))

    total_light = math.fsum(light_costs)
    if total_light <= 0.0:
        weights = [1.0 / max(1, len(light_costs))] * len(light_costs)
    else:
        weights = [cost / total_light for cost in light_costs]

    # An episode enters the conservative accounting either because it already
    # carries a large share of the baseline budget, or because the light model
    # is predicted to run away on it — in that second case the weight itself is
    # the quantity most likely to be underestimated, so the weight test alone
    # would miss it.
    tail_mask = [
        weight >= tail_weight_threshold or runaway_probability >= 0.5
        for weight, runaway_probability in zip(weights, runaway)
    ]

    return RatioTable(scores, mean, upper, weights, runaway, tail_mask)
