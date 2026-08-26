# SPDX-FileCopyrightText: Copyright 2026 ossp-2026-llm-router-challenge contributors
# SPDX-License-Identifier: Apache-2.0

"""Load the trained artifact and evaluate every head in one sparse pass.

The artifact stores linear heads whose dense coefficients already absorb the
training-time standardisation, so inference performs no mean subtraction and no
division:

    y = (b - sum_d beta_d * mu_d / sigma_d) + sum_d (beta_d / sigma_d) * x_d
        + sum_{j in nonzero bins} gamma_j * x_j

The folded intercept and the scaled dense coefficients are what
``training/train.py`` writes out.  Hashed bins are L2-normalised at extraction
time and are therefore used raw, which is what keeps the hashed part sparse.

All heads share the same feature vector, so the coefficient tables are stored
**bin-major** (one row of per-head coefficients per bin).  That lets the whole
head bank be evaluated with a single walk over the non-zero bins instead of one
walk per head.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from ..protocol import MODEL_IDS, TIERS, ProtocolError
from . import ARTIFACT_SCHEMA_VERSION, ARTIFACT_TYPE
from .features import (
    DENSE_FEATURE_NAMES,
    FEATURE_VERSION,
    HASH_ALGORITHM,
    validate_hash_bins,
)


HEAD_NAMES: Tuple[str, ...] = (
    "score_light",
    "gain_ax31",
    "gain_k1",
    "log_input_tokens",
    "log_output_tokens_light",
    "log_ratio_ax31_mu",
    "log_ratio_ax31_sigma",
    "log_ratio_k1_mu",
    "log_ratio_k1_sigma",
    "runaway_light",
)
HEAD_INDEX: Mapping[str, int] = {
    name: index for index, name in enumerate(HEAD_NAMES)
}
TIER_PARAMETER_NAMES: Tuple[str, ...] = (
    "utilization",
    "hard_margin",
    "leverage_cap_fraction",
)


class Artifact:
    """Parsed, immutable view of ``router-artifact.v1.json``."""

    __slots__ = (
        "hash_bins",
        "intercepts",
        "dense_coefficients",
        "bin_coefficients",
        "tail_z",
        "tail_weight_threshold",
        "runaway_threshold",
        "tier_policy",
        "policy_id",
        "policy_sha256",
        "training_summary",
    )

    def __init__(
        self,
        *,
        hash_bins: int,
        intercepts: Sequence[float],
        dense_coefficients: Sequence[Sequence[float]],
        bin_coefficients: Sequence[Sequence[float]],
        tail_z: Mapping[str, float],
        tail_weight_threshold: float,
        runaway_threshold: float,
        tier_policy: Mapping[str, Mapping[str, float]],
        policy_id: str,
        policy_sha256: str,
        training_summary: Mapping[str, Any],
    ) -> None:
        self.hash_bins = hash_bins
        self.intercepts = tuple(intercepts)
        self.dense_coefficients = tuple(tuple(row) for row in dense_coefficients)
        self.bin_coefficients = tuple(tuple(row) for row in bin_coefficients)
        self.tail_z = dict(tail_z)
        self.tail_weight_threshold = tail_weight_threshold
        self.runaway_threshold = runaway_threshold
        self.tier_policy = {
            tier: dict(values) for tier, values in tier_policy.items()
        }
        self.policy_id = policy_id
        self.policy_sha256 = policy_sha256
        self.training_summary = dict(training_summary)


def _object(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise ProtocolError(f"{label}은(는) JSON 객체여야 합니다.")
    return value


def _exact_keys(
    value: Mapping[str, Any], expected: Sequence[str], label: str
) -> None:
    missing = sorted(set(expected) - set(value))
    extra = sorted(set(value) - set(expected))
    if missing or extra:
        raise ProtocolError(f"{label} 필드 오류: 누락={missing}, 초과={extra}")


def _number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProtocolError(f"{label}은(는) 유한한 숫자여야 합니다.")
    result = float(value)
    if result != result or result in (float("inf"), float("-inf")):
        raise ProtocolError(f"{label}은(는) 유한한 숫자여야 합니다.")
    return result


def _vector(value: Any, length: int, label: str) -> Tuple[float, ...]:
    if not isinstance(value, list) or len(value) != length:
        raise ProtocolError(f"{label}은(는) 길이 {length}의 배열이어야 합니다.")
    return tuple(
        _number(item, f"{label}[{index}]") for index, item in enumerate(value)
    )


def _matrix(
    value: Any, rows: int, columns: int, label: str
) -> Tuple[Tuple[float, ...], ...]:
    if not isinstance(value, list) or len(value) != rows:
        raise ProtocolError(f"{label}은(는) {rows}개의 행이어야 합니다.")
    return tuple(
        _vector(row, columns, f"{label}[{index}]")
        for index, row in enumerate(value)
    )


def parse_artifact(value: Any) -> Artifact:
    """Validate the artifact document and return the runtime view."""

    root = _object(value, "artifact")
    expected = (
        "artifact_type",
        "schema_version",
        "feature_version",
        "hash_algorithm",
        "hash_bins",
        "dense_feature_names",
        "head_names",
        "model_ids",
        "policy_id",
        "policy_sha256",
        "intercepts",
        "dense_coefficients",
        "bin_coefficients",
        "tail_z",
        "tail_weight_threshold",
        "runaway_threshold_tokens",
        "tier_policy",
        "training_summary",
    )
    _exact_keys(root, expected, "artifact")
    if root["artifact_type"] != ARTIFACT_TYPE:
        raise ProtocolError("지원하지 않는 artifact_type입니다.")
    if root["schema_version"] != ARTIFACT_SCHEMA_VERSION:
        raise ProtocolError("지원하지 않는 artifact schema_version입니다.")
    if root["feature_version"] != FEATURE_VERSION:
        raise ProtocolError("artifact의 feature_version이 런타임과 다릅니다.")
    if root["hash_algorithm"] != HASH_ALGORITHM:
        raise ProtocolError("지원하지 않는 feature hash 방식입니다.")
    if root["dense_feature_names"] != list(DENSE_FEATURE_NAMES):
        raise ProtocolError("dense feature 정의가 현재 런타임과 다릅니다.")
    if root["head_names"] != list(HEAD_NAMES):
        raise ProtocolError("artifact의 head 구성이 현재 런타임과 다릅니다.")
    if root["model_ids"] != list(MODEL_IDS):
        raise ProtocolError("artifact.model_ids가 공개 정책 모델과 다릅니다.")

    hash_bins = root["hash_bins"]
    try:
        validate_hash_bins(hash_bins)
    except ValueError as exc:
        raise ProtocolError(str(exc)) from exc

    heads = len(HEAD_NAMES)
    intercepts = _vector(root["intercepts"], heads, "artifact.intercepts")
    dense_coefficients = _matrix(
        root["dense_coefficients"],
        len(DENSE_FEATURE_NAMES),
        heads,
        "artifact.dense_coefficients",
    )
    bin_coefficients = _matrix(
        root["bin_coefficients"], hash_bins, heads, "artifact.bin_coefficients"
    )

    tail_raw = _object(root["tail_z"], "artifact.tail_z")
    if set(tail_raw) != {MODEL_IDS[1], MODEL_IDS[2]}:
        raise ProtocolError("artifact.tail_z는 승급 모델 두 개를 담아야 합니다.")
    tail_z = {
        model_id: _number(tail_raw[model_id], f"artifact.tail_z.{model_id}")
        for model_id in tail_raw
    }
    if any(value < 0.0 for value in tail_z.values()):
        raise ProtocolError("artifact.tail_z는 0 이상이어야 합니다.")

    tail_weight_threshold = _number(
        root["tail_weight_threshold"], "artifact.tail_weight_threshold"
    )
    if not 0.0 <= tail_weight_threshold <= 1.0:
        raise ProtocolError("artifact.tail_weight_threshold 범위 오류.")

    runaway_threshold = _number(
        root["runaway_threshold_tokens"], "artifact.runaway_threshold_tokens"
    )
    if runaway_threshold <= 0.0:
        raise ProtocolError("artifact.runaway_threshold_tokens 범위 오류.")

    tier_raw = _object(root["tier_policy"], "artifact.tier_policy")
    if set(tier_raw) != set(TIERS):
        raise ProtocolError("artifact.tier_policy가 세 등급을 모두 담아야 합니다.")
    tier_policy: Dict[str, Dict[str, float]] = {}
    for tier in TIERS:
        entry = _object(tier_raw[tier], f"artifact.tier_policy.{tier}")
        _exact_keys(entry, TIER_PARAMETER_NAMES, f"artifact.tier_policy.{tier}")
        values = {
            name: _number(entry[name], f"artifact.tier_policy.{tier}.{name}")
            for name in TIER_PARAMETER_NAMES
        }
        if not 0.0 < values["utilization"] <= 1.0:
            raise ProtocolError(f"{tier} utilization 범위 오류.")
        if not values["utilization"] <= values["hard_margin"] <= 1.0:
            raise ProtocolError(f"{tier} hard_margin 범위 오류.")
        if not 0.0 < values["leverage_cap_fraction"] <= 1.0:
            raise ProtocolError(f"{tier} leverage_cap_fraction 범위 오류.")
        tier_policy[tier] = values

    policy_id = root["policy_id"]
    policy_sha256 = root["policy_sha256"]
    if not isinstance(policy_id, str) or not policy_id:
        raise ProtocolError("artifact.policy_id가 올바르지 않습니다.")
    if (
        not isinstance(policy_sha256, str)
        or re.fullmatch(r"[0-9a-f]{64}", policy_sha256) is None
    ):
        raise ProtocolError("artifact.policy_sha256가 올바르지 않습니다.")

    return Artifact(
        hash_bins=hash_bins,
        intercepts=intercepts,
        dense_coefficients=dense_coefficients,
        bin_coefficients=bin_coefficients,
        tail_z=tail_z,
        tail_weight_threshold=tail_weight_threshold,
        runaway_threshold=runaway_threshold,
        tier_policy=tier_policy,
        policy_id=policy_id,
        policy_sha256=policy_sha256,
        training_summary=_object(
            root["training_summary"], "artifact.training_summary"
        ),
    )


def load_artifact(path: Path) -> Artifact:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ProtocolError(f"artifact를 읽을 수 없습니다: {exc}") from exc
    return parse_artifact(value)


def bundled_artifact_path() -> Path:
    return (
        Path(__file__).resolve().parents[1]
        / "resources"
        / "router-artifact.v1.json"
    )


def load_bundled_artifact() -> Artifact:
    return load_artifact(bundled_artifact_path())


def evaluate_heads(
    artifact: Artifact,
    dense: Sequence[float],
    sparse: Mapping[int, float],
) -> List[float]:
    """Evaluate every head with one dense pass and one sparse pass."""

    accumulator = list(artifact.intercepts)
    dense_coefficients = artifact.dense_coefficients
    for index, value in enumerate(dense):
        if value == 0.0:
            continue
        row = dense_coefficients[index]
        accumulator = [
            total + coefficient * value
            for total, coefficient in zip(accumulator, row)
        ]
    bin_coefficients = artifact.bin_coefficients
    for index, value in sparse.items():
        row = bin_coefficients[index]
        accumulator = [
            total + coefficient * value
            for total, coefficient in zip(accumulator, row)
        ]
    return accumulator
