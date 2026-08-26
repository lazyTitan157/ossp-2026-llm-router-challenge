# SPDX-FileCopyrightText: Copyright 2026 ossp-2026-llm-router-challenge contributors
# SPDX-License-Identifier: Apache-2.0

"""``router-run`` entry point: one tier, one batch, one submission file.

The tier time limit is 90 seconds including container start-up, and an
overrun is scored as a failed run for that tier no matter what the container
managed to write — the operator kills it, so a ``SIGTERM`` handler cannot
rescue the result.  The only real defence is the internal deadline enforced
here: feature extraction checks the remaining time periodically, extrapolates
from the observed rate, and finishes the remaining episodes as ``ax31-light``
if the projection does not fit.

Every failure path after the input parses lands on the all-light submission,
whose cost ratio is exactly 1.0 and therefore inside every tier budget.  A
crash would cost the whole tier after three retries; a light submission still
scores the baseline.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from ..protocol import (
    MODEL_IDS,
    TIERS,
    Decision,
    InputBatch,
    ProtocolError,
    RoutingPolicy,
    Submission,
    dumps_json,
    load_bundled_policy,
    load_input,
    load_policy,
    parse_submission,
    submission_to_dict,
)
from .allocate import allocate
from .cost import build_ratio_table
from .features import (
    dense_features,
    hashed_bins,
    normalize_episode,
    stable_hash,
)
from .predict import Artifact, evaluate_heads, load_artifact, load_bundled_artifact


# 90 s tier limit, minus container start-up and the final write.  Measured
# container start for this base image is ~0.2 s and the whole public
# Train+Dev workload (2,640 episodes) runs in a small fraction of the budget,
# so this is a wide margin rather than a tight one.
DEADLINE_SECONDS = 70.0
DEADLINE_CHECK_INTERVAL = 64
# Keep a little room so a projection that only just fits still leaves time for
# allocation and serialisation.
PROJECTION_SAFETY = 1.25


def _remaining(deadline: float) -> float:
    return deadline - time.monotonic()


def extract_batch(
    inputs: InputBatch, artifact: Artifact, deadline: float
) -> Tuple[List[List[float]], List[int], int]:
    """Return per-episode head values, content keys and the count processed.

    Episodes beyond ``processed`` did not fit in the time budget and are routed
    to the light model by the caller.
    """

    head_values: List[List[float]] = []
    content_keys: List[int] = []
    episodes = inputs.episodes
    total = len(episodes)
    started = time.monotonic()
    hash_bins = artifact.hash_bins

    for position, episode in enumerate(episodes):
        if position == 0:
            # Nothing has been measured yet, so the only question that can be
            # answered here is whether the budget is already gone.
            if _remaining(deadline) <= 0.0:
                return head_values, content_keys, 0
        elif position % DEADLINE_CHECK_INTERVAL == 0 and total > position:
            elapsed = time.monotonic() - started
            projected = elapsed / position * (total - position)
            if projected * PROJECTION_SAFETY > _remaining(deadline):
                return head_values, content_keys, position
        text, role_chars, message_count = normalize_episode(episode)
        head_values.append(
            evaluate_heads(
                artifact,
                dense_features(text, role_chars, message_count),
                hashed_bins(text, hash_bins),
            )
        )
        content_keys.append(stable_hash(text))
    return head_values, content_keys, total


def route(
    inputs: InputBatch,
    policy: RoutingPolicy,
    artifact: Artifact,
    tier: str,
    *,
    deadline: Optional[float] = None,
) -> List[str]:
    """Return one ``model_id`` per episode, in input order."""

    if tier not in TIERS:
        raise ProtocolError(f"알 수 없는 tier: {tier}")
    if deadline is None:
        deadline = time.monotonic() + DEADLINE_SECONDS

    total = len(inputs.episodes)
    head_values, content_keys, processed = extract_batch(
        inputs, artifact, deadline
    )
    if processed == 0:
        return [MODEL_IDS[0]] * total

    parameters = artifact.tier_policy[tier]
    table = build_ratio_table(
        head_values,
        policy=policy,
        tail_z=artifact.tail_z,
        tail_weight_threshold=artifact.tail_weight_threshold,
    )
    selection = allocate(
        table,
        content_keys,
        budget_multiplier=float(policy.tiers[tier].budget_multiplier),
        utilization=parameters["utilization"],
        hard_margin=parameters["hard_margin"],
        leverage_cap_fraction=parameters["leverage_cap_fraction"],
    )
    chosen = [MODEL_IDS[model] for model in selection]
    if processed < total:
        chosen.extend([MODEL_IDS[0]] * (total - processed))
    return chosen


def build_submission(
    inputs: InputBatch,
    policy: RoutingPolicy,
    artifact: Optional[Artifact],
    tier: str,
    *,
    deadline: Optional[float] = None,
) -> Submission:
    """Build the tier submission, degrading to all-light on any internal error."""

    if inputs.schema_version != policy.schema_version:
        raise ProtocolError("입력과 정책의 schema_version이 일치하지 않습니다.")
    if tier not in TIERS:
        raise ProtocolError(f"알 수 없는 tier: {tier}")

    model_ids: List[str]
    if artifact is None:
        model_ids = [MODEL_IDS[0]] * len(inputs.episodes)
    else:
        try:
            model_ids = route(inputs, policy, artifact, tier, deadline=deadline)
        except Exception as exc:  # noqa: BLE001 - a crash costs the whole tier.
            print(f"경고: 라우팅 실패, 전량 light로 대체합니다: {exc}", file=sys.stderr)
            model_ids = [MODEL_IDS[0]] * len(inputs.episodes)

    decisions = tuple(
        Decision(episode.episode_id, model_id)
        for episode, model_id in zip(inputs.episodes, model_ids)
    )
    submission = Submission(
        schema_version=inputs.schema_version,
        challenge_id=inputs.challenge_id,
        policy_id=policy.policy_id,
        split=inputs.split,
        tier=tier,
        decisions=decisions,
    )
    # Round-trip through the strict public parser so a malformed submission
    # fails here rather than in the operator's validation step.
    return parse_submission(submission_to_dict(submission))


def write_submission_atomic(path: Path, submission: Submission) -> None:
    """Serialise first, then expose the temporary file for as short as possible.

    The output volume allows exactly one file, so the window in which a
    ``.tmp`` sibling exists must be minimal and must be cleaned up on every
    exit path.
    """

    payload = dumps_json(submission_to_dict(submission))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        temporary.write_text(payload, encoding="utf-8")
        temporary.chmod(0o644)
        os.replace(str(temporary), str(path))
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="router-run",
        description="예산 제약 하에서 프롬프트만 보고 모델을 배분합니다.",
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--tier", choices=TIERS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--artifact", type=Path)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    started = time.monotonic()
    args = _parser().parse_args(argv)
    try:
        inputs = load_input(args.input)
        policy = (
            load_policy(args.policy)
            if args.policy is not None
            else load_bundled_policy()
        )
    except (OSError, ProtocolError, ValueError) as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 2

    artifact: Optional[Artifact]
    try:
        artifact = (
            load_artifact(args.artifact)
            if args.artifact is not None
            else load_bundled_artifact()
        )
    except (OSError, ProtocolError, ValueError) as exc:
        # A missing or unreadable artifact is recoverable: the light baseline
        # is always inside budget, so it beats failing the tier outright.
        print(f"경고: artifact 로드 실패, 전량 light로 대체합니다: {exc}", file=sys.stderr)
        artifact = None

    try:
        submission = build_submission(
            inputs,
            policy,
            artifact,
            args.tier,
            deadline=started + DEADLINE_SECONDS,
        )
        write_submission_atomic(args.output, submission)
    except (OSError, ProtocolError, ValueError) as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 2
    print(f"OK: {args.tier} 제출 파일을 생성했습니다.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
