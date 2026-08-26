#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 ossp-2026-llm-router-challenge contributors
# SPDX-License-Identifier: Apache-2.0

"""Join public prompts with public outcomes into a training matrix.

Run this before ``train.py``.  Nothing produced here ships inside the
submission image; the image only receives the fitted coefficient artifact.

Input resolution order per split:

1. ``data/materialized/<split>/inputs.json`` — the complete public split,
   produced by ``tools/materialize_public_data.py``.
2. ``data/<split>/inputs-base.json`` — the redistributable subset that is
   committed to the repository, used only when materialization has not been
   run.  This drops the 24 Train / 12 Dev AIME episodes that must be fetched
   from a pinned external source, so the fallback is reported loudly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ossp_router.protocol import (  # noqa: E402
    MODEL_IDS,
    Episode,
    RoutingPolicy,
    load_bundled_policy,
    load_input,
    load_outcomes,
)
from ossp_router.route.features import (  # noqa: E402
    DEFAULT_HASH_BINS,
    DENSE_FEATURE_NAMES,
    dense_features,
    hashed_bins,
    normalize_episode,
    stable_hash,
    validate_hash_bins,
)

SPLITS = ("train", "dev")
DEFAULT_OUTPUT = ROOT / "build" / "dataset"


def resolve_input_path(split: str) -> Tuple[Path, bool]:
    """Return the prompt file to use and whether it is the complete split."""

    materialized = ROOT / "data" / "materialized" / split / "inputs.json"
    if materialized.is_file():
        return materialized, True
    return ROOT / "data" / split / "inputs-base.json", False


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def episode_cost(record: Mapping[str, Any], policy: RoutingPolicy, model_id: str) -> float:
    rates = policy.models[model_id]
    return float(
        (
            Decimal(record["input_tokens"]) * rates.input_token_rate
            + Decimal(record["output_tokens"]) * rates.output_token_rate
        )
        / Decimal(policy.token_unit)
    )


def load_outcome_rows(split: str) -> Dict[str, Mapping[str, Any]]:
    path = ROOT / "data" / split / "outcomes.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    rows: Dict[str, Mapping[str, Any]] = {}
    for episode in document["episodes"]:
        rows[episode["episode_id"]] = episode["models"]
    # Parse once with the strict loader as well so a malformed public file is
    # caught here rather than silently mis-trained on.
    load_outcomes(path)
    return rows


def build_split(
    split: str, hash_bins: int, policy: RoutingPolicy
) -> Dict[str, Any]:
    input_path, complete = resolve_input_path(split)
    if not complete:
        print(
            f"경고: {split} materialized 입력이 없어 {input_path.name}으로 대체합니다. "
            "AIME 문항이 빠진 부분집합입니다.",
            file=sys.stderr,
        )
    inputs = load_input(input_path)
    outcomes = load_outcome_rows(split)

    episodes: List[Episode] = [
        episode
        for episode in inputs.episodes
        if episode.episode_id in outcomes
    ]
    missing = len(inputs.episodes) - len(episodes)
    if missing:
        print(f"경고: outcome이 없는 {split} 문항 {missing}개를 제외했습니다.", file=sys.stderr)

    rows = len(episodes)
    dense = np.zeros((rows, len(DENSE_FEATURE_NAMES)), dtype=np.float64)
    indptr = [0]
    indices: List[int] = []
    values: List[float] = []
    scores = np.zeros((rows, 3), dtype=np.float64)
    costs = np.zeros((rows, 3), dtype=np.float64)
    tokens = np.zeros((rows, 2), dtype=np.float64)
    content_keys = np.zeros(rows, dtype=np.uint64)

    for row, episode in enumerate(episodes):
        text, role_chars, message_count = normalize_episode(episode)
        dense[row] = dense_features(text, role_chars, message_count)
        content_keys[row] = stable_hash(text)
        sparse = hashed_bins(text, hash_bins)
        for index in sorted(sparse):
            indices.append(index)
            values.append(sparse[index])
        indptr.append(len(indices))
        record = outcomes[episode.episode_id]
        for column, model_id in enumerate(MODEL_IDS):
            scores[row, column] = float(Decimal(record[model_id]["score"]))
            costs[row, column] = episode_cost(record[model_id], policy, model_id)
        tokens[row, 0] = float(record[MODEL_IDS[0]]["input_tokens"])
        tokens[row, 1] = float(record[MODEL_IDS[0]]["output_tokens"])

    return {
        "episode_ids": np.array(
            [episode.episode_id for episode in episodes], dtype=object
        ),
        "dense": dense,
        "indptr": np.array(indptr, dtype=np.int64),
        "indices": np.array(indices, dtype=np.int64),
        "values": np.array(values, dtype=np.float64),
        "scores": scores,
        "costs": costs,
        "tokens": tokens,
        "content_keys": content_keys,
        "meta": {
            "split": split,
            "input_path": str(input_path.relative_to(ROOT)),
            "input_sha256": _sha256(input_path),
            "outcomes_sha256": _sha256(ROOT / "data" / split / "outcomes.json"),
            "complete_public_split": complete,
            "episodes": rows,
            "hash_bins": hash_bins,
        },
    }


def save_split(payload: Mapping[str, Any], directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    split = payload["meta"]["split"]
    np.savez_compressed(
        directory / f"{split}.npz",
        dense=payload["dense"],
        indptr=payload["indptr"],
        indices=payload["indices"],
        values=payload["values"],
        scores=payload["scores"],
        costs=payload["costs"],
        tokens=payload["tokens"],
        content_keys=payload["content_keys"],
        episode_ids=payload["episode_ids"].astype("U"),
    )
    (directory / f"{split}.meta.json").write_text(
        json.dumps(payload["meta"], ensure_ascii=False, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )


def load_split(split: str, directory: Path) -> Dict[str, Any]:
    archive = np.load(directory / f"{split}.npz", allow_pickle=False)
    meta = json.loads((directory / f"{split}.meta.json").read_text(encoding="utf-8"))
    return {
        "dense": archive["dense"],
        "indptr": archive["indptr"],
        "indices": archive["indices"],
        "values": archive["values"],
        "scores": archive["scores"],
        "costs": archive["costs"],
        "tokens": archive["tokens"],
        "content_keys": archive["content_keys"],
        "episode_ids": archive["episode_ids"],
        "meta": meta,
    }


def design_matrix(payload: Mapping[str, Any], hash_bins: int) -> np.ndarray:
    """Materialise ``[dense | hashed bins]`` for one split."""

    dense = payload["dense"]
    rows = dense.shape[0]
    matrix = np.zeros((rows, dense.shape[1] + hash_bins), dtype=np.float64)
    matrix[:, : dense.shape[1]] = dense
    indptr = payload["indptr"]
    indices = payload["indices"]
    values = payload["values"]
    offset = dense.shape[1]
    for row in range(rows):
        start, stop = indptr[row], indptr[row + 1]
        matrix[row, offset + indices[start:stop]] = values[start:stop]
    return matrix


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hash-bins", type=int, default=DEFAULT_HASH_BINS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    validate_hash_bins(args.hash_bins)

    policy = load_bundled_policy()
    for split in SPLITS:
        payload = build_split(split, args.hash_bins, policy)
        save_split(payload, args.output)
        meta = payload["meta"]
        print(
            f"{split}: {meta['episodes']}문항, "
            f"complete={meta['complete_public_split']}, "
            f"→ {args.output / (split + '.npz')}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
