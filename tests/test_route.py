# SPDX-FileCopyrightText: Copyright 2026 ossp-2026-llm-router-challenge contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ast
import json
import math
import pathlib
import random
import subprocess
import sys
import tempfile
import unittest

from ossp_router.protocol import (
    MODEL_IDS,
    TIERS,
    ProtocolError,
    load_bundled_policy,
    parse_input,
)
from ossp_router.route.allocate import allocate
from ossp_router.route.cost import build_ratio_table
from ossp_router.route.features import (
    DEFAULT_HASH_BINS,
    dense_features,
    episode_features,
    hashed_bins,
    normalize_episode,
    stable_hash,
)
from ossp_router.route.main import build_submission, route, write_submission_atomic
from ossp_router.route.predict import (
    HEAD_NAMES,
    evaluate_heads,
    load_bundled_artifact,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]

_PROMPTS = (
    "두 정수 17과 25의 합을 계산하세요.",
    "Prove that x^2 + 2x + 1 = (x+1)^2 and derive every step carefully.",
    "```python\ndef solve(values):\n    return sorted(values)\n```\n시간 복잡도를 분석하세요.",
    "Summarise the following paragraph in one sentence. " + "lorem ipsum " * 200,
    "Which is larger, 3/7 or 5/11? Answer with (A) or (B).",
    "모든 가능한 조합을 모두 나열하고 각각의 이유를 단계별로 설명하시오. " * 40,
)


def _batch(episode_ids=None, order=None):
    prompts = list(_PROMPTS)
    identifiers = list(episode_ids or [f"ep-{index:03d}" for index in range(len(prompts))])
    episodes = [
        {"episode_id": identifier, "prompt": prompt}
        for identifier, prompt in zip(identifiers, prompts)
    ]
    if order is not None:
        episodes = [episodes[index] for index in order]
    return parse_input(
        {
            "schema_version": 1,
            "challenge_id": "route-test",
            "split": "synthetic",
            "episodes": episodes,
        }
    )


class FeatureTest(unittest.TestCase):
    def test_prompt_and_messages_share_one_path(self) -> None:
        batch = parse_input(
            {
                "schema_version": 1,
                "challenge_id": "route-test",
                "split": "synthetic",
                "episodes": [
                    {
                        "episode_id": "a",
                        "messages": [
                            {"role": "system", "content": "Write valid Python."},
                            {"role": "user", "content": "Sort a list."},
                        ],
                    }
                ],
            }
        )
        text, roles, count = normalize_episode(batch.episodes[0])
        self.assertEqual(2, count)
        self.assertEqual(len("Write valid Python."), roles["system"])
        self.assertIn("Sort a list.", text)
        self.assertEqual(len(dense_features(text, roles, count)), len(
            dense_features("", {"system": 0, "user": 0, "assistant": 0}, 1)
        ))

    def test_hashing_is_stable_across_processes(self) -> None:
        # PYTHONHASHSEED randomises str.__hash__, so the bin assignment must
        # not depend on it.
        script = (
            "import sys; sys.path.insert(0, %r);"
            "from ossp_router.route.features import stable_hash;"
            "print(stable_hash('routing'))" % str(ROOT / "src")
        )
        first = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=True,
            env={"PYTHONHASHSEED": "0", "PATH": "/usr/bin:/bin"},
        ).stdout.strip()
        second = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=True,
            env={"PYTHONHASHSEED": "12345", "PATH": "/usr/bin:/bin"},
        ).stdout.strip()
        self.assertEqual(first, second)
        self.assertEqual(str(stable_hash("routing")), first)

    def test_hashed_bins_are_sparse_and_normalized(self) -> None:
        bins = hashed_bins("alpha beta gamma alpha beta", DEFAULT_HASH_BINS)
        self.assertLess(len(bins), DEFAULT_HASH_BINS)
        norm = math.sqrt(math.fsum(value * value for value in bins.values()))
        self.assertAlmostEqual(1.0, norm, places=12)

    def test_long_prompts_are_windowed(self) -> None:
        short = hashed_bins("word " * 100, DEFAULT_HASH_BINS)
        long_prompt = hashed_bins("word " * 200_000, DEFAULT_HASH_BINS)
        self.assertLessEqual(len(long_prompt), DEFAULT_HASH_BINS)
        self.assertGreater(len(short), 0)


class ArtifactTest(unittest.TestCase):
    def test_bundled_artifact_matches_runtime(self) -> None:
        artifact = load_bundled_artifact()
        self.assertEqual(len(HEAD_NAMES), len(artifact.intercepts))
        self.assertEqual(artifact.hash_bins, len(artifact.bin_coefficients))
        self.assertEqual(set(TIERS), set(artifact.tier_policy))
        policy = load_bundled_policy()
        self.assertEqual(policy.policy_id, artifact.policy_id)

    def test_heads_evaluate_without_numpy(self) -> None:
        artifact = load_bundled_artifact()
        batch = _batch()
        dense, sparse = episode_features(batch.episodes[0], artifact.hash_bins)
        values = evaluate_heads(artifact, dense, sparse)
        self.assertEqual(len(HEAD_NAMES), len(values))
        self.assertTrue(all(math.isfinite(value) for value in values))


class AllocationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = load_bundled_policy()
        self.artifact = load_bundled_artifact()
        self.batch = _batch()
        self.head_values = []
        self.content_keys = []
        for episode in self.batch.episodes:
            text, roles, count = normalize_episode(episode)
            self.head_values.append(
                evaluate_heads(
                    self.artifact,
                    dense_features(text, roles, count),
                    hashed_bins(text, self.artifact.hash_bins),
                )
            )
            self.content_keys.append(stable_hash(text))

    def _table(self):
        return build_ratio_table(
            self.head_values,
            policy=self.policy,
            tail_z=self.artifact.tail_z,
            tail_weight_threshold=self.artifact.tail_weight_threshold,
        )

    def test_predicted_ratio_never_exceeds_the_hard_margin(self) -> None:
        table = self._table()
        for tier in TIERS:
            parameters = self.artifact.tier_policy[tier]
            multiplier = float(self.policy.tiers[tier].budget_multiplier)
            selection = allocate(
                table,
                self.content_keys,
                budget_multiplier=multiplier,
                utilization=parameters["utilization"],
                hard_margin=parameters["hard_margin"],
                leverage_cap_fraction=parameters["leverage_cap_fraction"],
            )
            self.assertLessEqual(
                table.total_ratio(selection),
                multiplier * parameters["hard_margin"] + 1e-12,
                tier,
            )

    def test_leverage_cap_blocks_a_dominating_upgrade(self) -> None:
        table = self._table()
        # Force one episode to be both enormous and enormously expensive to
        # upgrade, then confirm the cap refuses it whatever the predicted gain.
        table.weights[0] = 0.5
        table.upper[0] = (1.0, 40.0, 400.0)
        table.mean[0] = (1.0, 40.0, 400.0)
        table.scores[0] = (0.0, 1.0, 1.0)
        table.tail_mask[0] = True
        selection = allocate(
            table,
            self.content_keys,
            budget_multiplier=4.0,
            utilization=1.0,
            hard_margin=1.0,
            leverage_cap_fraction=0.05,
        )
        self.assertEqual(0, selection[0])

    def test_total_ratio_is_order_independent(self) -> None:
        table = self._table()
        selection = [0, 1, 2, 0, 1, 2][: len(table)]
        forward = table.total_ratio(selection)
        pairs = list(enumerate(selection))
        random.Random(7).shuffle(pairs)
        backward = math.fsum(
            table.weights[index] * table.ratio(index, model)
            for index, model in pairs
        )
        self.assertEqual(forward, backward)


class RoutingTest(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = load_bundled_policy()
        self.artifact = load_bundled_artifact()

    def test_identifier_and_order_changes_do_not_change_decisions(self) -> None:
        base = _batch()
        baseline = dict(
            zip(
                [episode.prompt for episode in base.episodes],
                route(base, self.policy, self.artifact, "balanced"),
            )
        )
        order = list(range(len(base.episodes)))
        random.Random(11).shuffle(order)
        shuffled = _batch(
            episode_ids=[f"zz-{index}" for index in range(len(base.episodes))],
            order=order,
        )
        result = dict(
            zip(
                [episode.prompt for episode in shuffled.episodes],
                route(shuffled, self.policy, self.artifact, "balanced"),
            )
        )
        self.assertEqual(baseline, result)

    def test_submission_covers_every_episode_once(self) -> None:
        batch = _batch()
        for tier in TIERS:
            submission = build_submission(batch, self.policy, self.artifact, tier)
            self.assertEqual(tier, submission.tier)
            self.assertEqual(
                [episode.episode_id for episode in batch.episodes],
                [decision.episode_id for decision in submission.decisions],
            )
            self.assertTrue(
                all(
                    decision.model_id in MODEL_IDS
                    for decision in submission.decisions
                )
            )

    def test_missing_artifact_degrades_to_all_light(self) -> None:
        batch = _batch()
        submission = build_submission(batch, self.policy, None, "premium")
        self.assertEqual(
            [MODEL_IDS[0]] * len(batch.episodes),
            [decision.model_id for decision in submission.decisions],
        )

    def test_expired_deadline_degrades_to_all_light(self) -> None:
        batch = _batch()
        models = route(batch, self.policy, self.artifact, "premium", deadline=-1.0)
        self.assertEqual([MODEL_IDS[0]] * len(batch.episodes), models)

    def test_atomic_write_leaves_only_the_submission(self) -> None:
        batch = _batch()
        submission = build_submission(batch, self.policy, self.artifact, "fast")
        with tempfile.TemporaryDirectory() as directory:
            target = pathlib.Path(directory) / "submission.json"
            write_submission_atomic(target, submission)
            self.assertEqual(
                ["submission.json"],
                sorted(item.name for item in pathlib.Path(directory).iterdir()),
            )
            self.assertEqual(0o644, target.stat().st_mode & 0o777)
            json.loads(target.read_text(encoding="utf-8"))

    def test_schema_version_mismatch_is_rejected(self) -> None:
        batch = _batch()
        with self.assertRaises(ProtocolError):
            build_submission(batch, self.policy, self.artifact, "turbo")


class ContainerSurfaceTest(unittest.TestCase):
    """Guard the build-context whitelist.

    ``.dockerignore`` excludes everything with ``**`` and then re-includes
    individual files.  A new runtime module or the artifact left out of that
    list still passes every local test — the image simply fails at import time
    inside the operator's run, which costs the whole tier after three retries.
    """

    RUNTIME_FILES = (
        "container/entrypoint.py",
        "src/ossp_router/__init__.py",
        "src/ossp_router/protocol.py",
        "src/ossp_router/resources/__init__.py",
        "src/ossp_router/resources/routing-policy.v1.json",
        "src/ossp_router/resources/router-artifact.v1.json",
        "src/ossp_router/route/__init__.py",
        "src/ossp_router/route/allocate.py",
        "src/ossp_router/route/cost.py",
        "src/ossp_router/route/features.py",
        "src/ossp_router/route/main.py",
        "src/ossp_router/route/predict.py",
    )

    def test_every_runtime_file_is_reincluded(self) -> None:
        patterns = {
            line.strip()
            for line in (ROOT / ".dockerignore").read_text("utf-8").splitlines()
        }
        missing = [
            path for path in self.RUNTIME_FILES if f"!{path}" not in patterns
        ]
        self.assertEqual([], missing)

    def test_runtime_runs_from_the_copied_file_set_alone(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            staging = pathlib.Path(directory) / "opt-router"
            for relative in self.RUNTIME_FILES:
                source = ROOT / relative
                # The image flattens ``src`` and ``container/entrypoint.py``
                # into one directory on PYTHONPATH.
                stripped = relative.split("/", 1)[1] if relative.startswith("src/") else pathlib.Path(relative).name
                target = staging / stripped
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(source.read_bytes())
            output = pathlib.Path(directory) / "submission.json"
            completed = subprocess.run(
                [sys.executable, str(staging / "entrypoint.py"),
                 "--input", str(ROOT / "data" / "toy" / "inputs.json"),
                 "--tier", "premium",
                 "--output", str(output)],
                capture_output=True,
                text=True,
                env={"PYTHONPATH": str(staging), "PATH": "/usr/bin:/bin"},
            )
            self.assertEqual(0, completed.returncode, completed.stderr)
            self.assertEqual(3, len(json.loads(output.read_text("utf-8"))["decisions"]))

    def test_runtime_imports_only_the_standard_library(self) -> None:
        allowed = {"ossp_router"}
        offenders = []
        for relative in self.RUNTIME_FILES:
            if not relative.endswith(".py"):
                continue
            tree = ast.parse((ROOT / relative).read_text("utf-8"))
            for node in ast.walk(tree):
                names = []
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    if node.level:  # relative import inside the package
                        continue
                    names = [node.module or ""]
                for name in names:
                    module = name.split(".")[0]
                    if module in allowed or module in sys.stdlib_module_names:
                        continue
                    offenders.append(f"{relative}: {name}")
        self.assertEqual([], offenders)


class CommandLineTest(unittest.TestCase):
    def _run(self, arguments):
        environment = {
            "PYTHONPATH": str(ROOT / "src"),
            "PATH": "/usr/bin:/bin",
        }
        return subprocess.run(
            [sys.executable, "-m", "ossp_router.route.main", *arguments],
            capture_output=True,
            text=True,
            env=environment,
            cwd=str(ROOT),
        )

    def test_toy_input_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = pathlib.Path(directory) / "submission.json"
            completed = self._run(
                [
                    "--input",
                    str(ROOT / "data" / "toy" / "inputs.json"),
                    "--tier",
                    "fast",
                    "--output",
                    str(output),
                ]
            )
            self.assertEqual(0, completed.returncode, completed.stderr)
            document = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual("fast", document["tier"])
            self.assertEqual(3, len(document["decisions"]))

    def test_bad_input_exits_with_two(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = pathlib.Path(directory) / "submission.json"
            completed = self._run(
                [
                    "--input",
                    str(ROOT / "data" / "toy" / "outcomes.json"),
                    "--tier",
                    "fast",
                    "--output",
                    str(output),
                ]
            )
            self.assertEqual(2, completed.returncode)
            self.assertFalse(output.exists())
            self.assertTrue(completed.stderr.strip())


if __name__ == "__main__":
    unittest.main()
