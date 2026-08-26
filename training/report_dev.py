#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 ossp-2026-llm-router-challenge contributors
# SPDX-License-Identifier: Apache-2.0

"""Score this router and the four public baselines on held-out Dev.

Dev is never used to fit coefficients and never used to pick safety
parameters — ``calibrate.py`` works from out-of-fold Train predictions — so the
table this produces is a genuine held-out measurement rather than the value the
configuration was tuned against.

Scoring goes through the official ``ossp_router.cli self-check``, which is the
same 160-digit ``Decimal`` scorer the operator runs.  Re-implementing it here
would risk agreeing with itself and disagreeing with the grader.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "training"))

from ossp_router.protocol import TIERS  # noqa: E402
from ossp_router.protocol import load_bundled_policy, load_input  # noqa: E402

from build_dataset import resolve_input_path  # noqa: E402
from oracle import load_truth, oracle_report, recovery  # noqa: E402

BASELINES = ("all-light", "prompt-heuristic", "feature-budget", "hash-regex")


def _run(arguments: Sequence[str]) -> None:
    completed = subprocess.run(
        [sys.executable, *arguments],
        cwd=str(ROOT),
        env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"{' '.join(arguments)} 실패 ({completed.returncode}): {completed.stderr}"
        )


def prepare_evaluation_split(directory: Path) -> Path:
    """Align the prompt file and the outcome file on the same episode set.

    When materialization has not been run the prompt file is missing the
    fetch-only AIME episodes, and the scorer requires the submission to cover
    exactly the input episodes, so the outcome file is filtered to match.
    """

    directory.mkdir(parents=True, exist_ok=True)
    input_path, complete = resolve_input_path("dev")
    inputs = load_input(input_path)
    identifiers = {episode.episode_id for episode in inputs.episodes}

    source = json.loads((ROOT / "data" / "dev" / "outcomes.json").read_text("utf-8"))
    source["episodes"] = [
        episode
        for episode in source["episodes"]
        if episode["episode_id"] in identifiers
    ]
    (directory / "outcomes.json").write_text(
        json.dumps(source, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (directory / "inputs.json").write_text(
        input_path.read_text(encoding="utf-8"), encoding="utf-8"
    )
    if not complete:
        print(
            f"경고: 완전한 Dev가 아닙니다({len(identifiers)}문항). "
            "tools/materialize_public_data.py 실행 후 다시 측정하십시오.",
            file=sys.stderr,
        )
    return directory


def generate(name: str, evaluation: Path, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    inputs = str(evaluation / "inputs.json")
    if name == "all-light":
        _run(["baselines/always_light.py", "--input", inputs, "--output-dir", str(target)])
        return
    for tier in TIERS:
        output = str(target / f"{tier}.json")
        if name == "prompt-heuristic":
            _run(["baselines/prompt_heuristic.py", "--input", inputs, "--tier", tier, "--output", output])
        elif name == "feature-budget":
            _run(["baselines/feature_budget.py", "--input", inputs, "--tier", tier, "--output", output])
        elif name == "hash-regex":
            _run(
                [
                    "baselines/hash_regex.py",
                    "--input",
                    inputs,
                    "--artifact",
                    "baselines/hash-regex-public.v1.json",
                    "--tier",
                    tier,
                    "--output",
                    output,
                ]
            )
        elif name == "ours":
            _run(["-m", "ossp_router.route.main", "--input", inputs, "--tier", tier, "--output", output])
        else:
            raise ValueError(name)


def self_check(evaluation: Path, submissions: Path, report: Path) -> Dict[str, Any]:
    _run(
        [
            "-m",
            "ossp_router.cli",
            "self-check",
            "--input",
            str(evaluation / "inputs.json"),
            "--outcomes",
            str(evaluation / "outcomes.json"),
            "--submissions",
            str(submissions),
            "--report",
            str(report),
        ]
    )
    return json.loads(report.read_text(encoding="utf-8"))


def summarise(report: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "final_score": float(report["final_score"]),
        "tiers": {
            tier: {
                "score": float(report["tiers"][tier]["tier_score"]),
                "ratio": float(report["tiers"][tier]["budget_ratio"]),
                "passed": bool(report["tiers"][tier]["budget_passed"]),
                "near_budget": bool(report["tiers"][tier]["near_budget"]),
            }
            for tier in TIERS
        },
    }


def markdown(
    results: Mapping[str, Any], oracle: Mapping[str, Any], episodes: int, complete: bool
) -> str:
    lines: List[str] = []
    lines.append("<!--")
    lines.append("SPDX-FileCopyrightText: Copyright 2026 ossp-2026-llm-router-challenge contributors")
    lines.append("SPDX-License-Identifier: Apache-2.0")
    lines.append("-->")
    lines.append("")
    lines.append("# 공개 Dev 결과")
    lines.append("")
    lines.append(
        f"문항 수 {episodes}. 점수·비용은 공식 `ossp_router.cli self-check`"
        "(160자리 Decimal)로 계산했습니다."
    )
    if not complete:
        lines.append("")
        lines.append(
            "> **주의**: `tools/materialize_public_data.py`가 받아오는 AIME 12문항이 빠진 "
            "868문항 부분집합입니다. 공식 880문항 수치와 직접 비교할 수 없으며, "
            "같은 부분집합에서 계산한 baseline·오라클과만 비교하십시오."
        )
    lines.append("")
    lines.append("각 칸은 `점수 / 비용 비율`이며 한도는 Fast 1.25, Balanced 2.0, Premium 4.0입니다.")
    lines.append("")
    lines.append("| 라우터 | Fast | Balanced | Premium | 가중 최종 | 회수율 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for name, summary in results.items():
        cells = []
        for tier in TIERS:
            entry = summary["tiers"][tier]
            mark = "" if entry["passed"] else " **(초과→0)**"
            cells.append(f"{entry['score']:.6f} / {entry['ratio']:.6f}{mark}")
        label = "**본 프로젝트**" if name == "ours" else name
        lines.append(
            f"| {label} | " + " | ".join(cells) + f" | {summary['final_score']:.6f} "
            f"| {recovery(summary['final_score'], oracle):.1%} |"
        )
    lines.append(
        f"| _오라클 상한_ | {oracle['tiers']['fast']['score']:.6f} / "
        f"{oracle['tiers']['fast']['ratio']:.6f} | "
        f"{oracle['tiers']['balanced']['score']:.6f} / "
        f"{oracle['tiers']['balanced']['ratio']:.6f} | "
        f"{oracle['tiers']['premium']['score']:.6f} / "
        f"{oracle['tiers']['premium']['ratio']:.6f} | "
        f"{oracle['weighted_final']:.6f} | 100.0% |"
    )
    lines.append("")
    lines.append("## 예산 여유")
    lines.append("")
    lines.append("| 라우터 | Fast 사용률 | Balanced 사용률 | Premium 사용률 | `near_budget` 경고 |")
    lines.append("| --- | ---: | ---: | ---: | --- |")
    limits = {"fast": 1.25, "balanced": 2.0, "premium": 4.0}
    for name, summary in results.items():
        warned = [
            tier for tier in TIERS if summary["tiers"][tier]["near_budget"]
        ]
        label = "**본 프로젝트**" if name == "ours" else name
        lines.append(
            f"| {label} | "
            + " | ".join(
                f"{summary['tiers'][tier]['ratio'] / limits[tier]:.1%}"
                for tier in TIERS
            )
            + f" | {'없음' if not warned else ', '.join(warned)} |"
        )
    lines.append("")
    lines.append("## 회수율의 정의")
    lines.append("")
    lines.append("```text")
    lines.append("recovery = (final_score - all_light) / (oracle - all_light)")
    lines.append(
        f"         = (final_score - {oracle['all_light_final']:.6f}) / "
        f"{oracle['recovery_denominator']:.6f}"
    )
    lines.append("```")
    lines.append("")
    lines.append(
        "라우팅 점수는 단독으로는 해석하기 어렵습니다. 전량 light가 이미 "
        f"{oracle['all_light_final']:.4f}이고 완전 정보 상한이 "
        f"{oracle['weighted_final']:.4f}이므로, 실제로 의미 있는 값은 그 사이 "
        f"{oracle['recovery_denominator']:.4f}를 얼마나 회수했는가입니다."
    )
    lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=ROOT / "build" / "dev-eval")
    parser.add_argument("--report", type=Path, default=ROOT / "reports" / "dev-results.md")
    parser.add_argument("--json", type=Path, default=ROOT / "build" / "dev-results.json")
    args = parser.parse_args(argv)

    evaluation = prepare_evaluation_split(args.build)
    inputs = load_input(evaluation / "inputs.json")
    episode_ids = [episode.episode_id for episode in inputs.episodes]
    _input_path, complete = resolve_input_path("dev")

    results: Dict[str, Any] = {}
    for name in (*BASELINES, "ours"):
        target = args.build / name
        generate(name, evaluation, target)
        report = self_check(evaluation, target, args.build / f"{name}-report.json")
        results[name] = summarise(report)
        summary = results[name]
        print(
            f"{name:<16s} final={summary['final_score']:.6f}  "
            + "  ".join(
                f"{tier}={summary['tiers'][tier]['score']:.4f}/"
                f"{summary['tiers'][tier]['ratio']:.4f}"
                + ("" if summary["tiers"][tier]["passed"] else "!")
                for tier in TIERS
            )
        )

    policy = load_bundled_policy()
    scores, costs = load_truth("dev", policy, episode_ids)
    oracle = oracle_report(scores, costs, policy)
    print(
        f"{'oracle':<16s} final={oracle['weighted_final']:.6f}  "
        f"recovery denominator={oracle['recovery_denominator']:.6f}"
    )
    for name, summary in results.items():
        print(f"  {name:<16s} recovery={recovery(summary['final_score'], oracle):.1%}")

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        markdown(results, oracle, len(episode_ids), complete), encoding="utf-8"
    )
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(
        json.dumps(
            {"results": results, "oracle": oracle, "episodes": len(episode_ids)},
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"reports → {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
