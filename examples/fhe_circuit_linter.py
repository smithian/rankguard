#!/usr/bin/env python3
"""Static depth-barrier linter for mixed-scale encrypted/modular pipelines.

Provides a heuristic mixed-precision generalization of RankGuard/DepthDegradation.lean's
uniform `(M - 1) * b < q` condition to heterogeneous scale schedules `(b_1, ..., b_M)`
between bootstrapping / range-cleaning barriers (in rescaled wraparound units `q`):

    q_eff = q - (sum(active_scales) - min(active_scales))

Whenever `q_eff >= 1`, the common-scale effective modulus criterion remains positive (`SOUND`,
noting that full rank lower bounds also require composed-target invertibility, `‖Yinv‖_F ε_M < 1`,
and a positive formula value after logarithmic norm-ratio correction). Whenever `q_eff <= 0`,
uniform rank guarantees no longer hold (`CRITICAL: RANK-0 COLLAPSE POSSIBLE`).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from typing import Any, Sequence


@dataclass(frozen=True)
class EncryptedStage:
    name: str
    scale_bits_b: int
    rescaled_or_bootstrapped_before: bool = False


def lint_encrypted_block(stages: Sequence[EncryptedStage], modulus_bits_q: int) -> dict[str, Any]:
    """Verify modular depth soundness across a heterogeneous stage sequence."""
    if modulus_bits_q < 1:
        raise ValueError("modulus_bits_q (q) must be >= 1.")
    if not stages:
        raise ValueError("stages must be a non-empty sequence.")

    active_scales: list[int] = []
    segment = 1
    num_barriers = 0
    results: list[dict[str, Any]] = []
    first_failure: dict[str, Any] | None = None

    for idx, stage in enumerate(stages, start=1):
        if stage.scale_bits_b < 0:
            raise ValueError(f"Stage {stage.name!r} has negative scale_bits_b={stage.scale_bits_b}.")
        if stage.rescaled_or_bootstrapped_before and active_scales:
            active_scales = []
            segment += 1
            num_barriers += 1

        active_scales.append(stage.scale_bits_b)
        total_active_scale = sum(active_scales)
        min_active_scale = min(active_scales)
        worst_other_denom = total_active_scale - min_active_scale
        q_eff = modulus_bits_q - worst_other_denom
        beta_eff = total_active_scale / (modulus_bits_q + min_active_scale)
        sound = q_eff >= 1
        status = "SOUND" if sound else "CRITICAL: RANK-0 COLLAPSE POSSIBLE"

        entry = {
            "stage_index": idx,
            "segment": segment,
            "name": stage.name,
            "scale_bits_b": stage.scale_bits_b,
            "rescaled_or_bootstrapped_before": stage.rescaled_or_bootstrapped_before,
            "active_scales": list(active_scales),
            "uncleaned_depth": len(active_scales),
            "worst_other_denom": worst_other_denom,
            "q_eff": q_eff,
            "beta_eff": beta_eff,
            "sound": sound,
            "status": status,
        }
        results.append(entry)
        if not sound and first_failure is None:
            first_failure = entry

    passed = first_failure is None
    min_q_eff = min(r["q_eff"] for r in results)
    overall_status = "SOUND" if passed else "CRITICAL: RANK-0 COLLAPSE POSSIBLE"
    return {
        "modulus_bits_q": int(modulus_bits_q),
        "passed": passed,
        "status": overall_status,
        "num_stages": len(stages),
        "num_barriers": num_barriers,
        "min_q_eff": min_q_eff,
        "first_failure": first_failure,
        "stages": results,
    }


def build_demo_schedules() -> dict[str, Any]:
    """Build the 4-stage `b=40, q=120` unbootstrapped vs. barrier-remediated demo."""
    modulus_bits_q = 120
    unbootstrapped_stages = [
        EncryptedStage("o_proj", scale_bits_b=40),
        EncryptedStage("lora_down_A", scale_bits_b=40),
        EncryptedStage("lora_up_B", scale_bits_b=40),
        EncryptedStage("mlp.gate_proj", scale_bits_b=40),
    ]
    remediated_stages = [
        EncryptedStage("o_proj", scale_bits_b=40),
        EncryptedStage("lora_down_A", scale_bits_b=40),
        EncryptedStage("lora_up_B", scale_bits_b=40),
        EncryptedStage("mlp.gate_proj", scale_bits_b=40, rescaled_or_bootstrapped_before=True),
    ]
    return {
        "modulus_bits_q": modulus_bits_q,
        "unbootstrapped": lint_encrypted_block(unbootstrapped_stages, modulus_bits_q=modulus_bits_q),
        "remediated": lint_encrypted_block(remediated_stages, modulus_bits_q=modulus_bits_q),
        "input_schedules": {
            "unbootstrapped": [asdict(s) for s in unbootstrapped_stages],
            "remediated": [asdict(s) for s in remediated_stages],
        },
    }


def format_lint_report(title: str, report: dict[str, Any]) -> str:
    """Format a human-readable stage-by-stage lint report."""
    lines = [
        f"{title} (q={report['modulus_bits_q']}, barriers={report['num_barriers']}) -> {report['status']}",
        "-" * 96,
        f"{'#':>2} {'Seg':>3} {'Stage':<18} {'b':>4} {'Barrier':>7} {'OtherDenom':>10} {'q_eff':>6} {'beta_eff':>8}  Status",
        "-" * 96,
    ]
    for st in report["stages"]:
        barrier = "YES" if st["rescaled_or_bootstrapped_before"] else "-"
        lines.append(
            f"{st['stage_index']:>2} {st['segment']:>3} {st['name']:<18} {st['scale_bits_b']:>4} "
            f"{barrier:>7} {st['worst_other_denom']:>10} {st['q_eff']:>6} {st['beta_eff']:>8.4f}  {st['status']}"
        )
    lines.append("-" * 96)
    return "\n".join(lines)


def _parse_stage_specs(spec: str) -> list[EncryptedStage]:
    stages: list[EncryptedStage] = []
    for raw_item in spec.split(","):
        item = raw_item.strip()
        if not item:
            continue
        barrier = False
        if item.startswith("!"):
            barrier = True
            item = item[1:]
        if ":" not in item:
            raise ValueError(f"Expected '[!]name:scale_bits' stage entry, got {raw_item!r}.")
        name, bits_str = item.rsplit(":", 1)
        stages.append(
            EncryptedStage(
                name=name.strip(),
                scale_bits_b=int(bits_str.strip()),
                rescaled_or_bootstrapped_before=barrier,
            )
        )
    if not stages:
        raise ValueError("--stages produced no valid stages.")
    return stages


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Static mixed-scale RNS-CKKS and Ring-MPC depth barrier linter."
    )
    parser.add_argument(
        "--modulus-bits",
        type=int,
        default=120,
        help="Total modulus bits q for --stages linting (default: 120).",
    )
    parser.add_argument(
        "--stages",
        type=str,
        default=None,
        help="Comma-separated '[!]name:scale_bits' stages (prefix '!' marks bootstrap/range-clean barrier before stage).",
    )
    parser.add_argument("--json", action="store_true", help="Emit structured JSON for CI pipelines.")
    args = parser.parse_args(argv)

    if args.stages is not None:
        stages = _parse_stage_specs(args.stages)
        report = lint_encrypted_block(stages, modulus_bits_q=args.modulus_bits)
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print(format_lint_report("Custom Encrypted Pipeline Lint", report))
        return 0 if report["passed"] else 1

    demo = build_demo_schedules()
    if args.json:
        print(json.dumps(demo, indent=2))
    else:
        print(format_lint_report("1. Unbootstrapped Chain (o_proj -> lora_down_A -> lora_up_B -> mlp.gate_proj)", demo["unbootstrapped"]))
        print()
        print(format_lint_report("2. Barrier-Remediated Chain (bootstrap before mlp.gate_proj)", demo["remediated"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
