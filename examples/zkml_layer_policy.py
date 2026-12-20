#!/usr/bin/env python3
"""Per-layer ZKML fixed-point scale policy synthesizer powered by RankGuard.

Given a `.safetensors` layer file or a directory of `.safetensors` checkpoints,
this tool evaluates candidate fixed-point scales `b` inside rescaled wraparound
exponent `q` (encoded-integer congruence modulo `p^(b + q)`) against a heuristic
SVD-prefix spectral-estimate target (`min_rank_sla * min(m, n)`), selecting
the minimum bit-width scale `b_sla` satisfying the target (or falling back
to the Goldilocks peak `b*` if `q` cannot reach the target). Because SVD prefixes
orthogonally project rather than selecting coordinate submatrices, these scores
are heuristic spectral estimates rather than formal Lean rank certifications.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np

_PYTHON_DIR = Path(__file__).resolve().parents[1] / "python"
if str(_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(_PYTHON_DIR))

import rankguard_cli as rg  # noqa: E402

DEFAULT_CANDIDATE_SCALES: tuple[int, ...] = (8, 10, 12, 14, 16, 18, 20, 24)


def synthesize_layer_policy(
    loaded: rg.LoadedTensor,
    *,
    ring_bits: int = 32,
    prime: int = 2,
    min_rank_sla: float = 0.63,
    candidate_scales: Sequence[int] = DEFAULT_CANDIDATE_SCALES,
    eps_margin: float = 1.05,
    layer_label: str | None = None,
) -> dict[str, Any]:
    """Synthesize a heuristic per-layer fixed-point bit-budget policy for `loaded`.
    Uses sharp depth bound `ceil(q / b) = ((q - 1) // b) + 1` (valid for `b > 0`)."""
    if ring_bits < 1:
        raise ValueError("ring_bits (q) must be >= 1.")
    if prime < 2:
        raise ValueError("prime (p) must be >= 2.")
    if not (0.0 < min_rank_sla <= 1.0):
        raise ValueError("min_rank_sla must lie in (0.0, 1.0].")
    if eps_margin < 1.0:
        raise ValueError("eps_margin must be >= 1.0.")
    scales = sorted({int(b) for b in candidate_scales})
    if not scales or any(b < 1 for b in scales):
        raise ValueError("candidate_scales must be non-empty positive integers.")

    sigma = np.linalg.svd(loaded.matrix, full_matrices=False, compute_uv=False)
    full_rank = int(min(loaded.shape))
    target_r_min = int(math.ceil(min_rank_sla * full_rank))

    candidates: list[dict[str, Any]] = []
    for b in scales:
        eps_quant, _ = rg.compute_empirical_quantization_error(loaded.matrix, b)
        eps_budget = max(eps_margin * eps_quant, 1e-12)
        raw = rg.audit_svd_profile(sigma, p=prime, b=b, q=ring_bits, eps=eps_budget)
        best_d = int(raw["best_subspace_dim"])
        r_min = min(best_d, int(raw["certified_int_rank"])) if best_d > 0 else 0
        retained_ratio = (r_min / full_rank) if full_rank > 0 else 0.0
        m_max_sharp = ((ring_bits - 1) // b) + 1
        m_star_conservative = rg.critical_depth(ring_bits, b)
        candidates.append(
            {
                "scale_bits_b": b,
                "r_min": r_min,
                "retained_ratio": retained_ratio,
                "eps_quant": eps_quant,
                "eps_budget": eps_budget,
                "beta_1": float(raw["beta_1"]),
                "best_subspace_dim": best_d,
                "m_max_sharp": m_max_sharp,
                "m_star_conservative": m_star_conservative,
                "meets_sla": r_min >= target_r_min,
            }
        )

    goldilocks_peak = dict(max(candidates, key=lambda c: (c["r_min"], -c["scale_bits_b"])))
    sla_passing = [c for c in candidates if c["meets_sla"]]
    if sla_passing:
        best_cost = min(sla_passing, key=lambda c: (c["scale_bits_b"], -c["r_min"]))
        recommended_policy = {**best_cost, "selection_reason": "min_cost_sla"}
        sla_met = True
    else:
        recommended_policy = {**goldilocks_peak, "selection_reason": "goldilocks_peak_sla_unmet"}
        sla_met = False

    return {
        "layer": layer_label if layer_label is not None else loaded.name,
        "tensor_name": loaded.name,
        "dtype": loaded.dtype,
        "sha256": loaded.sha256,
        "shape": [int(loaded.shape[0]), int(loaded.shape[1])],
        "full_rank": full_rank,
        "ring_bits": int(ring_bits),
        "prime": int(prime),
        "min_rank_sla": float(min_rank_sla),
        "target_r_min": target_r_min,
        "sla_met": sla_met,
        "recommended_policy": recommended_policy,
        "goldilocks_peak": goldilocks_peak,
        "candidates": candidates,
    }


def _collect_safetensors_targets(
    *,
    safetensors_path: str | Path | None = None,
    checkpoint_dir: str | Path | None = None,
    tensor_name: str | None = None,
) -> list[tuple[Path, str, str]]:
    """Return deterministic `(path, tensor_key, label)` triples for all target 2D tensors."""
    if (safetensors_path is None) == (checkpoint_dir is None):
        raise ValueError("Specify exactly one of safetensors_path or checkpoint_dir.")

    targets: list[tuple[Path, str, str]] = []
    if safetensors_path is not None:
        sf_path = Path(safetensors_path)
        tensors = sorted(
            (t for t in rg.list_safetensors_tensors(sf_path) if t["is_2d"]),
            key=lambda t: t["name"],
        )
        if tensor_name is not None:
            matched = [t for t in tensors if t["name"] == tensor_name]
            if not matched:
                raise KeyError(f"2D tensor {tensor_name!r} not found in {sf_path}.")
            tensors = matched
        if not tensors:
            raise ValueError(f"No 2D tensors found in {sf_path}.")
        single = len(tensors) == 1
        for info in tensors:
            tname = info["name"]
            label = tname if single or tensor_name is not None else f"{sf_path.stem}::{tname}"
            targets.append((sf_path, tname, label))
        return targets

    ckpt_dir = Path(checkpoint_dir)
    if not ckpt_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {ckpt_dir}")
    files = sorted(ckpt_dir.glob("*.safetensors"))
    if not files:
        raise ValueError(f"No .safetensors files found in {ckpt_dir}.")
    for sf_path in files:
        tensors = sorted(
            (t for t in rg.list_safetensors_tensors(sf_path) if t["is_2d"]),
            key=lambda t: t["name"],
        )
        if tensor_name is not None:
            tensors = [t for t in tensors if t["name"] == tensor_name]
        single = len(tensors) == 1
        for info in tensors:
            tname = info["name"]
            label = sf_path.stem if single else f"{sf_path.stem}::{tname}"
            targets.append((sf_path, tname, label))
    if not targets:
        raise ValueError(f"No matching 2D tensors found under {ckpt_dir}.")
    return targets


def synthesize_checkpoint_policies(
    *,
    safetensors_path: str | Path | None = None,
    checkpoint_dir: str | Path | None = None,
    tensor_name: str | None = None,
    ring_bits: int = 32,
    prime: int = 2,
    min_rank_sla: float = 0.63,
    candidate_scales: Sequence[int] = DEFAULT_CANDIDATE_SCALES,
    eps_margin: float = 1.05,
) -> dict[str, Any]:
    """Synthesize per-layer policies across a `.safetensors` file or checkpoint directory."""
    targets = _collect_safetensors_targets(
        safetensors_path=safetensors_path,
        checkpoint_dir=checkpoint_dir,
        tensor_name=tensor_name,
    )
    layers: list[dict[str, Any]] = []
    for sf_path, tname, label in targets:
        loaded = rg.load_safetensors_matrix(sf_path, tensor_name=tname)
        layers.append(
            synthesize_layer_policy(
                loaded,
                ring_bits=ring_bits,
                prime=prime,
                min_rank_sla=min_rank_sla,
                candidate_scales=candidate_scales,
                eps_margin=eps_margin,
                layer_label=label,
            )
        )

    return {
        "ring_bits": int(ring_bits),
        "prime": int(prime),
        "min_rank_sla": float(min_rank_sla),
        "candidate_scales": sorted({int(b) for b in candidate_scales}),
        "num_layers": len(layers),
        "all_sla_met": all(layer["sla_met"] for layer in layers),
        "layers": layers,
    }


def format_policy_table(manifest: dict[str, Any]) -> str:
    """Format a human-readable summary table for a synthesized policy manifest."""
    lines = [
        (
            f"RankGuard ZKML Policy Synthesizer "
            f"(p={manifest['prime']}, q={manifest['ring_bits']}, "
            f"SLA={manifest['min_rank_sla'] * 100:.1f}%, "
            f"layers={manifest['num_layers']})"
        ),
        "-" * 116,
        (
            f"{'Layer':<34} {'Shape':<13} {'Full':>4} {'Target':>6} "
            f"{'b_rec':>5} {'r_min (Ret%)':>15} {'M_max':>5} {'b* (Peak)':>12} {'Status':<10}"
        ),
        "-" * 116,
    ]
    for entry in manifest["layers"]:
        rec = entry["recommended_policy"]
        peak = entry["goldilocks_peak"]
        shape_str = f"{entry['shape'][0]}x{entry['shape'][1]}"
        rec_str = f"{rec['r_min']:>4} ({rec['retained_ratio']:>6.1%})"
        peak_str = f"{peak['scale_bits_b']} ({peak['r_min']})"
        status = "SLA_MET" if entry["sla_met"] else "PEAK_ONLY"
        label = entry["layer"]
        if len(label) > 34:
            label = "..." + label[-31:]
        lines.append(
            f"{label:<34} {shape_str:<13} {entry['full_rank']:>4} {entry['target_r_min']:>6} "
            f"{rec['scale_bits_b']:>5} {rec_str:>15} {rec['m_max_sharp']:>5} {peak_str:>12} {status:<10}"
        )
    lines.append("-" * 116)
    lines.append(f"All layers meet SLA: {manifest['all_sla_met']}")
    return "\n".join(lines)


def _parse_scales(spec: str) -> tuple[int, ...]:
    parts = [s.strip() for s in spec.split(",") if s.strip()]
    if not parts:
        raise ValueError("--scales cannot be empty.")
    return tuple(int(p) for p in parts)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Synthesize minimum-cost per-layer ZKML quantization policies using RankGuard."
    )
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--safetensors", type=str, help="Path to a .safetensors layer/checkpoint file.")
    src_group.add_argument("--checkpoint-dir", type=str, help="Directory of .safetensors layer files.")
    parser.add_argument("--tensor", type=str, default=None, help="Optional tensor key inside --safetensors.")
    parser.add_argument("--ring-bits", type=int, default=32, help="Modulus ring exponent q (default: 32).")
    parser.add_argument("--prime", type=int, default=2, help="Prime base p (default: 2).")
    parser.add_argument(
        "--min-rank-sla",
        type=float,
        default=0.63,
        help="Required certified rank fraction of min(m, n) (default: 0.63).",
    )
    parser.add_argument(
        "--scales",
        type=str,
        default="8,10,12,14,16,18,20,24",
        help="Comma-separated candidate scale exponents b.",
    )
    parser.add_argument("--out", type=str, default=None, help="Optional output path for JSON policy manifest.")
    parser.add_argument("--json", action="store_true", help="Print JSON manifest to stdout instead of table.")
    args = parser.parse_args(argv)

    manifest = synthesize_checkpoint_policies(
        safetensors_path=args.safetensors,
        checkpoint_dir=args.checkpoint_dir,
        tensor_name=args.tensor,
        ring_bits=args.ring_bits,
        prime=args.prime,
        min_rank_sla=args.min_rank_sla,
        candidate_scales=_parse_scales(args.scales),
    )

    if args.out is not None:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(manifest, indent=2))
    else:
        print(format_policy_table(manifest))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
