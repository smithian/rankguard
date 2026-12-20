#!/usr/bin/env python3
"""RankGuard parameter auditor and constructive low-rank spoofing witness generator.

Implements the exact Lean 4 bit-budget rank-floor formulas and constructive collapse witnesses
from `RankGuard/SingleLayerSoundness.lean` and `RankGuard/DepthDegradation.lean`, together with
model-assisted heuristic SVD-prefix spectral estimates for `.safetensors` matrices. Note that in
Lean's two-error check `Y = p^(-b) Z_int + p^q G_int + L`, `q` is the rescaled wraparound
exponent (clearing `p^(-b)` gives encoded-integer congruence modulo `p^(b + q)`).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, asdict
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
from typing import Any, Sequence

import numpy as np


_SAFETENSORS_DTYPES: dict[str, tuple[np.dtype, int]] = {
    "F64": (np.dtype("<f8"), 8),
    "F32": (np.dtype("<f4"), 4),
    "F16": (np.dtype("<f2"), 2),
    "BF16": (np.dtype("<u2"), 2),
    "I8": (np.dtype("<i1"), 1),
    "U8": (np.dtype("<u1"), 1),
}


@dataclass
class LoadedTensor:
    name: str
    dtype: str
    shape: tuple[int, ...]
    raw_bytes: bytes
    sha256: str
    matrix: np.ndarray
    metadata: dict[str, Any]


def decode_tensor_bytes(raw: bytes, dtype: str, shape: Sequence[int]) -> np.ndarray:
    """Decode raw little-endian safetensors bytes (including BF16) into a float64 NumPy array."""
    if dtype not in _SAFETENSORS_DTYPES:
        raise ValueError(f"Unsupported safetensors dtype {dtype!r}; supported: {sorted(_SAFETENSORS_DTYPES)}")
    np_dtype, itemsize = _SAFETENSORS_DTYPES[dtype]
    shape_tuple = tuple(int(dim) for dim in shape)
    expected_bytes = itemsize * math.prod(shape_tuple)
    if len(raw) != expected_bytes:
        raise ValueError(
            f"Byte-length mismatch for dtype={dtype}, shape={shape_tuple}: "
            f"expected {expected_bytes} bytes, got {len(raw)}."
        )
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype="<u2")
        arr = (u16.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    else:
        arr = np.frombuffer(raw, dtype=np_dtype).astype(np.float64, copy=True)
    return arr.reshape(shape_tuple)


def encode_float64_to_bf16_bytes(arr: np.ndarray) -> bytes:
    """Round-to-nearest-even (via float32 truncation/rounding) helper for BF16 test fixtures."""
    f32 = np.asarray(arr, dtype="<f4")
    u32 = f32.view("<u4")
    # IEEE-754 round-to-nearest-even from binary32 to bfloat16
    rounding_bias = ((u32 >> 16) & np.uint32(1)) + np.uint32(0x7FFF)
    bf16 = ((u32 + rounding_bias) >> 16).astype("<u2")
    return bf16.tobytes()


def write_safetensors(
    path: str | Path,
    tensors: dict[str, tuple[str, Sequence[int], bytes]],
    metadata: dict[str, str] | None = None,
) -> Path:
    """Write one or more tensors to a standard `.safetensors` file (8-byte `<Q` + JSON + data)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    offset = 0
    payload_chunks: list[bytes] = []
    for name, (dtype, shape, raw) in tensors.items():
        if dtype not in _SAFETENSORS_DTYPES:
            raise ValueError(f"Unsupported dtype {dtype!r}")
        _, itemsize = _SAFETENSORS_DTYPES[dtype]
        shape_list = [int(x) for x in shape]
        expected = itemsize * math.prod(shape_list)
        if len(raw) != expected:
            raise ValueError(f"Tensor {name!r}: expected {expected} bytes, got {len(raw)}")
        end = offset + len(raw)
        header[name] = {
            "dtype": dtype,
            "shape": shape_list,
            "data_offsets": [offset, end],
        }
        payload_chunks.append(raw)
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    pad_len = (-len(header_bytes)) % 8
    header_bytes += b" " * pad_len
    with out_path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        for chunk in payload_chunks:
            fh.write(chunk)
    return out_path


def _read_safetensors_header(path: str | Path) -> tuple[int, dict[str, Any], dict[str, Any]]:
    p = Path(path)
    with p.open("rb") as fh:
        len_bytes = fh.read(8)
        if len(len_bytes) != 8:
            raise ValueError(f"Invalid safetensors file {p}: fewer than 8 bytes.")
        (header_len,) = struct.unpack("<Q", len_bytes)
        header_raw = fh.read(header_len)
        if len(header_raw) != header_len:
            raise ValueError(f"Truncated safetensors header in {p}.")
    header = json.loads(header_raw.decode("utf-8"))
    metadata = header.get("__metadata__", {})
    tensors = {k: v for k, v in header.items() if k != "__metadata__"}
    return 8 + header_len, metadata, tensors


def list_safetensors_tensors(path: str | Path) -> list[dict[str, Any]]:
    """List tensor keys, dtypes, shapes, and byte sizes in a `.safetensors` file."""
    _, _, tensors = _read_safetensors_header(path)
    out: list[dict[str, Any]] = []
    for name, info in tensors.items():
        start, end = info["data_offsets"]
        shape = [int(x) for x in info["shape"]]
        out.append(
            {
                "name": name,
                "dtype": info["dtype"],
                "shape": shape,
                "nbytes": int(end) - int(start),
                "is_2d": len(shape) == 2,
            }
        )
    return out


def load_safetensors_matrix(path: str | Path, tensor_name: str | None = None) -> LoadedTensor:
    """Load a 2D weight matrix from a `.safetensors` file into float64 NumPy array."""
    p = Path(path)
    data_base, metadata, tensors = _read_safetensors_header(p)
    if tensor_name is None:
        two_d = [k for k, v in tensors.items() if len(v["shape"]) == 2]
        if len(two_d) == 1:
            tensor_name = two_d[0]
        elif len(tensors) == 1:
            tensor_name = next(iter(tensors))
        else:
            raise ValueError(
                f"Multiple tensors in {p}; specify --tensor from: {sorted(tensors)}"
            )
    if tensor_name not in tensors:
        raise KeyError(f"Tensor {tensor_name!r} not found in {p}. Available: {sorted(tensors)}")
    info = tensors[tensor_name]
    shape = tuple(int(x) for x in info["shape"])
    if len(shape) != 2:
        raise ValueError(f"Expected 2D matrix for {tensor_name!r}, got shape {shape}.")
    start, end = (int(info["data_offsets"][0]), int(info["data_offsets"][1]))
    with p.open("rb") as fh:
        fh.seek(data_base + start)
        raw = fh.read(end - start)
    if len(raw) != end - start:
        raise ValueError(f"Truncated payload for {tensor_name!r} in {p}.")
    sha256 = hashlib.sha256(raw).hexdigest()
    mat = decode_tensor_bytes(raw, info["dtype"], shape)
    return LoadedTensor(
        name=tensor_name,
        dtype=info["dtype"],
        shape=shape,
        raw_bytes=raw,
        sha256=sha256,
        matrix=mat,
        metadata=metadata,
    )


def stability_exponent(b: int, q: int) -> float:
    """Single-layer modular leakage / stability exponent beta_1 = b / (b + q)."""
    if b < 0 or q <= 0:
        raise ValueError("Require b >= 0 and q >= 1.")
    return b / (b + q)


def depth_stability_exponent(M: int, b: int, q: int) -> float:
    """Depth-M effective stability exponent beta_M = (M * b) / (b + q)."""
    if M < 1 or b < 0 or q <= 0:
        raise ValueError("Require M >= 1, b >= 0, and q >= 1.")
    return (M * b) / (b + q)


def critical_depth(q: int, b: int) -> int:
    """Conservative depth horizon `M* = floor(q / b)` (defined for `b > 0`).
    Note the general Lean condition `(M - 1) * b < q` holds for all `M >= 1` when `b = 0`."""
    if b <= 0:
        raise ValueError("Critical depth floor(q / b) requires b >= 1.")
    return q // b


def is_depth_sound(M: int, b: int, q: int) -> bool:
    """Lean depth condition: `(M - 1) * b < q` (equivalently `M <= ceil(q / b)` when `b > 0`)."""
    return M >= 1 and q >= 1 and b >= 0 and (M - 1) * b < q


def composed_error_bound(layer_norms: Sequence[float], layer_eps: Sequence[float]) -> float:
    """Unbounded-G-safe Frobenius drift bound: prod(||Y_k||_F + eps_k) - prod(||Y_k||_F)."""
    if len(layer_norms) != len(layer_eps) or not layer_norms:
        raise ValueError("layer_norms and layer_eps must have matching non-zero length.")
    prod_perturbed = 1.0
    prod_clean = 1.0
    for y_norm, eps in zip(layer_norms, layer_eps):
        if y_norm < 0 or eps < 0:
            raise ValueError("Norms and error budgets must be non-negative.")
        prod_perturbed *= y_norm + eps
        prod_clean *= y_norm
    return prod_perturbed - prod_clean


def certified_rank_floor_single_layer(
    d: int,
    norm_y: float,
    p: int,
    b: int,
    q: int,
    eps: float,
) -> float:
    """Exact single-layer Lean conditional rank-floor formula:
    `(1 - b/(b+q)) * d - (d / ((b+q) * log2(p))) * log2((||Y||_F + eps) / sqrt(d))`.
    Applies formally when `Y` has left inverse `Yinv` and `||Yinv * L||_F < 1`.
    """
    if d <= 0:
        raise ValueError("Require d >= 1.")
    if p < 2:
        raise ValueError("Require prime p >= 2.")
    if b < 0 or q <= 0:
        raise ValueError("Require b >= 0 and q >= 1.")
    if norm_y <= 0 or eps < 0:
        raise ValueError("Require norm_y > 0 and eps >= 0.")
    beta1 = stability_exponent(b, q)
    denom = (b + q) * math.log2(p)
    arg = (norm_y + eps) / math.sqrt(d)
    return (1.0 - beta1) * d - (d / denom) * math.log2(arg)


@dataclass
class DepthAuditResult:
    mode: str
    d: int
    effective_dim: int
    p: int
    b: int
    q: int
    M: int
    critical_depth_M_star: int | None
    q_eff: int
    sound: bool
    beta_M: float
    composed_norm_y: float
    composed_eps: float
    certified_floor: float
    certified_int_floor: int
    normalized_floor: float


def certified_rank_floor_depth_m(
    d: int,
    layer_norms: Sequence[float],
    layer_eps: Sequence[float],
    p: int,
    b: int,
    q: int,
    mode: str = "sequential",
    composed_norm_y: float | None = None,
) -> DepthAuditResult:
    """Evaluate the depth-M rank-floor formula for sequential or Kronecker composition.
    Applies formally under `(M - 1) * b < q`, left-invertibility of composed `Y`, and
    `||Yinv||_F * eps_tilde < 1`; otherwise serves as an idealized parameter estimate.
    """
    M = len(layer_norms)
    if M == 0 or len(layer_eps) != M:
        raise ValueError("layer_norms and layer_eps must be non-empty and equal length.")
    if d <= 0 or p < 2 or b < 0 or q <= 0:
        raise ValueError("Invalid dimension/modulus parameters.")
    if mode not in ("sequential", "kronecker"):
        raise ValueError("mode must be 'sequential' or 'kronecker'.")

    eps_tilde = composed_error_bound(layer_norms, layer_eps)
    if mode == "sequential":
        eff_dim = d
        norm_y = composed_norm_y if composed_norm_y is not None else math.prod(layer_norms)
    else:
        eff_dim = d ** M
        norm_y = math.prod(layer_norms)

    m_star = critical_depth(q, b) if b >= 1 else None
    q_eff = q - (M - 1) * b
    sound = is_depth_sound(M, b, q)
    beta_m = depth_stability_exponent(M, b, q)

    if not sound or norm_y <= 0:
        floor_val = 0.0
        int_floor = 0
    else:
        denom = (b + q) * math.log2(p)
        arg = (norm_y + eps_tilde) / math.sqrt(eff_dim)
        floor_val = (1.0 - beta_m) * eff_dim - (eff_dim / denom) * math.log2(arg)
        int_floor = max(0, math.ceil(floor_val - 1e-12)) if floor_val > 0 else 0

    return DepthAuditResult(
        mode=mode,
        d=d,
        effective_dim=eff_dim,
        p=p,
        b=b,
        q=q,
        M=M,
        critical_depth_M_star=m_star,
        q_eff=q_eff,
        sound=sound,
        beta_M=beta_m,
        composed_norm_y=norm_y,
        composed_eps=eps_tilde,
        certified_floor=floor_val,
        certified_int_floor=int_floor,
        normalized_floor=(floor_val / eff_dim) if eff_dim > 0 else 0.0,
    )


def synthetic_transformer_svd(dim: int, decay: float = 0.25, rms_sv: float = 2.0) -> np.ndarray:
    """Generate a reproducible synthetic singular-value spectrum resembling a Transformer
    attention/MLP weight matrix (`768x768` or `4096x4096`), normalized so the RMS singular
    value equals `rms_sv` (`||Y||_F = rms_sv * sqrt(dim)`)."""
    idx = np.arange(1, dim + 1, dtype=np.float64)
    raw = idx ** (-decay)
    scale = rms_sv * math.sqrt(dim / float(np.sum(raw ** 2)))
    return scale * raw


def audit_svd_profile(
    singular_values: Sequence[float],
    p: int,
    b: int,
    q: int,
    eps: float,
) -> dict:
    """Compute a heuristic SVD-prefix spectral estimate by evaluating
    `certified_rank_floor_single_layer` across principal prefixes `1..N` where `sigma_d > eps`.
    Because orthogonal SVD projection does not preserve entrywise integrality of `Z_int`/`G_int`,
    these numbers are heuristic spectral estimates rather than formal coordinate-submatrix bounds.
    """
    sv = np.asarray(singular_values, dtype=np.float64)
    if sv.ndim != 1 or sv.size == 0:
        raise ValueError("singular_values must be a non-empty 1D sequence.")
    sq_cumsum = np.cumsum(sv ** 2)
    best_floor = 0.0
    best_d = 0
    for d in range(1, sv.size + 1):
        sigma_min = float(sv[d - 1])
        if sigma_min <= eps:
            break
        norm_y = float(math.sqrt(sq_cumsum[d - 1]))
        floor_d = certified_rank_floor_single_layer(d, norm_y, p, b, q, eps)
        if floor_d > best_floor:
            best_floor = floor_d
            best_d = d
    return {
        "dim": int(sv.size),
        "p": p,
        "b": b,
        "q": q,
        "eps": eps,
        "beta_1": stability_exponent(b, q),
        "best_subspace_dim": best_d,
        "certified_floor": best_floor,
        "certified_int_rank": max(0, math.ceil(best_floor - 1e-12)) if best_floor > 0 else 0,
        "retained_ratio": (max(0, math.ceil(best_floor - 1e-12)) / sv.size) if best_floor > 0 else 0.0,
    }


@dataclass
class SpoofWitnessResult:
    target_shape: tuple[int, int]
    p: int
    b0: int
    q: int
    eps: float
    spoof_b: int
    s_step: int
    target_rank: int
    spoof_rank: int
    exact_identity_verified: bool
    frobenius_residual: float
    numpy_residual: float
    within_budget: bool


def _exact_mat_mul(A: list[list[Fraction]], B: list[list[Fraction]]) -> list[list[Fraction]]:
    m = len(A)
    k = len(B)
    n = len(B[0])
    out = [[Fraction(0) for _ in range(n)] for _ in range(m)]
    for i in range(m):
        for t in range(k):
            a_it = A[i][t]
            if a_it == 0:
                continue
            for j in range(n):
                out[i][j] += a_it * B[t][j]
    return out


def generate_underconstrained_scale_spoof(
    Y_int: Sequence[Sequence[int]],
    b0: int,
    p: int,
    q: int,
    eps: float,
) -> dict:
    """Constructive rank-<=1 spoofing witness mirroring `underconstrained_scale_rank_spoof`.

    Works in exact `Fraction` arithmetic and cross-checks matrix rank & Frobenius residual
    with `numpy`.
    """
    m = len(Y_int)
    d = len(Y_int[0]) if m > 0 else 0
    if m == 0 or d == 0 or any(len(row) != d for row in Y_int):
        raise ValueError("Y_int must be a non-empty rectangular integer matrix.")
    if p < 2 or q < 1 or b0 < 0 or eps <= 0:
        raise ValueError("Require p >= 2, q >= 1, b0 >= 0, eps > 0.")

    Y_np = (np.asarray(Y_int, dtype=np.float64)) * (p ** (-b0))
    norm_y_upper = float(np.linalg.norm(Y_np, ord="fro")) + 1.0
    target_rank = int(np.linalg.matrix_rank(np.asarray(Y_int, dtype=np.float64)))

    if d == 1:
        Z_int = [[int(x) for x in row] for row in Y_int]
        G_int = [[0] for _ in range(m)]
        L_exact = [[Fraction(0) for _ in range(d)] for _ in range(m)]
        spoof_b = b0
        s = 0
    else:
        # Choose smallest s >= q + b0 such that (||Y||_F + 1) * d * p^(-s) <= eps
        s = q + b0
        while Fraction(int(math.ceil(norm_y_upper * d))) * Fraction(1, p ** s) > Fraction(eps).limit_denominator(10**12):
            s += 1
        # Also ensure strict float margin against rounding
        while norm_y_upper * d * (p ** (-s)) > eps * 0.99:
            s += 1

        b_id = (d - 1) * s
        q_id = q + b0
        spoof_b = b0 + b_id

        Z_id = [[p ** ((d - 1 + j - i) * s) for j in range(d)] for i in range(d)]
        G_id = [[-(p ** ((j - i) * s - q_id)) if i < j else 0 for j in range(d)] for i in range(d)]
        L_id = [[Fraction(-1, p ** ((i - j) * s)) if j < i else Fraction(0) for j in range(d)] for i in range(d)]

        Y_int_frac = [[Fraction(int(x)) for x in row] for row in Y_int]
        Z_id_frac = [[Fraction(x) for x in row] for row in Z_id]
        G_id_frac = [[Fraction(x) for x in row] for row in G_id]

        Z_int_frac = _exact_mat_mul(Y_int_frac, Z_id_frac)
        G_int_frac = _exact_mat_mul(Y_int_frac, G_id_frac)
        Z_int = [[int(x) for x in row] for row in Z_int_frac]
        G_int = [[int(x) for x in row] for row in G_int_frac]

        scale_y = Fraction(1, p ** b0)
        Y_exact = [[scale_y * Fraction(int(x)) for x in row] for row in Y_int]
        L_exact = _exact_mat_mul(Y_exact, L_id)

    # Exact verification: Y == p^(-spoof_b) Z_int + p^q G_int + L
    scale_y = Fraction(1, p ** b0)
    scale_z = Fraction(1, p ** spoof_b)
    scale_g = Fraction(p ** q)
    exact_ok = True
    frob_sq_exact = Fraction(0)
    for i in range(m):
        for j in range(d):
            lhs = scale_y * Fraction(int(Y_int[i][j]))
            rhs = scale_z * Fraction(Z_int[i][j]) + scale_g * Fraction(G_int[i][j]) + L_exact[i][j]
            if lhs != rhs:
                exact_ok = False
            frob_sq_exact += L_exact[i][j] * L_exact[i][j]

    frob_res = math.sqrt(float(frob_sq_exact))
    L_np = np.array([[float(x) for x in row] for row in L_exact], dtype=np.float64)
    numpy_res = float(np.linalg.norm(L_np, ord="fro"))

    # Exact rank of Z_int (over Q via Gaussian elimination; also verify with float SVD if small)
    Z_np = np.array([[float(x) for x in row] for row in Z_int], dtype=np.float64)
    spoof_rank = _exact_rank_fraction([[Fraction(x) for x in row] for row in Z_int])

    return {
        "summary": asdict(
            SpoofWitnessResult(
                target_shape=(m, d),
                p=p,
                b0=b0,
                q=q,
                eps=eps,
                spoof_b=spoof_b,
                s_step=s,
                target_rank=target_rank,
                spoof_rank=spoof_rank,
                exact_identity_verified=exact_ok,
                frobenius_residual=frob_res,
                numpy_residual=numpy_res,
                within_budget=(frob_res <= eps and numpy_res <= eps),
            )
        ),
        "Z_int": Z_int,
        "G_int": G_int,
        "Z_np_norm": float(np.linalg.norm(Z_np, ord="fro")),
    }


def _exact_rank_fraction(mat: list[list[Fraction]]) -> int:
    rows = len(mat)
    cols = len(mat[0]) if rows > 0 else 0
    A = [row[:] for row in mat]
    rank = 0
    for c in range(cols):
        pivot = None
        for r in range(rank, rows):
            if A[r][c] != 0:
                pivot = r
                break
        if pivot is None:
            continue
        A[rank], A[pivot] = A[pivot], A[rank]
        piv_val = A[rank][c]
        for j in range(c, cols):
            A[rank][j] /= piv_val
        for r in range(rows):
            if r != rank and A[r][c] != 0:
                factor = A[r][c]
                for j in range(c, cols):
                    A[r][j] -= factor * A[rank][j]
        rank += 1
    return rank


def generate_depth_collapse_spoof(d: int, p: int, b: int, q: int, M: int) -> dict:
    """Constructive rank-0 depth-collapse witness mirroring `critical_depth_rank_zero_collapse`
    whenever `(M - 1) * b >= q`."""
    if d < 1 or p < 2 or b < 0 or q < 0 or M < 1:
        raise ValueError("Invalid parameters for depth collapse witness.")
    if (M - 1) * b < q:
        raise ValueError(
            f"Depth M={M} is still inside the sound horizon ((M-1)*b={(M-1)*b} < q={q}); "
            f"collapse requires (M-1)*b >= q."
        )

    Z_layers: list[list[list[Fraction]]] = []
    G_layers: list[list[list[Fraction]]] = []
    combined_layers: list[list[list[Fraction]]] = []
    scale_z = Fraction(1, p ** b)
    scale_g = Fraction(p ** q)
    g0_coeff = p ** ((M - 1) * b - q)

    for k in range(M):
        if k == 0:
            Zk = [[Fraction(0) for _ in range(d)] for _ in range(d)]
            Gk = [[Fraction(g0_coeff) if i == j else Fraction(0) for j in range(d)] for i in range(d)]
        else:
            Zk = [[Fraction(1) if i == j else Fraction(0) for j in range(d)] for i in range(d)]
            Gk = [[Fraction(0) for _ in range(d)] for _ in range(d)]
        Ck = [
            [scale_z * Zk[i][j] + scale_g * Gk[i][j] for j in range(d)]
            for i in range(d)
        ]
        Z_layers.append(Zk)
        G_layers.append(Gk)
        combined_layers.append(Ck)

    prod_combined = combined_layers[0]
    prod_z = Z_layers[0]
    for k in range(1, M):
        prod_combined = _exact_mat_mul(prod_combined, combined_layers[k])
        prod_z = _exact_mat_mul(prod_z, Z_layers[k])

    ident = [[Fraction(1) if i == j else Fraction(0) for j in range(d)] for i in range(d)]
    return {
        "d": d,
        "p": p,
        "b": b,
        "q": q,
        "M": M,
        "g0_coeff": g0_coeff,
        "reproduces_identity": (prod_combined == ident),
        "composed_z_rank": _exact_rank_fraction(prod_z),
    }


def build_demo_tables() -> dict:
    """Generate the paper evaluation presets across MPC, RNS-CKKS, and SNARK/ZKML."""
    # 1. MPC / Ring Inference: p=2, q=64, b in {8,12,16,20}, M in {1..5}, d=768, I_d / unit-norm
    mpc_rows = []
    d_mpc = 768
    for b in (8, 12, 16, 20):
        for M in (1, 2, 3, 4, 5):
            # Normalized per-layer Frobenius norm sqrt(d), eps_k = 1e-3
            res = certified_rank_floor_depth_m(
                d=d_mpc,
                layer_norms=[math.sqrt(d_mpc)] * M,
                layer_eps=[1e-3] * M,
                p=2,
                b=b,
                q=64,
                mode="sequential",
                composed_norm_y=math.sqrt(d_mpc),
            )
            mpc_rows.append(asdict(res))

    # 2. RNS-CKKS Homomorphic Linear Layers: p=2, q in {120,180,240}, b=40, M in {1..7}
    ckks_rows = []
    d_ckks = 256
    for q in (120, 180, 240):
        for M in range(1, 8):
            res = certified_rank_floor_depth_m(
                d=d_ckks,
                layer_norms=[math.sqrt(d_ckks)] * M,
                layer_eps=[1e-4] * M,
                p=2,
                b=40,
                q=q,
                mode="sequential",
                composed_norm_y=math.sqrt(d_ckks),
            )
            ckks_rows.append(asdict(res))

    # 3. SNARK / ZKML Quantized Proof-of-Weights on synthetic 768x768 & 4096x4096 SVD profiles
    goldilocks_p = (1 << 64) - (1 << 32) + 1
    zkml_rows = []
    for dim in (768, 4096):
        sv = synthetic_transformer_svd(dim=dim, decay=0.25, rms_sv=2.0)
        for label, p_val, b_val, q_val, eps in (
            ("Goldilocks-exact-scale0", goldilocks_p, 0, 1, 1e-3),
            ("Goldilocks-q1-b8", goldilocks_p, 8, 1, 1e-3),
            ("BinaryRing-q32-b8", 2, 8, 32, 1e-3),
            ("BinaryRing-q64-b16", 2, 16, 64, 1e-3),
        ):
            row = audit_svd_profile(sv, p=p_val, b=b_val, q=q_val, eps=eps)
            row["preset"] = label
            zkml_rows.append(row)

    # 4. Constructive spoofing demos
    spoof_id = generate_underconstrained_scale_spoof(
        Y_int=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        b0=0,
        p=2,
        q=8,
        eps=1e-2,
    )["summary"]
    collapse_ckks = generate_depth_collapse_spoof(d=4, p=2, b=40, q=120, M=4)

    return {
        "mpc_uint64": mpc_rows,
        "rns_ckks": ckks_rows,
        "zkml_svd": zkml_rows,
        "spoof_demo": spoof_id,
        "depth_collapse_demo": collapse_ckks,
    }


def print_demo_tables(data: dict) -> None:
    print("=== 1. MPC / Ring Inference (p=2, q=64, uint64, d=768, eps_k=1e-3) ===")
    print(f"{'b':>4} {'M':>3} {'M*':>4} {'q_eff':>6} {'sound':>6} {'beta_M':>8} {'r_min':>9} {'r_min/d':>8}")
    for r in data["mpc_uint64"]:
        print(
            f"{r['b']:4d} {r['M']:3d} {str(r['critical_depth_M_star']):>4} "
            f"{r['q_eff']:6d} {str(r['sound']):>6} {r['beta_M']:8.4f} "
            f"{r['certified_int_floor']:9d} {r['normalized_floor']:8.4f}"
        )

    print("\n=== 2. RNS-CKKS Homomorphic Linear Layers (p=2, b=40, d=256, eps_k=1e-4) ===")
    print(f"{'q':>5} {'M':>3} {'M*':>4} {'q_eff':>6} {'sound':>6} {'beta_M':>8} {'r_min':>9} {'r_min/d':>8}")
    for r in data["rns_ckks"]:
        print(
            f"{r['q']:5d} {r['M']:3d} {str(r['critical_depth_M_star']):>4} "
            f"{r['q_eff']:6d} {str(r['sound']):>6} {r['beta_M']:8.4f} "
            f"{r['certified_int_floor']:9d} {r['normalized_floor']:8.4f}"
        )

    print("\n=== 3. SNARK / ZKML Synthetic Transformer SVD Audits (eps=1e-3) ===")
    print(f"{'dim':>5} {'preset':<25} {'b':>3} {'q':>3} {'beta_1':>8} {'d*':>5} {'r_min':>7} {'ratio':>7}")
    for r in data["zkml_svd"]:
        print(
            f"{r['dim']:5d} {r['preset']:<25} {r['b']:3d} {r['q']:3d} "
            f"{r['beta_1']:8.4f} {r['best_subspace_dim']:5d} {r['certified_int_rank']:7d} "
            f"{r['retained_ratio']:7.4f}"
        )

    s = data["spoof_demo"]
    print(
        f"\n=== 4. Constructive Spoof Witness (I_3, p={s['p']}, q={s['q']}, eps={s['eps']}) ===\n"
        f"  spoof_b={s['spoof_b']}, target_rank={s['target_rank']}, spoof_rank={s['spoof_rank']}, "
        f"||L||_F={s['frobenius_residual']:.3e}, exact={s['exact_identity_verified']}"
    )
    c = data["depth_collapse_demo"]
    print(
        f"=== 5. Depth-Collapse Witness (RNS-CKKS b={c['b']}, q={c['q']}, M={c['M']} > M*=3) ===\n"
        f"  reproduces_I_4={c['reproduces_identity']}, composed_Z_rank={c['composed_z_rank']}"
    )


def compute_empirical_quantization_error(Y: np.ndarray, b: int) -> tuple[float, np.ndarray]:
    """Quantize `Y` at fixed-point scale `2^(-b)` and return `(||Y - Z_quant||_F, Z_int)`."""
    if b < 0:
        raise ValueError("Scale exponent b must be non-negative.")
    scale = float(2 ** b)
    if Y.size > 0:
        max_abs = float(np.max(np.abs(Y)))
        if max_abs * scale >= float(2 ** 62):
            raise OverflowError(
                f"Quantized magnitude {max_abs * scale:.3e} >= 2^62 would overflow int64 for b={b}."
            )
    Z_int = np.round(Y * scale).astype(np.int64)
    Z_quant = Z_int.astype(np.float64) / scale
    eps_quant = float(np.linalg.norm(Y - Z_quant, ord="fro"))
    return eps_quant, Z_int


def _svd_summary(Y: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    sigma = np.linalg.svd(Y, full_matrices=False, compute_uv=False)
    frob_norm = float(np.linalg.norm(Y, ord="fro"))
    sigma_max = float(sigma[0])
    k = int(sigma.size)
    mid_idx = max(0, (k // 2) - 1) if k % 2 == 0 else k // 2
    sigma_mid = float(sigma[mid_idx])
    sigma_median = float(np.median(sigma))
    sigma_min = float(sigma[-1])
    tol = max(Y.shape) * np.finfo(np.float64).eps * sigma_max
    numerical_rank = int(np.sum(sigma > tol))
    stable_rank = float((frob_norm ** 2) / (sigma_max ** 2)) if sigma_max > 0 else 0.0
    return sigma, {
        "rows": int(Y.shape[0]),
        "cols": int(Y.shape[1]),
        "min_dim": k,
        "frob_norm": frob_norm,
        "sigma_1": sigma_max,
        "sigma_mid_idx": mid_idx + 1,
        "sigma_mid": sigma_mid,
        "sigma_median": sigma_median,
        "sigma_min": sigma_min,
        "numerical_rank": numerical_rank,
        "stable_rank": stable_rank,
    }


def check_low_rank_surrogate(
    Y: np.ndarray,
    rank_r: int,
    p: int,
    b: int,
    q: int,
    eps: float | None = None,
    _svd: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Construct optimal Eckart-Young rank-R surrogate Y_R and compare against heuristic formula estimate."""
    if _svd is None:
        U, s, Vt = np.linalg.svd(Y, full_matrices=False)
    else:
        U, s, Vt = _svd
    min_dim = int(s.size)
    if rank_r < 0 or rank_r > min_dim:
        raise ValueError(f"Require 0 <= rank_r <= min(m, n)={min_dim}, got {rank_r}.")

    eps_quant, _ = compute_empirical_quantization_error(Y, b)
    eps_eff = float(eps) if eps is not None else max(1.05 * eps_quant, 1e-12)

    if rank_r == 0:
        Y_R = np.zeros_like(Y, dtype=np.float64)
    else:
        Y_R = (U[:, :rank_r] * s[:rank_r]) @ Vt[:rank_r, :]

    eckart_young_residual = float(np.linalg.norm(Y - Y_R, ord="fro"))
    scale = float(2 ** b)
    if Y_R.size > 0 and float(np.max(np.abs(Y_R))) * scale >= float(2 ** 62):
        raise OverflowError(f"Surrogate quantized magnitude overflows int64 at b={b}.")
    Z_R_quant = np.round(Y_R * scale).astype(np.int64).astype(np.float64) / scale
    quantized_surrogate_residual = float(np.linalg.norm(Y - Z_R_quant, ord="fro"))

    audit = _audit_single_layer_with_sv(
        sigma=s,
        p=p,
        b=b,
        q=q,
        eps=eps_eff,
        label=f"surrogate-R{rank_r}",
        eps_source="custom" if eps is not None else "1.05*eps_quant",
        eps_quant=eps_quant,
    )
    r_min = int(audit["certified_int_rank"])
    return {
        "surrogate_rank": int(rank_r),
        "min_dim": min_dim,
        "p": int(p),
        "b": int(b),
        "q": int(q),
        "eps": eps_eff,
        "eps_quant": eps_quant,
        "beta_1": float(audit["beta_1"]),
        "best_subspace_dim": int(audit["best_subspace_dim"]),
        "certified_r_min": r_min,
        "retained_ratio_of_min_dim": float(audit["retained_ratio_of_min_dim"]),
        "certified_rejected": bool(rank_r < r_min),
        "eckart_young_residual": eckart_young_residual,
        "quantized_surrogate_residual": quantized_surrogate_residual,
        "passes_unmodular_check": bool(quantized_surrogate_residual <= eps_eff),
    }


def _audit_single_layer_with_sv(
    sigma: np.ndarray,
    p: int,
    b: int,
    q: int,
    eps: float,
    label: str,
    eps_source: str,
    eps_quant: float,
) -> dict[str, Any]:
    raw = audit_svd_profile(sigma, p=p, b=b, q=q, eps=eps)
    best_d = int(raw["best_subspace_dim"])
    raw_int = int(raw["certified_int_rank"])
    capped_int = min(best_d, raw_int) if best_d > 0 else 0
    return {
        "label": label,
        "p": p,
        "b": b,
        "q": q,
        "eps_source": eps_source,
        "eps": eps,
        "eps_quant": eps_quant,
        "beta_1": raw["beta_1"],
        "best_subspace_dim": best_d,
        "raw_certified_floor": raw["certified_floor"],
        "raw_certified_int_rank": raw_int,
        "certified_int_rank": capped_int,
        "retained_ratio_of_min_dim": (capped_int / int(sigma.size)) if sigma.size > 0 else 0.0,
        "exceeds_subspace_dim": (best_d > 0 and raw_int > best_d),
    }


def audit_real_layer(
    loaded: LoadedTensor,
    presets: bool = True,
    p: int = 2,
    b: int = 16,
    q: int = 64,
    eps: float | None = None,
    max_depth: int = 7,
) -> dict[str, Any]:
    """Run SVD spectrum, empirical quantization, depth-M horizon, and spoofing audit
    on a real `.safetensors` 2D weight matrix."""
    Y = loaded.matrix
    sigma, svd_stats = _svd_summary(Y)
    min_dim = int(sigma.size)
    frob_norm = float(svd_stats["frob_norm"])

    if presets:
        preset_configs = [
            ("MPC-uint64-q64-b16", 2, 16, 64),
            ("RNS-CKKS-q120-b40", 2, 40, 120),
            ("RNS-CKKS-q180-b40", 2, 40, 180),
            ("RNS-CKKS-q240-b40", 2, 40, 240),
            ("ZKML-Ring-q32-b8", 2, 8, 32),
            ("ZKML-Ring-q32-b12", 2, 12, 32),
            ("ZKML-Ring-q32-b16", 2, 16, 32),
        ]
    else:
        preset_configs = [(f"Custom-p{p}-q{q}-b{b}", p, b, q)]

    single_layer_rows: list[dict[str, Any]] = []
    depth_rows: list[dict[str, Any]] = []
    quant_summary: dict[int, float] = {}

    for label, p_val, b_val, q_val in preset_configs:
        if b_val not in quant_summary:
            eq, _ = compute_empirical_quantization_error(Y, b_val)
            quant_summary[b_val] = eq
        eps_quant = quant_summary[b_val]

        if eps is not None and not presets:
            eps_candidates = [("custom", float(eps))]
        else:
            eps_quant_safe = max(1.05 * eps_quant, 1e-12)
            eps_candidates = [
                ("1.05*eps_quant", eps_quant_safe),
                ("1e-2", 1e-2),
                ("1e-1", 1e-1),
            ]
        for eps_src, eps_val in eps_candidates:
            single_layer_rows.append(
                _audit_single_layer_with_sv(
                    sigma=sigma,
                    p=p_val,
                    b=b_val,
                    q=q_val,
                    eps=eps_val,
                    label=label,
                    eps_source=eps_src,
                    eps_quant=eps_quant,
                )
            )

        # Depth-M sweep across M = 1..max_depth on normalized unit-spectral-scale or raw Y
        # Using normalized per-layer Frobenius norm and matching composed norm upper bound prod(||Y_k||_F)
        # (and also reporting unit-normalized layer norm sqrt(min_dim) for direct comparison with M* horizon)
        eps_depth = float(eps) if (eps is not None and not presets) else 1e-4
        for M in range(1, max_depth + 1):
            res_unit = certified_rank_floor_depth_m(
                d=min_dim,
                layer_norms=[math.sqrt(min_dim)] * M,
                layer_eps=[eps_depth] * M,
                p=p_val,
                b=b_val,
                q=q_val,
                mode="sequential",
                composed_norm_y=math.sqrt(min_dim),
            )
            res_real_eps = certified_rank_floor_depth_m(
                d=min_dim,
                layer_norms=[frob_norm] * M,
                layer_eps=[max(eps_quant, 1e-12)] * M,
                p=p_val,
                b=b_val,
                q=q_val,
                mode="sequential",
                composed_norm_y=frob_norm,
            )
            depth_rows.append(
                {
                    "label": label,
                    "p": p_val,
                    "b": b_val,
                    "q": q_val,
                    "M": M,
                    "critical_depth_M_star": res_unit.critical_depth_M_star,
                    "q_eff": res_unit.q_eff,
                    "sound": res_unit.sound,
                    "beta_M": res_unit.beta_M,
                    "eps_quant": eps_quant,
                    "unit_norm_certified_floor": min(min_dim, res_unit.certified_int_floor)
                    if res_unit.sound
                    else 0,
                    "real_norm_composed_eps": res_real_eps.composed_eps,
                    "real_norm_certified_floor": min(min_dim, res_real_eps.certified_int_floor)
                    if res_real_eps.sound
                    else 0,
                }
            )

    # Empirical constructive spoofing verification on an 8x8 principal sub-block of quantized Y
    block_d = min(8, Y.shape[0], Y.shape[1])
    spoof_b0 = 12
    _, Z_int_full = compute_empirical_quantization_error(Y[:block_d, :block_d], spoof_b0)
    Z_block = Z_int_full.tolist()
    spoof_check = generate_underconstrained_scale_spoof(
        Y_int=Z_block, b0=spoof_b0, p=2, q=8, eps=1e-2
    )["summary"]
    ckks_collapse = generate_depth_collapse_spoof(d=block_d, p=2, b=40, q=120, M=4)
    mpc_collapse = generate_depth_collapse_spoof(d=block_d, p=2, b=16, q=64, M=5)

    return {
        "tensor": {
            "name": loaded.name,
            "dtype": loaded.dtype,
            "shape": list(loaded.shape),
            "nbytes": len(loaded.raw_bytes),
            "sha256": loaded.sha256,
            "metadata": loaded.metadata,
        },
        "svd": svd_stats,
        "quantization_errors": {str(k): v for k, v in sorted(quant_summary.items())},
        "single_layer_audits": single_layer_rows,
        "depth_horizon_audits": depth_rows,
        "empirical_spoof_verification": {
            "block_dim": block_d,
            "underconstrained_scale_spoof": spoof_check,
            "rns_ckks_depth4_collapse": ckks_collapse,
            "mpc_uint64_depth5_collapse": mpc_collapse,
        },
    }


def print_real_layer_report(report: dict[str, Any]) -> None:
    t = report["tensor"]
    s = report["svd"]
    print(f"=== Safetensors Layer Audit: {t['name']} ===")
    print(
        f"  shape={tuple(t['shape'])}, dtype={t['dtype']}, bytes={t['nbytes']}, "
        f"sha256={t['sha256']}"
    )
    print(
        f"  ||Y||_F={s['frob_norm']:.6f}, sigma_1={s['sigma_1']:.6f}, "
        f"sigma_{s['sigma_mid_idx']}={s['sigma_mid']:.6f}, sigma_median={s['sigma_median']:.6f}, "
        f"sigma_min={s['sigma_min']:.6f}"
    )
    print(f"  numerical_rank={s['numerical_rank']}, stable_rank={s['stable_rank']:.2f}")

    print("\n--- Empirical Quantization Error ||Y - 2^{-b} round(2^b Y)||_F ---")
    for b_str, eq in report["quantization_errors"].items():
        print(f"  b={int(b_str):2d}: eps_quant={eq:.6e}")

    print("\n--- Single-Layer Heuristic Spectral Formula Estimates (q=rescaled, p^(b+q) encoded) ---")
    print(
        f"{'preset':<22} {'b':>3} {'q':>4} {'eps_src':<15} {'eps':>10} "
        f"{'beta_1':>7} {'d*':>5} {'r_est':>6} {'ratio':>7}"
    )
    for r in report["single_layer_audits"]:
        print(
            f"{r['label']:<22} {r['b']:3d} {r['q']:4d} {r['eps_source']:<15} "
            f"{r['eps']:10.3e} {r['beta_1']:7.4f} {r['best_subspace_dim']:5d} "
            f"{r['certified_int_rank']:6d} {r['retained_ratio_of_min_dim']:7.4f}"
        )

    print("\n--- Depth-M Heuristic Formula Horizon (idealized Yinv assumption, M*=floor(q/b) for b>0) ---")
    print(
        f"{'preset':<22} {'M':>2} {'M*':>3} {'q_eff':>6} {'cond':>6} "
        f"{'beta_M':>7} {'r_unit':>7} {'r_real':>7} {'eps_tilde':>11}"
    )
    for r in report["depth_horizon_audits"]:
        print(
            f"{r['label']:<22} {r['M']:2d} {str(r['critical_depth_M_star']):>3} "
            f"{r['q_eff']:6d} {str(r['sound']):>6} {r['beta_M']:7.4f} "
            f"{r['unit_norm_certified_floor']:7d} {r['real_norm_certified_floor']:7d} "
            f"{r['real_norm_composed_eps']:11.3e}"
        )

    sp = report["empirical_spoof_verification"]
    u = sp["underconstrained_scale_spoof"]
    c1 = sp["rns_ckks_depth4_collapse"]
    c2 = sp["mpc_uint64_depth5_collapse"]
    print(
        f"\n--- Constructive Spoofing Verification on {sp['block_dim']}x{sp['block_dim']} Quantized Block ---\n"
        f"  scale-spoof (b0={u['b0']} -> spoof_b={u['spoof_b']}, q={u['q']}, eps={u['eps']}): "
        f"target_rank={u['target_rank']}, spoof_rank={u['spoof_rank']}, "
        f"||L||_F={u['frobenius_residual']:.3e}, exact={u['exact_identity_verified']}\n"
        f"  RNS-CKKS collapse (b=40, q=120, M=4): reproduces_I={c1['reproduces_identity']}, "
        f"composed_Z_rank={c1['composed_z_rank']}\n"
        f"  MPC uint64 collapse (b=16, q=64, M=5): reproduces_I={c2['reproduces_identity']}, "
        f"composed_Z_rank={c2['composed_z_rank']}"
    )


def _write_benchmark_markdown(results: dict[str, Any], out_md_path: Path) -> None:
    layers = results["layers"]
    lines: list[str] = [
        "# Empirical `.safetensors` Audit: 10-Layer Open-Weight Benchmark Sweep",
        "",
        "Generated automatically by `python/rankguard_cli.py --benchmark-sweep` (pure NumPy + Python stdlib HTTP `Range`, zero `torch`).",
        "",
        "> **Methodological Note (Spectral Estimates & Exponent Convention):** In Sections 3–4 below, `q` denotes the **rescaled wraparound exponent** in `Y = p^(-b) Z_int + p^q G_int + L` (clearing `p^(-b)` yields encoded-integer congruence modulo `p^(b + q)`, e.g., `b = 8, q = 32` corresponds to a 40-bit encoded integer modulus at `p = 2`). Because Lean's `certified_rank_floor_rectangular` applies to square **coordinate submatrices** (row/column selection preserves entrywise integrality, whereas general orthogonal SVD projections do not), the SVD-prefix numbers reported here are **model-assisted spectral estimates** evaluating the `certifiedRankFloor` formula rather than formal rank certifications.",
        "",
        "## 1. Provenance & Cryptographic Integrity",
        "",
        "| ID | Model | Tensor Key | Category | Shape | $\\min(m,n)$ | Raw Bytes | Raw SHA-256 |",
        "| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- |",
    ]
    for rec in layers:
        m, n = rec["shape"]
        lines.append(
            f"| `{rec['layer_id']}` | `{rec['repo']}` | `{rec['tensor_name']}` | {rec['category']} "
            f"| `({m}, {n})` | `{rec['svd']['min_dim']}` | `{rec['nbytes']:,}` | `{rec['sha256']}` |"
        )

    lines.extend([
        "",
        "## 2. Singular-Value Spectrum & Empirical Quantization Drift $\\varepsilon_{\\mathrm{quant}}(b)$",
        "",
        "| ID | $\\Vert Y \\Vert_F$ | $\\sigma_1$ | $\\sigma_{r/2}$ | $\\sigma_r$ | Stable Rank | $\\varepsilon(8)$ | $\\varepsilon(12)$ | $\\varepsilon(16)$ | $\\varepsilon(24)$ | $\\varepsilon(40)$ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for rec in layers:
        s = rec["svd"]
        qe = rec["quantization_errors"]
        lines.append(
            f"| `{rec['layer_id']}` | `{s['frob_norm']:.4f}` | `{s['sigma_1']:.4f}` | `{s['sigma_mid']:.4f}` "
            f"| `{s['sigma_min']:.2e}` | `{s['stable_rank']:.2f}` "
            f"| `{qe['8']:.3e}` | `{qe['12']:.3e}` | `{qe['16']:.3e}` | `{qe['24']:.3e}` | `{qe['40']:.3e}` |"
        )

    lines.extend([
        "",
        "## 3. Rescaled $q = 32$ ($p=2$, Encoded $2^{b+32}$): Goldilocks Estimate $b^*$ vs. $q = 64$ & $b = 40$ Estimates",
        "",
        "| ID | $r$ | $b^*$ ($q=32$) | Est. $r_{\\min}^{\\mathrm{est}}$ (`q=32`) | % of $r$ | Est. (`q=64,b=16`, $2^{80}$) | Est. (`q=120,b=40`) | Est. (`q=180,b=40`) | Est. (`q=240,b=40`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for rec in layers:
        g = rec["goldilocks_q32"]
        r_dim = rec["svd"]["min_dim"]
        mpc = rec["mpc_uint64"]["certified_int_rank"]
        c120 = rec["rns_ckks"]["120"]["certified_int_rank"]
        c180 = rec["rns_ckks"]["180"]["certified_int_rank"]
        c240 = rec["rns_ckks"]["240"]["certified_int_rank"]
        lines.append(
            f"| `{rec['layer_id']}` | `{r_dim}` | **{g['b_star']}** | **{g['r_min_star']}** ({g['pct_star']:.1f}%) "
            f"| {g['pct_star']:.1f}% | **{mpc}** ({100.0*mpc/r_dim:.1f}%) "
            f"| {c120} ({100.0*c120/r_dim:.1f}%) | {c180} ({100.0*c180/r_dim:.1f}%) | {c240} ({100.0*c240/r_dim:.1f}%) |"
        )

    lines.extend([
        "",
        "### Detailed Rescaled $q=32$ Heuristic Scale Sweep Across $b \\in \\{8, 10, 12, 14, 16, 20, 24\\}$",
        "",
        "| ID | `b=8` | `b=10` | `b=12` | `b=14` | `b=16` | `b=20` | `b=24` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for rec in layers:
        by_b = {row["b"]: row["certified_int_rank"] for row in rec["zkml_q32_sweep"]}
        b_star = rec["goldilocks_q32"]["b_star"]
        cells = []
        for b_val in (8, 10, 12, 14, 16, 20, 24):
            val = by_b[b_val]
            cells.append(f"**{val}**" if b_val == b_star else f"{val}")
        lines.append(f"| `{rec['layer_id']}` | " + " | ".join(cells) + " |")

    lines.extend([
        "",
        "## 4. Heuristic Low-Rank Eckart-Young Surrogate Comparison",
        "",
        "| Layer | Config `(b, q)` | Surrogate Rank $R$ | Est. $r_{\\min}^{\\mathrm{est}}$ | $\\Vert Y - Y_R \\Vert_F$ | $\\varepsilon = 1.05\\varepsilon_{\\mathrm{quant}}$ | Below Formula Est. ($R < r_{\\min}^{\\mathrm{est}}$)? |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for srow in results["surrogate_highlights"]:
        lines.append(
            f"| `{srow['layer_id']}` | `({srow['b']}, {srow['q']})` | `{srow['surrogate_rank']}` "
            f"| `{srow['certified_r_min']}` | `{srow['eckart_young_residual']:.3e}` | `{srow['eps']:.3e}` "
            f"| **{'YES (Below est.)' if srow['certified_rejected'] else 'NO (Above est.)'}** |"
        )

    out_md_path.parent.mkdir(parents=True, exist_ok=True)
    out_md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_benchmark_sweep(
    out_json_path: str | Path | None = None,
    out_md_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run the 10-layer open-weight safetensors sweep across Qwen2.5-0.5B and SmolLM2."""
    from fetch_open_weight_layer import fetch_benchmark_layers

    root = Path(__file__).resolve().parents[1]
    json_dest = Path(out_json_path) if out_json_path is not None else (root / "docs" / "benchmark_results.json")
    md_dest = Path(out_md_path) if out_md_path is not None else (root / "docs" / "empirical_safetensors_audit.md")

    manifest_records = fetch_benchmark_layers(out_dir=root / ".cache" / "rankguard")
    b_quant_grid = (8, 10, 12, 14, 16, 20, 24, 40)
    b_zkml_grid = (8, 10, 12, 14, 16, 20, 24)
    ckks_q_grid = (120, 180, 240)

    layer_results: list[dict[str, Any]] = []
    surrogate_highlights: list[dict[str, Any]] = []

    for mrec in manifest_records:
        loaded = load_safetensors_matrix(mrec["path"], tensor_name=mrec["tensor_name"])
        Y = loaded.matrix
        U, sigma, Vt = np.linalg.svd(Y, full_matrices=False)
        min_dim = int(sigma.size)
        frob_norm = float(np.linalg.norm(Y, ord="fro"))
        sigma_max = float(sigma[0])
        mid_idx = max(0, (min_dim // 2) - 1) if min_dim % 2 == 0 else min_dim // 2
        sigma_mid = float(sigma[mid_idx])
        sigma_median = float(np.median(sigma))
        sigma_min = float(sigma[-1])
        tol = max(Y.shape) * np.finfo(np.float64).eps * sigma_max
        numerical_rank = int(np.sum(sigma > tol))
        stable_rank = float((frob_norm ** 2) / (sigma_max ** 2)) if sigma_max > 0 else 0.0

        svd_stats = {
            "rows": int(Y.shape[0]),
            "cols": int(Y.shape[1]),
            "min_dim": min_dim,
            "frob_norm": frob_norm,
            "sigma_1": sigma_max,
            "sigma_mid_idx": mid_idx + 1,
            "sigma_mid": sigma_mid,
            "sigma_median": sigma_median,
            "sigma_min": sigma_min,
            "numerical_rank": numerical_rank,
            "stable_rank": stable_rank,
        }

        quant_errors: dict[str, float] = {}
        for b_val in b_quant_grid:
            eq, _ = compute_empirical_quantization_error(Y, b_val)
            quant_errors[str(b_val)] = eq

        zkml_sweep: list[dict[str, Any]] = []
        best_zkml: dict[str, Any] | None = None
        for b_val in b_zkml_grid:
            eq = quant_errors[str(b_val)]
            eps_val = max(1.05 * eq, 1e-12)
            row = _audit_single_layer_with_sv(
                sigma=sigma,
                p=2,
                b=b_val,
                q=32,
                eps=eps_val,
                label=f"ZKML-Ring-q32-b{b_val}",
                eps_source="1.05*eps_quant",
                eps_quant=eq,
            )
            row["pct_of_min_dim"] = 100.0 * row["certified_int_rank"] / min_dim
            zkml_sweep.append(row)
            if best_zkml is None or row["certified_int_rank"] > best_zkml["certified_int_rank"]:
                best_zkml = row

        assert best_zkml is not None
        b_star = int(best_zkml["b"])
        goldilocks = {
            "q": 32,
            "b_star": b_star,
            "r_min_star": int(best_zkml["certified_int_rank"]),
            "d_star": int(best_zkml["best_subspace_dim"]),
            "pct_star": float(best_zkml["pct_of_min_dim"]),
            "eps_star": float(best_zkml["eps"]),
        }

        eq16 = quant_errors["16"]
        mpc_audit = _audit_single_layer_with_sv(
            sigma=sigma,
            p=2,
            b=16,
            q=64,
            eps=max(1.05 * eq16, 1e-12),
            label="MPC-uint64-q64-b16",
            eps_source="1.05*eps_quant",
            eps_quant=eq16,
        )
        mpc_audit["pct_of_min_dim"] = 100.0 * mpc_audit["certified_int_rank"] / min_dim

        eq40 = quant_errors["40"]
        rns_ckks: dict[str, Any] = {}
        for q_ckks in ckks_q_grid:
            ckks_row = _audit_single_layer_with_sv(
                sigma=sigma,
                p=2,
                b=40,
                q=q_ckks,
                eps=max(1.05 * eq40, 1e-12),
                label=f"RNS-CKKS-q{q_ckks}-b40",
                eps_source="1.05*eps_quant",
                eps_quant=eq40,
            )
            ckks_row["pct_of_min_dim"] = 100.0 * ckks_row["certified_int_rank"] / min_dim
            rns_ckks[str(q_ckks)] = ckks_row

        half_r = min_dim // 2
        surr_goldilocks = check_low_rank_surrogate(
            Y, rank_r=half_r, p=2, b=b_star, q=32, _svd=(U, sigma, Vt)
        )
        surr_mpc = check_low_rank_surrogate(
            Y, rank_r=half_r, p=2, b=16, q=64, _svd=(U, sigma, Vt)
        )
        surrogate_checks: dict[str, Any] = {
            f"half_rank_{half_r}_goldilocks": surr_goldilocks,
            f"half_rank_{half_r}_mpc": surr_mpc,
        }
        surrogate_highlights.append({"layer_id": mrec["layer_id"], **surr_goldilocks})

        if mrec["layer_id"] in ("qwen_L0_q_proj", "qwen_L0_o_proj"):
            s256_gold = check_low_rank_surrogate(
                Y, rank_r=256, p=2, b=b_star, q=32, _svd=(U, sigma, Vt)
            )
            s256_mpc = check_low_rank_surrogate(
                Y, rank_r=256, p=2, b=16, q=64, _svd=(U, sigma, Vt)
            )
            surrogate_checks["rank_256_goldilocks"] = s256_gold
            surrogate_checks["rank_256_mpc"] = s256_mpc
            surrogate_highlights.append({"layer_id": mrec["layer_id"], **s256_gold})
            surrogate_highlights.append({"layer_id": mrec["layer_id"], **s256_mpc})

        if mrec["layer_id"] == "qwen_L0_o_proj":
            s64_b8 = check_low_rank_surrogate(
                Y, rank_r=64, p=2, b=8, q=32, _svd=(U, sigma, Vt)
            )
            s64_b16 = check_low_rank_surrogate(
                Y, rank_r=64, p=2, b=16, q=32, _svd=(U, sigma, Vt)
            )
            surrogate_checks["rank_64_b8_q32"] = s64_b8
            surrogate_checks["rank_64_b16_q32"] = s64_b16
            surrogate_highlights.append({"layer_id": mrec["layer_id"], **s64_b8})
            surrogate_highlights.append({"layer_id": mrec["layer_id"], **s64_b16})

        layer_results.append({
            "layer_id": mrec["layer_id"],
            "category": mrec["category"],
            "repo": mrec["repo"],
            "tensor_name": loaded.name,
            "dtype": loaded.dtype,
            "shape": list(loaded.shape),
            "nbytes": len(loaded.raw_bytes),
            "sha256": loaded.sha256,
            "svd": svd_stats,
            "quantization_errors": quant_errors,
            "zkml_q32_sweep": zkml_sweep,
            "goldilocks_q32": goldilocks,
            "mpc_uint64": mpc_audit,
            "rns_ckks": rns_ckks,
            "surrogate_checks": surrogate_checks,
        })

    results = {
        "schema_version": "1.0",
        "num_layers": len(layer_results),
        "b_quant_grid": list(b_quant_grid),
        "b_zkml_grid": list(b_zkml_grid),
        "ckks_q_grid": list(ckks_q_grid),
        "layers": layer_results,
        "surrogate_highlights": surrogate_highlights,
    }
    json_dest.parent.mkdir(parents=True, exist_ok=True)
    json_dest.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    _write_benchmark_markdown(results, md_dest)
    return results


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RankGuard parameter auditor & spoof generator")
    parser.add_argument("--demo-table", action="store_true", help="Print benchmark tables")
    parser.add_argument("--audit", action="store_true", help="Audit a single parameter set")
    parser.add_argument("--spoof", action="store_true", help="Generate rank-1 spoof on I_d")
    parser.add_argument("--safetensors", type=str, default=None, help="Path to .safetensors file")
    parser.add_argument("--tensor", type=str, default=None, help="Tensor name in .safetensors file")
    parser.add_argument("--list-tensors", action="store_true", help="List 2D tensors in .safetensors")
    parser.add_argument("--fetch-hf-layer", action="store_true", help="Fetch default Qwen2.5-0.5B layers via HTTP Range")
    parser.add_argument("--benchmark-sweep", action="store_true", help="Run 10-layer open-weight safetensors sweep")
    parser.add_argument("--check-surrogate-rank", type=int, default=None, help="Check Eckart-Young rank-R surrogate rejection")
    parser.add_argument("--preset", choices=["none", "all"], default="none", help="Preset sweep for --safetensors")
    parser.add_argument("--d", type=int, default=768, help="Matrix dimension d")
    parser.add_argument("--p", "--prime", dest="p", type=int, default=2, help="Prime modulus base p")
    parser.add_argument("--b", "--scale-bits", dest="b", type=int, default=16, help="Scale exponent b")
    parser.add_argument("--q", "--modulus-bits", dest="q", type=int, default=64, help="Modulus exponent q")
    parser.add_argument("--M", "--max-depth", dest="M", type=int, default=1, help="Composition depth M")
    parser.add_argument("--eps", type=float, default=None, help="Frobenius drift budget")
    parser.add_argument("--mode", choices=["sequential", "kronecker"], default="sequential")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args(argv)

    if args.fetch_hf_layer:
        from fetch_open_weight_layer import fetch_default_qwen_layers
        fetched = fetch_default_qwen_layers()
        print(json.dumps(fetched, indent=2))
        return 0

    if args.benchmark_sweep:
        sweep = run_benchmark_sweep()
        if args.json:
            print(json.dumps(sweep, indent=2))
        else:
            print(f"Completed 10-layer sweep ({sweep['num_layers']} layers). Goldilocks summary:")
            for rec in sweep["layers"]:
                g = rec["goldilocks_q32"]
                print(
                    f"  {rec['layer_id']:<18} shape={tuple(rec['shape'])} min_dim={rec['svd']['min_dim']:4d} "
                    f"b*={g['b_star']:2d} r_min*={g['r_min_star']:4d} ({g['pct_star']:5.1f}%)"
                )
        return 0

    if args.safetensors is not None:
        if args.list_tensors:
            listing = list_safetensors_tensors(args.safetensors)
            if args.json:
                print(json.dumps(listing, indent=2))
            else:
                for row in listing:
                    print(
                        f"{row['name']}  shape={tuple(row['shape'])}  "
                        f"dtype={row['dtype']}  bytes={row['nbytes']}  2d={row['is_2d']}"
                    )
            return 0
        loaded = load_safetensors_matrix(args.safetensors, tensor_name=args.tensor)
        if args.check_surrogate_rank is not None:
            res = check_low_rank_surrogate(
                loaded.matrix,
                rank_r=args.check_surrogate_rank,
                p=args.p,
                b=args.b,
                q=args.q,
                eps=args.eps,
            )
            res["tensor"] = loaded.name
            res["shape"] = list(loaded.shape)
            res["sha256"] = loaded.sha256
            if args.json:
                print(json.dumps(res, indent=2))
            else:
                status = "REJECTED (R < r_min)" if res["certified_rejected"] else "NOT REJECTED (R >= r_min)"
                print(
                    f"{loaded.name} shape={loaded.shape}: rank-{res['surrogate_rank']} surrogate -> {status} "
                    f"[r_min={res['certified_r_min']}/{res['min_dim']}, d*={res['best_subspace_dim']}, "
                    f"||Y-Y_R||_F={res['eckart_young_residual']:.3e}, eps={res['eps']:.3e}]"
                )
            return 0
        max_depth = args.M if args.M > 1 else 7
        report = audit_real_layer(
            loaded,
            presets=(args.preset == "all"),
            p=args.p,
            b=args.b,
            q=args.q,
            eps=args.eps,
            max_depth=max_depth,
        )
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print_real_layer_report(report)
        return 0

    eps_val = 1e-3 if args.eps is None else args.eps

    if args.demo_table:
        data = build_demo_tables()
        if args.json:
            print(json.dumps(data, indent=2))
        else:
            print_demo_tables(data)
        return 0

    if args.spoof:
        ident = [[1 if i == j else 0 for j in range(args.d)] for i in range(args.d)]
        res = generate_underconstrained_scale_spoof(ident, b0=0, p=args.p, q=args.q, eps=eps_val)
        print(json.dumps(res["summary"], indent=2))
        return 0

    if args.audit:
        res = certified_rank_floor_depth_m(
            d=args.d,
            layer_norms=[math.sqrt(args.d)] * args.M,
            layer_eps=[eps_val] * args.M,
            p=args.p,
            b=args.b,
            q=args.q,
            mode=args.mode,
            composed_norm_y=math.sqrt(args.d) if args.mode == "sequential" else None,
        )
        print(json.dumps(asdict(res), indent=2))
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
