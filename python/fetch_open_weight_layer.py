#!/usr/bin/env python3
"""Deterministic HTTP Range fetcher for individual `.safetensors` open-weight layers.

Retrieves only the 8-byte header length, UTF-8 JSON header, and target tensor byte slices
via HTTP `Range` requests while preserving `Range` across Hugging Face CDN redirects.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
from typing import Sequence
import urllib.error
import urllib.parse
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rankguard_cli import _SAFETENSORS_DTYPES, write_safetensors  # noqa: E402


DEFAULT_REPO = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_URL = "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/main/model.safetensors"
SMOLLM2_360M_REPO = "HuggingFaceTB/SmolLM2-360M-Instruct"
SMOLLM2_360M_URL = "https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct/resolve/main/model.safetensors"
SMOLLM2_135M_REPO = "HuggingFaceTB/SmolLM2-135M-Instruct"
SMOLLM2_135M_URL = "https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/main/model.safetensors"

DEFAULT_QWEN_TENSORS = (
    ("model.layers.0.self_attn.q_proj.weight", "qwen2_5_0_5b_L0_q_proj.safetensors"),
    ("model.layers.0.self_attn.o_proj.weight", "qwen2_5_0_5b_L0_o_proj.safetensors"),
)

QWEN_BENCHMARK_ENTRIES = (
    {
        "layer_id": "qwen_L0_q_proj",
        "category": "Early Square Attn (Q)",
        "repo": DEFAULT_REPO,
        "url": DEFAULT_URL,
        "tensor_name": "model.layers.0.self_attn.q_proj.weight",
        "filename": "qwen2_5_0_5b_L0_q_proj.safetensors",
    },
    {
        "layer_id": "qwen_L0_o_proj",
        "category": "Early Square Attn (O)",
        "repo": DEFAULT_REPO,
        "url": DEFAULT_URL,
        "tensor_name": "model.layers.0.self_attn.o_proj.weight",
        "filename": "qwen2_5_0_5b_L0_o_proj.safetensors",
    },
    {
        "layer_id": "qwen_L0_k_proj",
        "category": "Rectangular GQA (K)",
        "repo": DEFAULT_REPO,
        "url": DEFAULT_URL,
        "tensor_name": "model.layers.0.self_attn.k_proj.weight",
        "filename": "qwen2_5_0_5b_L0_k_proj.safetensors",
    },
    {
        "layer_id": "qwen_L0_v_proj",
        "category": "Rectangular GQA (V)",
        "repo": DEFAULT_REPO,
        "url": DEFAULT_URL,
        "tensor_name": "model.layers.0.self_attn.v_proj.weight",
        "filename": "qwen2_5_0_5b_L0_v_proj.safetensors",
    },
    {
        "layer_id": "qwen_L0_mlp_up",
        "category": "Rectangular SwiGLU (Up)",
        "repo": DEFAULT_REPO,
        "url": DEFAULT_URL,
        "tensor_name": "model.layers.0.mlp.up_proj.weight",
        "filename": "qwen2_5_0_5b_L0_mlp_up_proj.safetensors",
    },
    {
        "layer_id": "qwen_L0_mlp_down",
        "category": "Rectangular SwiGLU (Down)",
        "repo": DEFAULT_REPO,
        "url": DEFAULT_URL,
        "tensor_name": "model.layers.0.mlp.down_proj.weight",
        "filename": "qwen2_5_0_5b_L0_mlp_down_proj.safetensors",
    },
    {
        "layer_id": "qwen_L12_q_proj",
        "category": "Mid-Depth Attn (L12 Q)",
        "repo": DEFAULT_REPO,
        "url": DEFAULT_URL,
        "tensor_name": "model.layers.12.self_attn.q_proj.weight",
        "filename": "qwen2_5_0_5b_L12_q_proj.safetensors",
    },
    {
        "layer_id": "qwen_L23_q_proj",
        "category": "Late-Depth Attn (L23 Q)",
        "repo": DEFAULT_REPO,
        "url": DEFAULT_URL,
        "tensor_name": "model.layers.23.self_attn.q_proj.weight",
        "filename": "qwen2_5_0_5b_L23_q_proj.safetensors",
    },
)

SMOLLM2_BENCHMARK_ENTRIES = (
    {
        "layer_id": "smollm2_L0_q_proj",
        "category": "SmolLM2 Square Attn (Q)",
        "tensor_name": "model.layers.0.self_attn.q_proj.weight",
        "filename": "smollm2_L0_q_proj.safetensors",
    },
    {
        "layer_id": "smollm2_L0_k_proj",
        "category": "SmolLM2 Rectangular GQA (K)",
        "tensor_name": "model.layers.0.self_attn.k_proj.weight",
        "filename": "smollm2_L0_k_proj.safetensors",
    },
)

BENCHMARK_MANIFEST = QWEN_BENCHMARK_ENTRIES + tuple(
    {**entry, "repo": SMOLLM2_360M_REPO, "url": SMOLLM2_360M_URL, "fallback_repo": SMOLLM2_135M_REPO, "fallback_url": SMOLLM2_135M_URL}
    for entry in SMOLLM2_BENCHMARK_ENTRIES
)


class _KeepRangeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Redirect handler that preserves `Range` and `User-Agent` across CDN hosts."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None:
            for key in ("Range", "User-Agent"):
                val = req.get_header(key)
                if val is not None:
                    new_req.add_unredirected_header(key, val)
        return new_req


def http_range_get(url: str, start: int, end: int, timeout: float = 60.0) -> tuple[bytes, str]:
    """Perform an HTTP `Range: bytes={start}-{end}` GET (inclusive) preserving headers
    across redirects, verifying HTTP 206 and exact byte count."""
    if start < 0 or end < start:
        raise ValueError(f"Invalid inclusive byte range [{start}, {end}].")
    expected_len = end - start + 1
    opener = urllib.request.build_opener(_KeepRangeRedirectHandler())
    req = urllib.request.Request(
        url,
        headers={
            "Range": f"bytes={start}-{end}",
            "User-Agent": "rankguard/0.1",
        },
    )
    with opener.open(req, timeout=timeout) as resp:
        status = getattr(resp, "status", resp.getcode())
        if status != 206:
            raise RuntimeError(
                f"Expected HTTP 206 Partial Content for Range bytes={start}-{end}, got {status} "
                f"from {resp.geturl()}"
            )
        data = resp.read()
        final_url = resp.geturl()
    if len(data) != expected_len:
        raise RuntimeError(
            f"Expected {expected_len} bytes for Range bytes={start}-{end}, got {len(data)}."
        )
    return data, final_url


def fetch_safetensors_header(url: str) -> tuple[int, dict, str]:
    """Fetch only the 8-byte `<Q` header length and JSON header from a remote `.safetensors`."""
    len_bytes, resolved_url = http_range_get(url, 0, 7)
    (header_len,) = struct.unpack("<Q", len_bytes)
    header_bytes, resolved_url = http_range_get(resolved_url, 8, 8 + header_len - 1)
    header = json.loads(header_bytes.decode("utf-8"))
    return 8 + header_len, header, resolved_url


def fetch_tensor_to_safetensors(
    url: str,
    tensor_name: str,
    out_path: str | Path,
    repo: str = DEFAULT_REPO,
    force: bool = False,
    header_cache: dict[str, tuple[int, dict, str]] | None = None,
) -> dict:
    """Fetch one exact tensor slice from a remote `.safetensors` file and write it locally."""
    dest = Path(out_path)
    if dest.exists() and not force:
        from rankguard_cli import load_safetensors_matrix

        loaded = load_safetensors_matrix(dest, tensor_name=tensor_name)
        return {
            "path": str(dest),
            "repo": loaded.metadata.get("source_repo", repo),
            "tensor_name": loaded.name,
            "dtype": loaded.dtype,
            "shape": list(loaded.shape),
            "nbytes": len(loaded.raw_bytes),
            "sha256": loaded.sha256,
            "cached": True,
        }

    if header_cache is not None and url in header_cache:
        data_base, header, resolved_url = header_cache[url]
    else:
        data_base, header, resolved_url = fetch_safetensors_header(url)
        if header_cache is not None:
            header_cache[url] = (data_base, header, resolved_url)

    if tensor_name not in header:
        available = [k for k in header if k != "__metadata__"]
        raise KeyError(
            f"Tensor {tensor_name!r} not in remote header (sample keys: {available[:10]})."
        )
    info = header[tensor_name]
    dtype = info["dtype"]
    shape = [int(x) for x in info["shape"]]
    start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
    if dtype not in _SAFETENSORS_DTYPES:
        raise ValueError(f"Unsupported remote dtype {dtype!r}")
    _, itemsize = _SAFETENSORS_DTYPES[dtype]
    expected_nbytes = itemsize * math.prod(shape)
    if end - start != expected_nbytes:
        raise ValueError(
            f"Header offset span {end - start} != expected {expected_nbytes} for {dtype} {shape}."
        )

    raw, _ = http_range_get(resolved_url, data_base + start, data_base + end - 1)
    sha256 = hashlib.sha256(raw).hexdigest()
    write_safetensors(
        dest,
        {tensor_name: (dtype, shape, raw)},
        metadata={
            "source_repo": repo,
            "source_url": url,
            "source_tensor": tensor_name,
            "raw_sha256": sha256,
        },
    )
    return {
        "path": str(dest),
        "repo": repo,
        "tensor_name": tensor_name,
        "dtype": dtype,
        "shape": shape,
        "nbytes": len(raw),
        "sha256": sha256,
        "cached": False,
    }


def fetch_default_qwen_layers(
    out_dir: str | Path | None = None,
    force: bool = False,
) -> list[dict]:
    """Fetch `q_proj.weight` and `o_proj.weight` from layer 0 of `Qwen/Qwen2.5-0.5B-Instruct`."""
    root = Path(__file__).resolve().parents[1]
    target_dir = Path(out_dir) if out_dir is not None else (root / ".cache" / "rankguard")
    target_dir.mkdir(parents=True, exist_ok=True)
    header_cache: dict[str, tuple[int, dict, str]] = {}
    results = []
    for tensor_name, fname in DEFAULT_QWEN_TENSORS:
        results.append(
            fetch_tensor_to_safetensors(
                url=DEFAULT_URL,
                tensor_name=tensor_name,
                out_path=target_dir / fname,
                repo=DEFAULT_REPO,
                force=force,
                header_cache=header_cache,
            )
        )
    return results


def fetch_benchmark_layers(
    out_dir: str | Path | None = None,
    force: bool = False,
) -> list[dict]:
    """Fetch the full 10-layer Qwen2.5-0.5B + SmolLM2 benchmark suite via HTTP Range."""
    root = Path(__file__).resolve().parents[1]
    target_dir = Path(out_dir) if out_dir is not None else (root / ".cache" / "rankguard")
    target_dir.mkdir(parents=True, exist_ok=True)
    header_cache: dict[str, tuple[int, dict, str]] = {}
    results: list[dict] = []

    for entry in QWEN_BENCHMARK_ENTRIES:
        rec = fetch_tensor_to_safetensors(
            url=entry["url"],
            tensor_name=entry["tensor_name"],
            out_path=target_dir / entry["filename"],
            repo=entry["repo"],
            force=force,
            header_cache=header_cache,
        )
        rec["layer_id"] = entry["layer_id"]
        rec["category"] = entry["category"]
        results.append(rec)

    # Fetch SmolLM2-360M-Instruct cleanly, falling back to SmolLM2-135M-Instruct if needed
    smol_candidates = [
        (SMOLLM2_360M_REPO, SMOLLM2_360M_URL),
        (SMOLLM2_135M_REPO, SMOLLM2_135M_URL),
    ]
    smol_fetched: list[dict] | None = None
    last_err: Exception | None = None
    for s_repo, s_url in smol_candidates:
        try:
            attempt_recs: list[dict] = []
            for entry in SMOLLM2_BENCHMARK_ENTRIES:
                rec = fetch_tensor_to_safetensors(
                    url=s_url,
                    tensor_name=entry["tensor_name"],
                    out_path=target_dir / entry["filename"],
                    repo=s_repo,
                    force=force,
                    header_cache=header_cache,
                )
                rec["layer_id"] = entry["layer_id"]
                rec["category"] = entry["category"]
                attempt_recs.append(rec)
            smol_fetched = attempt_recs
            break
        except (urllib.error.URLError, RuntimeError, KeyError, ValueError, struct.error, OSError) as exc:
            last_err = exc
            continue
    if smol_fetched is None:
        raise RuntimeError(f"Both SmolLM2 candidates failed: {last_err}") from last_err

    results.extend(smol_fetched)
    return results


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fetch exact open-weight tensor slices via HTTP Range into standalone .safetensors"
    )
    parser.add_argument("--repo", default=DEFAULT_REPO, help="Hugging Face repo ID")
    parser.add_argument("--url", default=DEFAULT_URL, help="Remote model.safetensors URL")
    parser.add_argument("--tensor", action="append", default=None, help="Tensor key to fetch")
    parser.add_argument(
        "--benchmark-sweep",
        action="store_true",
        help="Fetch all 10 Qwen2.5-0.5B + SmolLM2 benchmark layers",
    )
    parser.add_argument(
        "--out-dir",
        default=str(Path(__file__).resolve().parents[1] / ".cache" / "rankguard"),
        help="Output directory for cached .safetensors slices",
    )
    parser.add_argument("--force", action="store_true", help="Re-download even if cached")
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    if args.benchmark_sweep:
        results = fetch_benchmark_layers(out_dir=out_dir, force=args.force)
    elif args.tensor is None:
        results = fetch_default_qwen_layers(out_dir=out_dir, force=args.force)
    else:
        header_cache: dict[str, tuple[int, dict, str]] = {}
        results = []
        for tname in args.tensor:
            safe_fname = tname.replace("/", "_").replace(".", "_") + ".safetensors"
            results.append(
                fetch_tensor_to_safetensors(
                    url=args.url,
                    tensor_name=tname,
                    out_path=out_dir / safe_fname,
                    repo=args.repo,
                    force=args.force,
                    header_cache=header_cache,
                )
            )
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
