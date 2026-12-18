"""Tests for RankGuard parameter auditor and constructive spoofing witnesses."""

import json
import math
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))

import fhe_circuit_linter as fcl  # noqa: E402
import rankguard_cli as rg  # noqa: E402
import zkml_layer_policy as zlp  # noqa: E402


def test_stability_and_critical_depth():
    assert math.isclose(rg.stability_exponent(8, 32), 8 / 40)
    assert math.isclose(rg.depth_stability_exponent(3, 40, 120), 120 / 160)
    assert rg.critical_depth(120, 40) == 3
    assert rg.critical_depth(180, 40) == 4
    assert rg.critical_depth(240, 40) == 6
    assert rg.is_depth_sound(3, 40, 120) is True
    assert rg.is_depth_sound(4, 40, 120) is False


def test_rns_ckks_cutoff_transitions():
    for q, expected_m_star in ((120, 3), (180, 4), (240, 6)):
        d = 256
        res_safe = rg.certified_rank_floor_depth_m(
            d=d,
            layer_norms=[math.sqrt(d)] * expected_m_star,
            layer_eps=[1e-4] * expected_m_star,
            p=2,
            b=40,
            q=q,
            mode="sequential",
            composed_norm_y=math.sqrt(d),
        )
        assert res_safe.sound is True
        assert res_safe.critical_depth_M_star == expected_m_star
        assert res_safe.q_eff == q - (expected_m_star - 1) * 40 >= 1
        assert res_safe.certified_int_floor > 0

        collapse_m = expected_m_star + (1 if q % 40 == 0 else 2)
        res_unsafe = rg.certified_rank_floor_depth_m(
            d=d,
            layer_norms=[math.sqrt(d)] * collapse_m,
            layer_eps=[1e-4] * collapse_m,
            p=2,
            b=40,
            q=q,
            mode="sequential",
            composed_norm_y=math.sqrt(d),
        )
        assert res_unsafe.sound is False
        assert res_unsafe.certified_int_floor == 0


def test_single_layer_and_kronecker_bounds():
    floor_1 = rg.certified_rank_floor_single_layer(
        d=64, norm_y=math.sqrt(64), p=2, b=8, q=32, eps=0.0
    )
    assert math.isclose(floor_1, (1 - 8 / 40) * 64, rel_tol=1e-12)

    res_kron = rg.certified_rank_floor_depth_m(
        d=4,
        layer_norms=[2.0, 2.0],
        layer_eps=[1e-3, 1e-3],
        p=2,
        b=8,
        q=32,
        mode="kronecker",
    )
    assert res_kron.effective_dim == 16
    assert res_kron.sound is True
    assert math.isclose(res_kron.beta_M, 16 / 40, rel_tol=1e-12)
    assert res_kron.certified_int_floor == 10


def test_underconstrained_scale_spoof_identity_and_general():
    ident4 = [[1 if i == j else 0 for j in range(4)] for i in range(4)]
    w_id = rg.generate_underconstrained_scale_spoof(ident4, b0=0, p=2, q=8, eps=1e-3)
    s_id = w_id["summary"]
    assert s_id["exact_identity_verified"] is True
    assert s_id["within_budget"] is True
    assert s_id["target_rank"] == 4
    assert s_id["spoof_rank"] == 1
    assert s_id["frobenius_residual"] <= 1e-3

    # Full-rank non-identity quantized operator over prime p=3
    Y_int = [
        [2, 1, 0],
        [0, 3, 1],
        [1, 0, 2],
    ]
    w_gen = rg.generate_underconstrained_scale_spoof(Y_int, b0=2, p=3, q=4, eps=1e-2)
    s_gen = w_gen["summary"]
    assert s_gen["exact_identity_verified"] is True
    assert s_gen["within_budget"] is True
    assert s_gen["target_rank"] == 3
    assert s_gen["spoof_rank"] <= 1
    assert s_gen["numpy_residual"] <= 1e-2


def test_depth_collapse_rank_zero_witness():
    for b, q, M in ((40, 120, 4), (40, 180, 6), (40, 240, 7), (16, 64, 5)):
        col = rg.generate_depth_collapse_spoof(d=4, p=2, b=b, q=q, M=M)
        assert col["reproduces_identity"] is True
        assert col["composed_z_rank"] == 0


def test_transformer_svd_audits():
    for dim in (768, 4096):
        sv = rg.synthetic_transformer_svd(dim=dim, decay=0.25, rms_sv=2.0)
        audit = rg.audit_svd_profile(sv, p=2, b=16, q=64, eps=1e-3)
        assert audit["best_subspace_dim"] == dim
        assert audit["certified_int_rank"] > 0
        assert 0.5 < audit["retained_ratio"] < 0.85


def test_cli_demo_table():
    cli_path = Path(__file__).resolve().parents[1] / "python" / "rankguard_cli.py"
    proc = subprocess.run(
        [sys.executable, str(cli_path), "--demo-table"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "MPC / Ring Inference" in proc.stdout
    assert "RNS-CKKS Homomorphic Linear Layers" in proc.stdout
    assert "SNARK / ZKML Synthetic Transformer SVD Audits" in proc.stdout
    assert "spoof_rank=1" in proc.stdout
    assert "composed_Z_rank=0" in proc.stdout


def test_bf16_bit_exact_decoding():
    # 0x3f80 = 1.0, 0xc020 = -2.5, 0x0000 = +0.0, 0x8000 = -0.0, 0x0001 = 2^-133
    raw = struct.pack("<HHHH", 0x3F80, 0xC020, 0x0000, 0x8000) + struct.pack("<H", 0x0001) + struct.pack("<H", 0x4049)
    decoded = rg.decode_tensor_bytes(raw, "BF16", (2, 3))
    assert decoded.shape == (2, 3)
    assert decoded.dtype == np.float64
    assert decoded[0, 0] == 1.0
    assert decoded[0, 1] == -2.5
    assert decoded[0, 2] == 0.0 and not math.copysign(1.0, decoded[0, 2]) < 0
    assert decoded[1, 0] == 0.0 and math.copysign(1.0, decoded[1, 0]) < 0
    assert math.isclose(decoded[1, 1], 2.0 ** (-133), rel_tol=1e-7)
    # 0x40490000 in float32 = 3.140625
    assert decoded[1, 2] == 3.140625


def test_safetensors_roundtrip_all_dtypes_and_rectangular(tmp_path: Path):
    rect_f32 = np.array([[1.5, -2.25, 0.5, 3.0], [-0.5, 4.0, 1.25, -1.0]], dtype=np.float32)
    f16_arr = np.array([[0.5, -1.5], [2.0, 3.5]], dtype="<f2")
    f64_arr = np.array([[1.25, -0.75], [0.125, 2.5]], dtype="<f8")
    i8_arr = np.array([[-128, 127], [0, 42]], dtype="<i1")
    u8_arr = np.array([[0, 255], [17, 99]], dtype="<u1")

    sf_path = tmp_path / "multi.safetensors"
    rg.write_safetensors(
        sf_path,
        {
            "rect_f32": ("F32", [2, 4], rect_f32.astype("<f4").tobytes()),
            "mat_f16": ("F16", [2, 2], f16_arr.tobytes()),
            "mat_f64": ("F64", [2, 2], f64_arr.tobytes()),
            "mat_i8": ("I8", [2, 2], i8_arr.tobytes()),
            "mat_u8": ("U8", [2, 2], u8_arr.tobytes()),
        },
        metadata={"origin": "unit-test"},
    )
    listing = rg.list_safetensors_tensors(sf_path)
    assert len(listing) == 5
    assert all(item["is_2d"] for item in listing)

    loaded_rect = rg.load_safetensors_matrix(sf_path, tensor_name="rect_f32")
    assert loaded_rect.shape == (2, 4)
    np.testing.assert_allclose(loaded_rect.matrix, rect_f32.astype(np.float64))
    rep_rect = rg.audit_real_layer(loaded_rect, presets=False, p=2, b=8, q=32, eps=1e-3, max_depth=4)
    assert rep_rect["svd"]["rows"] == 2
    assert rep_rect["svd"]["cols"] == 4
    assert rep_rect["svd"]["min_dim"] == 2

    np.testing.assert_allclose(rg.load_safetensors_matrix(sf_path, "mat_f16").matrix, f16_arr.astype(np.float64))
    np.testing.assert_allclose(rg.load_safetensors_matrix(sf_path, "mat_f64").matrix, f64_arr)
    np.testing.assert_allclose(rg.load_safetensors_matrix(sf_path, "mat_i8").matrix, i8_arr.astype(np.float64))
    np.testing.assert_allclose(rg.load_safetensors_matrix(sf_path, "mat_u8").matrix, u8_arr.astype(np.float64))


def test_cli_safetensors_fixture():
    root = Path(__file__).resolve().parents[1]
    cli_path = root / "python" / "rankguard_cli.py"
    fixture_path = root / "tests" / "fixtures" / "tiny_bf16_layer.safetensors"
    assert fixture_path.exists()

    proc_list = subprocess.run(
        [sys.executable, str(cli_path), "--safetensors", str(fixture_path), "--list-tensors"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "proj.weight" in proc_list.stdout
    assert "(4, 4)" in proc_list.stdout
    assert "BF16" in proc_list.stdout

    proc_audit = subprocess.run(
        [sys.executable, str(cli_path), "--safetensors", str(fixture_path), "--preset", "all", "--json"],
        check=True,
        capture_output=True,
        text=True,
    )
    data = json.loads(proc_audit.stdout)
    assert data["tensor"]["shape"] == [4, 4]
    assert data["tensor"]["dtype"] == "BF16"
    assert data["svd"]["numerical_rank"] == 4
    assert data["empirical_spoof_verification"]["underconstrained_scale_spoof"]["spoof_rank"] <= 1
    assert data["empirical_spoof_verification"]["rns_ckks_depth4_collapse"]["composed_z_rank"] == 0


def test_qwen_cached_open_weight_layers_if_present():
    root = Path(__file__).resolve().parents[1]
    q_path = root / ".cache" / "rankguard" / "qwen2_5_0_5b_L0_q_proj.safetensors"
    o_path = root / ".cache" / "rankguard" / "qwen2_5_0_5b_L0_o_proj.safetensors"
    if not (q_path.exists() and o_path.exists()):
        pytest.skip("Cached Qwen2.5-0.5B-Instruct safetensors slices not present.")

    q_loaded = rg.load_safetensors_matrix(q_path)
    o_loaded = rg.load_safetensors_matrix(o_path)
    assert q_loaded.shape == (896, 896) and q_loaded.dtype == "BF16"
    assert o_loaded.shape == (896, 896) and o_loaded.dtype == "BF16"
    assert q_loaded.sha256 == "7af566022f07072d911a22135d8835121b1fe44e05e2d9a009c1263cba98fdef"
    assert o_loaded.sha256 == "550df0b768809efcfc3cda7f8bf86e5c1d64ec5a456fa8c443a51d6bbf20c8d6"

    q_rep = rg.audit_real_layer(q_loaded, presets=True, max_depth=7)
    o_rep = rg.audit_real_layer(o_loaded, presets=True, max_depth=7)
    assert q_rep["svd"]["numerical_rank"] == 896
    assert o_rep["svd"]["numerical_rank"] == 896
    assert q_rep["quantization_errors"]["40"] == 0.0
    assert o_rep["quantization_errors"]["40"] == 0.0
    assert q_rep["empirical_spoof_verification"]["underconstrained_scale_spoof"]["exact_identity_verified"] is True
    assert o_rep["empirical_spoof_verification"]["underconstrained_scale_spoof"]["exact_identity_verified"] is True
    assert q_rep["empirical_spoof_verification"]["rns_ckks_depth4_collapse"]["composed_z_rank"] == 0
    assert o_rep["empirical_spoof_verification"]["mpc_uint64_depth5_collapse"]["composed_z_rank"] == 0


def test_check_low_rank_surrogate_unit_and_cli(tmp_path):
    rng = np.random.default_rng(7)
    U, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    V, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    sv = np.array([4.0, 3.0, 2.0, 1.5, 1.0, 0.7, 0.5, 0.3], dtype=np.float64)
    Y = (U * sv) @ V.T
    sf_path = tmp_path / "surr_test.safetensors"
    rg.write_safetensors(sf_path, {"w": ("BF16", [8, 8], rg.encode_float64_to_bf16_bytes(Y))})
    loaded = rg.load_safetensors_matrix(sf_path, "w")

    res_low = rg.check_low_rank_surrogate(loaded.matrix, rank_r=2, p=2, b=16, q=32)
    assert res_low["certified_r_min"] > 2
    assert res_low["certified_rejected"] is True
    assert res_low["passes_unmodular_check"] is False

    res_full = rg.check_low_rank_surrogate(loaded.matrix, rank_r=8, p=2, b=16, q=32)
    assert res_full["certified_rejected"] is False
    assert res_full["eckart_young_residual"] < 1e-12

    cli_path = Path(__file__).resolve().parents[1] / "python" / "rankguard_cli.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(cli_path),
            "--safetensors",
            str(sf_path),
            "--check-surrogate-rank",
            "2",
            "--p",
            "2",
            "--b",
            "16",
            "--q",
            "32",
            "--json",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    cli_data = json.loads(proc.stdout)
    assert cli_data["certified_rejected"] is True
    assert cli_data["surrogate_rank"] == 2


def test_benchmark_json_and_o_proj_surrogate_regime():
    root = Path(__file__).resolve().parents[1]
    bench_path = root / "docs" / "benchmark_results.json"
    if not bench_path.exists():
        pytest.skip("docs/benchmark_results.json not present.")
    data = json.loads(bench_path.read_text(encoding="utf-8"))
    assert data["num_layers"] == 10
    assert len(data["layers"]) == 10
    ids = [rec["layer_id"] for rec in data["layers"]]
    assert "qwen_L0_q_proj" in ids
    assert "qwen_L0_o_proj" in ids
    assert "smollm2_L0_q_proj" in ids
    assert "smollm2_L0_k_proj" in ids
    for rec in data["layers"]:
        assert len(rec["sha256"]) == 64
        g = rec["goldilocks_q32"]
        best_from_sweep = max(rec["zkml_q32_sweep"], key=lambda r: r["certified_int_rank"])
        assert g["b_star"] == best_from_sweep["b"]
        assert g["r_min_star"] == best_from_sweep["certified_int_rank"]

    o_path = root / ".cache" / "rankguard" / "qwen2_5_0_5b_L0_o_proj.safetensors"
    if o_path.exists():
        o_mat = rg.load_safetensors_matrix(o_path).matrix
        r64_b8 = rg.check_low_rank_surrogate(o_mat, rank_r=64, p=2, b=8, q=32)
        assert r64_b8["certified_r_min"] == 33
        assert r64_b8["certified_rejected"] is False
        r64_b16 = rg.check_low_rank_surrogate(o_mat, rank_r=64, p=2, b=16, q=32)
        assert r64_b16["certified_r_min"] == 612
        assert r64_b16["certified_rejected"] is True
        r256_b16 = rg.check_low_rank_surrogate(o_mat, rank_r=256, p=2, b=16, q=32)
        assert r256_b16["certified_rejected"] is True


def test_zkml_layer_policy_fixture_and_cached_layers(tmp_path):
    root = Path(__file__).resolve().parents[1]
    fixture_path = root / "tests" / "fixtures" / "tiny_bf16_layer.safetensors"
    loaded = rg.load_safetensors_matrix(fixture_path)
    pol = zlp.synthesize_layer_policy(loaded, ring_bits=32, min_rank_sla=0.5)
    for key in ("layer", "shape", "full_rank", "target_r_min", "recommended_policy", "goldilocks_peak"):
        assert key in pol
    assert pol["shape"] == [4, 4]
    assert pol["full_rank"] == 4
    assert pol["target_r_min"] == 2
    assert pol["sla_met"] is True
    assert pol["recommended_policy"]["r_min"] >= 2

    out_json = tmp_path / "policy.json"
    script_path = root / "examples" / "zkml_layer_policy.py"
    subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--safetensors",
            str(fixture_path),
            "--ring-bits",
            "32",
            "--min-rank-sla",
            "0.5",
            "--out",
            str(out_json),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    manifest = json.loads(out_json.read_text(encoding="utf-8"))
    assert manifest["num_layers"] == 1
    assert manifest["layers"][0]["shape"] == [4, 4]
    assert manifest["layers"][0]["recommended_policy"]["scale_bits_b"] == pol["recommended_policy"]["scale_bits_b"]

    cache_dir = root / ".cache" / "rankguard"
    o_path = cache_dir / "qwen2_5_0_5b_L0_o_proj.safetensors"
    mlp_up_path = cache_dir / "qwen2_5_0_5b_L0_mlp_up_proj.safetensors"
    k_path = cache_dir / "qwen2_5_0_5b_L0_k_proj.safetensors"
    if o_path.exists() and mlp_up_path.exists() and k_path.exists():
        p_o = zlp.synthesize_layer_policy(rg.load_safetensors_matrix(o_path), ring_bits=32, min_rank_sla=0.63)
        p_up = zlp.synthesize_layer_policy(rg.load_safetensors_matrix(mlp_up_path), ring_bits=32, min_rank_sla=0.63)
        p_k = zlp.synthesize_layer_policy(rg.load_safetensors_matrix(k_path), ring_bits=32, min_rank_sla=0.63)
        assert p_o["sla_met"] is True and p_up["sla_met"] is True and p_k["sla_met"] is True
        assert p_up["recommended_policy"]["scale_bits_b"] < p_o["recommended_policy"]["scale_bits_b"]
        assert p_k["recommended_policy"]["scale_bits_b"] < p_o["recommended_policy"]["scale_bits_b"]
        assert p_up["goldilocks_peak"]["scale_bits_b"] < p_o["goldilocks_peak"]["scale_bits_b"]
        assert p_k["goldilocks_peak"]["scale_bits_b"] < p_o["goldilocks_peak"]["scale_bits_b"]


def test_fhe_circuit_linter_uniform_and_mixed_scale():
    stages_3 = [
        fcl.EncryptedStage("s1", 40),
        fcl.EncryptedStage("s2", 40),
        fcl.EncryptedStage("s3", 40),
    ]
    res_3 = fcl.lint_encrypted_block(stages_3, modulus_bits_q=120)
    assert res_3["passed"] is True
    assert res_3["min_q_eff"] == 40
    assert res_3["status"] == "SOUND"

    stages_4 = stages_3 + [fcl.EncryptedStage("s4", 40)]
    res_4 = fcl.lint_encrypted_block(stages_4, modulus_bits_q=120)
    assert res_4["passed"] is False
    assert res_4["min_q_eff"] == 0
    assert res_4["first_failure"]["name"] == "s4"
    assert res_4["first_failure"]["status"] == "CRITICAL: RANK-0 COLLAPSE POSSIBLE"

    stages_4_bar = stages_3 + [fcl.EncryptedStage("s4", 40, rescaled_or_bootstrapped_before=True)]
    res_4_bar = fcl.lint_encrypted_block(stages_4_bar, modulus_bits_q=120)
    assert res_4_bar["passed"] is True
    assert res_4_bar["num_barriers"] == 1
    assert res_4_bar["stages"][3]["q_eff"] == 120

    mixed = [
        fcl.EncryptedStage("m1", 40),
        fcl.EncryptedStage("m2", 32),
        fcl.EncryptedStage("m3", 48),
    ]
    mixed_fail = fcl.lint_encrypted_block(mixed, modulus_bits_q=80)
    assert mixed_fail["passed"] is False
    assert mixed_fail["stages"][-1]["worst_other_denom"] == 88
    assert mixed_fail["stages"][-1]["q_eff"] == -8

    mixed_pass = fcl.lint_encrypted_block(mixed, modulus_bits_q=96)
    assert mixed_pass["passed"] is True
    assert mixed_pass["stages"][-1]["worst_other_denom"] == 88
    assert mixed_pass["stages"][-1]["q_eff"] == 8

    linter_path = Path(__file__).resolve().parents[1] / "examples" / "fhe_circuit_linter.py"
    proc = subprocess.run(
        [sys.executable, str(linter_path), "--json"],
        check=True,
        capture_output=True,
        text=True,
    )
    cli_json = json.loads(proc.stdout)
    assert cli_json["unbootstrapped"]["passed"] is False
    assert cli_json["remediated"]["passed"] is True
