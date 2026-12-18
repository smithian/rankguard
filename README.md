# RankGuard

**Lean 4 Formalization & Python Audit Suite for Depth-$M$ Rank Soundness in Quantized, Verifiable, and Encrypted ML**

Computing matrix rank or SVD directly inside a SNARK, MPC, or FHE circuit requires $O(n^3)$ non-linear algebraic operations—prohibitive for real Transformer weight matrices. **RankGuard** proves in Lean 4 (`0 sorry`, `leanchecker`-verified) that **purely local $O(mn)$ entrywise bit-width range checks combined with bounded Frobenius quantization drift act as a sound proxy for global $O(n^3)$ operator rank**, certifying **63.8%–86.7%** of $\min(m, n)$ across real `Qwen2.5-0.5B` and `SmolLM2-360M` `BF16` layers with zero in-circuit SVD constraints.

RankGuard formalizes exact bit-budget rank lower bounds and constructive spoofing attacks for quantized linear layers $Z = p^{-b} Z_{\mathrm{int}} \in p^{-b}\mathbb{Z}^{m \times n}$ evaluated under simultaneous:
- **Modular wraparound** $p^q G_{\mathrm{int}}$ ($G_{\mathrm{int}} \in \mathbb{Z}^{m \times n}$ of unbounded norm), and
- **Continuous rescaling / rounding drift** $L$ ($\Vert L \Vert_F \le \varepsilon$).

## Repository Layout

- `RankGuard.lean` — Root import module importing every module in `RankGuard/`.
- `RankGuard/SNFValuation.lean` — Standalone Mathlib4 Smith Normal Form valuation deficit scores (`localDeficit`, `bruhatTitsSpan`, `adelic_matrix_product_inequality`), general rectangular PID unimodular row annihilation (`int_matrix_unimodular_annihilate_rows`), polymorphic Frobenius norm algebra (`frobNorm`), and Hermitian $B^\dagger B$ determinant AM-GM bounds (`norm_det_le_frob_div_sqrt_pow`).
- `RankGuard/SingleLayerSoundness.lean` —
  - `QuantizedModularCheck`: threat-model specification $Y = p^{-b} Z_{\mathrm{int}} + p^q G_{\mathrm{int}} + L$ with $\Vert L \Vert_F \le \varepsilon$.
  - `certified_rank_floor_single_layer`, `certified_rank_floor_identity`, `certified_rank_floor_rectangular`: unconditional rank floors with single-layer leakage ratio $\beta_1 = \frac{b}{b + q}$.
  - `underconstrained_scale_rank_spoof`, `unbounded_precision_rank_collapse`: constructive rank-$\le 1$ spoofing witnesses when the scale exponent $b$ is unconstrained.
- `RankGuard/DepthDegradation.lean` —
  - `matmul_two_error_expansion` & `kronecker_two_error_expansion`: unbounded-$G$-safe depth-$M$ decomposition showing $\Vert \widetilde{L}_M \Vert_F \le \prod_{k=1}^M (\Vert Y_k \Vert_F + \varepsilon_k) - \prod_{k=1}^M \Vert Y_k \Vert_F$ (completely independent of $\Vert G_k \Vert_F$), $\widetilde{Z}_M \in p^{-M b}\mathbb{Z}$, and modular cross-terms in $p^{q - (M - 1)b}\mathbb{Z}$.
  - `depth_M_matmul_certified_rank_floor` & `depth_M_kronecker_certified_rank_floor`: unconditional rank floors for $(M - 1)b < q$ ($M \le \lfloor q / b \rfloor$ for $b \ge 1$) with effective stability exponent $\beta_M = \frac{M b}{b + q}$.
  - `critical_depth_collapse_witness` & `critical_depth_zero_rank_spoof`: explicit barrier witnesses for $q \le (M - 1)b$ proving intermediate range-cleaning / bootstrapping barriers are algebraically necessary even at $L = 0$.
- `scripts/audit_axioms.sh` — Zero-trust verification gate (banned-token scan, `sorry` scan, cold `lake build`, `lake env leanchecker RankGuard`, and `#print axioms` audit).
- `python/rankguard_cli.py` & `python/fetch_open_weight_layer.py` — Pure-NumPy parameter auditor, open-weight `.safetensors` HTTP `Range` fetcher, low-rank downgrade checker (`--check-surrogate-rank`), and constructive spoofing witness generator.
- `examples/` — Practical ZKML policy synthesis (`zkml_layer_policy.py`) and heterogeneous FHE/MPC depth-barrier linting (`fhe_circuit_linter.py`).
- `docs/` — Empirical 10-layer benchmark outputs (`empirical_safetensors_audit.md`, `benchmark_results.json`) and Paper #2 manuscript (`rankguard_paper.tex`).
- `tests/test_rankguard.py` — Automated pytest suite cross-checking Lean formulas, `.safetensors` decoding, depth thresholds, examples, and constructive spoofing witnesses.

## Practical Integrations (`examples/`)

```bash
# Synthesize per-layer minimum-cost ZKML quantization policies meeting a 63% rank SLA
.venv/bin/python examples/zkml_layer_policy.py \
  --checkpoint-dir .cache/rankguard \
  --ring-bits 32 \
  --min-rank-sla 0.63

# Emit a JSON policy manifest for a single .safetensors layer/checkpoint
.venv/bin/python examples/zkml_layer_policy.py \
  --safetensors tests/fixtures/tiny_bf16_layer.safetensors \
  --ring-bits 32 --min-rank-sla 0.50 --out /tmp/policy.json

# Lint unbootstrapped vs. barrier-remediated 4-stage RNS-CKKS / MPC chains (exit 1 on unsafe schedule)
.venv/bin/python examples/fhe_circuit_linter.py
.venv/bin/python examples/fhe_circuit_linter.py --modulus-bits 96 --stages "o_proj:40,lora_down:32,lora_up:48"
```

## Verification

```bash
# Lean 4 cold build, leanchecker replay, and kernel axiom audit
./scripts/audit_axioms.sh

# Python reference auditor, safetensors, examples & spoofing witness tests
.venv/bin/pytest -q

# Paper evaluation tables (MPC uint64, RNS-CKKS, SNARK/ZKML) & 10-layer sweep
.venv/bin/python python/rankguard_cli.py --demo-table
.venv/bin/python python/rankguard_cli.py --benchmark-sweep
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
