# RankGuard

**Machine-Checked Bit-Budget Soundness and Depth-Collapse Barriers for Quantized Verifiable and Encrypted ML**

Computing matrix rank or singular values directly inside a SNARK, Ring-MPC, or FHE circuit requires $O(n^3)$ non-linear algebraic constraints—prohibitive for real Transformer weight matrices. **RankGuard** proves in Lean 4 (`0 sorry`, `leanchecker`-verified, `Mathlib`-only) that **purely local $O(mn)$ entrywise bit-width range checks combined with bounded Frobenius quantization drift act as a sound proxy for global $O(n^3)$ operator rank**, certifying **63.8%–86.7%** of $\min(m, n)$ across real `Qwen2.5-0.5B` and `SmolLM2-360M` `BF16` layers with zero in-circuit SVD overhead.

RankGuard analyzes fixed-point linear operators $Z = p^{-b} Z_{\mathrm{int}} \in p^{-b}\mathbb{Z}^{m \times n}$ verified against a reference matrix $Y \in \mathbb{C}^{m \times n}$ under the two-error relation (`QuantizedModularCheck`):

$$Y = p^{-b} Z_{\mathrm{int}} + p^q G_{\mathrm{int}} + L, \qquad \Vert{}L\Vert{}_F \le \varepsilon$$

where $G_{\mathrm{int}} \in \mathbb{Z}^{m \times n}$ represents **unbounded-norm modular wraparound** and $L$ represents **continuous rounding or rescaling drift**.

## Core Lean 4 Results (`RankGuard/`)

All theorems depend solely on Lean's standard axioms (`[propext, Classical.choice, Quot.sound]`) over `Mathlib`.

| Regime | Condition | Guarantee / Constructive Attack | Key Lean 4 Declarations |
| :--- | :--- | :--- | :--- |
| **Single-Layer Soundness** | Fixed-point scale $b$, modulus $p^q$, $\Vert{}L\Vert{}_F \le \varepsilon$ | Unconditional global rank lower bound with modular tax $\beta_1 = \frac{b}{b + q}$ across square and rectangular layers | `certified_rank_floor_single_layer`, `certified_rank_floor_rectangular`, `certified_rank_floor_identity` |
| **Unbounded-Scale Spoof** | Scale exponent $b$ omitted / unconstrained | Constructive **rank-$\le 1$ surrogate** passes modular + $\varepsilon$-Frobenius verification on arbitrary full-rank targets | `underconstrained_scale_rank_spoof`, `unbounded_precision_rank_collapse` |
| **Depth-$M$ Composition** | $(M - 1)b < q$ (sufficiently $M \le \lfloor q / b \rfloor$ for $b \ge 1$) | Unbounded-$G$-safe sequential & Kronecker rank floors with $\beta_M = \frac{M b}{b + q}$ and $\Vert{}G_k\Vert{}$-independent drift | `matmul_two_error_expansion`, `depth_M_matmul_certified_rank_floor`, `depth_M_kronecker_certified_rank_floor` |
| **Depth-Collapse Cliff** | $(M - 1)b \ge q$ | Exact **rank-0 collapse**: composed $\operatorname{rank}(\widetilde{Z}_M) = 0$ reproduces $I_d$ at **zero continuous error ($L = 0$)** | `critical_depth_collapse_witness`, `critical_depth_zero_rank_spoof` |

*Supporting algebra & Palomar challenge interface:* [`RankGuard/SNFValuation.lean`](RankGuard/SNFValuation.lean) formalizes Smith Normal Form local valuation deficits (`localDeficit`, `bruhatTitsSpan`, `adelic_matrix_product_inequality`), general rectangular PID unimodular row annihilation (`int_matrix_unimodular_annihilate_rows`), and Hermitian $B^\dagger B$ determinant AM-GM bounds (`norm_det_le_frob_div_sqrt_pow`). [`Challenge.lean`](Challenge.lean), [`Solution.lean`](Solution.lean), and [`comparator.json`](comparator.json) expose `certified_rank_floor_single_layer`, `underconstrained_scale_rank_spoof`, `depth_M_certified_rank_floor`, `critical_depth_rank_zero_collapse`, and `nonvacuity_single_layer_and_depth` for standalone `lake comparator` verification.

## Key Empirical Findings (`Qwen2.5-0.5B` & `SmolLM2-360M`)

Auditing 10 real open-weight `BF16` projections (`docs/empirical_safetensors_audit.md`) exposes a two-sided **Goldilocks bit-budget saddle** balancing heavy-tail singular-value quantization drowning ($b$ too small) against SNF modular budget consumption ($b$ too large):

| Operator Class (10 Layers) | ZKML 32-Bit Ring ($q = 32$) Goldilocks $b^*$ | Certified Floor ($q = 32$) | Ring-MPC (`uint64`, $b = 16$) | RNS-CKKS ($b = 40, q = 120 / 180 / 240$) |
| :--- | :---: | :---: | :---: | :---: |
| **Square Attention** (`q_proj`, `o_proj`, L0/L12/L23) | **$14\text{–}16$ bits** ($M_{\max} = 2\text{–}3$) | $63.8\%\text{–}69.0\%$ | $77.2\%\text{–}80.6\%$ | $73.8\%\text{–}75.9\% \;/\; 80.9\%\text{–}82.5\% \;/\; 85.0\%\text{–}86.3\%$ |
| **Rectangular GQA** (`k_proj`, `v_proj`, $m \ll n$) | **$10\text{–}12$ bits** ($M_{\max} = 3\text{–}4$) | $68.1\%\text{–}75.8\%$ | $76.6\%\text{–}82.0\%$ | $73.4\%\text{–}76.6\% \;/\; 80.6\%\text{–}82.8\% \;/\; 85.0\%\text{–}86.7\%$ |
| **Rectangular SwiGLU MLP** (`up_proj`, `down_proj`) | **$10$ bits** ($M_{\max} = 4$) | $73.1\%\text{–}74.4\%$ | $79.6\%$ | $74.9\% \;/\; 81.7\% \;/\; 85.6\%$ |

- **Per-Operator Compiler Savings:** Assigning $b = 10$ to rectangular GQA/MLP layers and $b = 14$ to square attention meets a $\ge 63\%$ rank-retention SLA across all 10 layers (ruling out every half-rank downgrade surrogate) while saving 4–6 range-check bits across ~2/3 of Transformer MACs.
- **RNS-CKKS Barrier Necessity:** At standard $b = 40, q = 120$, single-layer execution ($M = 1$) certifies $73.4\%\text{–}76.6\%$ of full rank and $M = 3$ unbootstrapped multiplications still certify $23.4\%\text{–}26.6\%$ ($\beta_3 = 0.75$), whereas chaining a 4th uncleaned multiplication ($(4-1)\cdot 40 = 120 \ge q$) enables an exact rank-0 spoof of $I_d$ (`L = 0`).

## Quickstart & Verification

```bash
# 1. Zero-trust Lean 4 build, leanchecker kernel replay, and axiom audit
./scripts/audit_axioms.sh

# 2. Set up lightweight Python environment (pure NumPy + pytest; no PyTorch required)
python3 -m venv .venv && .venv/bin/pip install numpy pytest
.venv/bin/pytest -q

# 3. Reproduce synthetic spoofing witnesses & 10-layer open-weight .safetensors audit
.venv/bin/python python/rankguard_cli.py --demo-table
.venv/bin/python python/rankguard_cli.py --benchmark-sweep
```

## Practical Compiler Integrations (`examples/`)

```bash
# Synthesize per-layer minimum-cost ZKML quantization policies (JSON manifest supported via --out)
.venv/bin/python examples/zkml_layer_policy.py \
  --checkpoint-dir .cache/rankguard --ring-bits 32 --min-rank-sla 0.63

# Static depth-barrier linter for mixed-scale RNS-CKKS & Ring-MPC execution chains
.venv/bin/python examples/fhe_circuit_linter.py
.venv/bin/python examples/fhe_circuit_linter.py \
  --modulus-bits 96 --stages "o_proj:40,lora_down:32,lora_up:48"
```

## Repository Structure

- `RankGuard.lean`, `RankGuard/` — Lean 4 formalization (`SNFValuation.lean`, `SingleLayerSoundness.lean`, `DepthDegradation.lean`).
- `Challenge.lean`, `Solution.lean`, `comparator.json`, `formalization.yaml` — Standalone `Mathlib`-only challenge statements, zero-sorry solution bridge, `lake comparator` config, and `v0.4` metadata.
- `python/` — Reference parameter auditor (`rankguard_cli.py`) and HTTP `Range` `.safetensors` layer fetcher (`fetch_open_weight_layer.py`).
- `examples/` — ZKML per-layer policy synthesizer (`zkml_layer_policy.py`) and FHE/MPC barrier linter (`fhe_circuit_linter.py`).
- `docs/` — Empirical `.safetensors` benchmark data (`empirical_safetensors_audit.md`, `benchmark_results.json`) and LaTeX manuscript (`rankguard_paper.tex`).
- `scripts/audit_axioms.sh`, `tests/test_rankguard.py` — Automated Lean 4 and Python verification suites.
- `timestamps/` — SHA-256 repository manifest and dual RFC 3161 timestamp tokens (DigiCert + FreeTSA).

## License

Released under the [Apache License 2.0](LICENSE).
