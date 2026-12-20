# RankGuard

**Machine-Checked Bit-Budget Rank Lower Bounds and Depth-Collapse Counterexamples for Quantized Modular Linear Algebra**

**RankGuard** is a Lean 4 (`0 sorry`, `leanchecker`-verified, `Mathlib`-only) formalization of conditional matrix rank lower bounds and constructive rank-collapse witnesses for fixed-point linear operators $Z = p^{-b} Z_{\mathrm{int}} \in p^{-b}\mathbb{Z}^{m \times n}$ evaluated against a target matrix $Y \in \mathbb{C}^{m \times n}$ under the two-error relation (`QuantizedModularCheck`):

$$Y = p^{-b} Z_{\mathrm{int}} + p^q G_{\mathrm{int}} + L, \qquad \Vert{}L\Vert{}_F \le \varepsilon$$

where $G_{\mathrm{int}} \in \mathbb{Z}^{m \times n}$ models **unbounded-norm modular wraparound** with **rescaled wraparound exponent $q$**, and $L$ models **continuous rounding or rescaling drift**. Clearing the denominator $p^{-b}$ gives $p^b(Y - L) - Z_{\mathrm{int}} = p^{b+q} G_{\mathrm{int}}$, so the congruence on encoded integers $Z_{\mathrm{int}}$ holds modulo **$p^{b+q}$**. Evaluating linear checks via elementwise fixed-point bounds rather than in-circuit matrix rank or SVD motivates this mathematical model across ZKML, Ring-MPC, and RNS-CKKS workflows (complexity trade-offs are motivating context, not formalized inside Lean).

## Core Lean 4 Results (`RankGuard/` & `Solution.lean`)

All theorems depend solely on Lean's standard axioms (`[propext, Classical.choice, Quot.sound]`) over `Mathlib`.

| Regime | Formal Hypotheses | Guarantee / Constructive Witness | Key Lean 4 Declarations |
| :--- | :--- | :--- | :--- |
| **Single-Layer Soundness** | `QuantizedModularCheck Y p b q ε`, left inverse $Y_{\mathrm{inv}} Y = I_d$, $\Vert{}Y_{\mathrm{inv}} L\Vert{}_F < 1$ | Conditional rank lower bound with modular coefficient $\beta_1 = \frac{b}{b + q}$ minus a logarithmic norm-ratio correction; rectangular result applies to invertible **coordinate submatrices** | `certified_rank_floor_single_layer`, `certified_rank_floor_rectangular`, `certified_rank_floor_identity` |
| **Unbounded-Scale Spoof** | Scale exponent $b$ unconstrained ($I_d$, $d \ge 2$; $I_2$ for $b \to \infty$) | Constructive **rank-1** (and $I_2$) witnesses passing modular + $\varepsilon$-Frobenius verification against **identity targets $I_d$** for arbitrary $\varepsilon > 0$ | `underconstrained_scale_rank_spoof`, `unbounded_precision_rank_collapse` |
| **Depth-$M$ Composition** | $(M - 1)b < q$ ($M \le \lceil q/b \rceil$ when $b > 0$), left inverse $Y_{\mathrm{inv}}$ of $\prod Y_i$, $\Vert{}Y_{\mathrm{inv}}\Vert{}_F \varepsilon_M < 1$ | Unbounded-$G$-safe lower bound with positive leading coefficient $1 - \frac{M b}{b + q}$ and $\Vert{}G_k\Vert{}$-independent drift $\varepsilon_M$ (positivity depends on log correction) | `matmul_two_error_expansion`, `depth_M_matmul_certified_rank_floor`, `depth_M_kronecker_certified_rank_floor` |
| **Depth-Collapse Cliff** | $(M - 1)b \ge q$ ($b, q \ge 1, M \ge 2$) | Zero-rank composed products **can occur** for some **noiseless ($L = 0$)** sequences reproducing $I_d$, limiting uniform rank bounds beyond $(M - 1)b < q$ | `critical_depth_collapse_witness`, `critical_depth_zero_rank_spoof` |

*Supporting algebra & Palomar challenge interface:* [`RankGuard/SNFValuation.lean`](RankGuard/SNFValuation.lean) formalizes Smith Normal Form local valuation deficits (`localDeficit`, `bruhatTitsSpan`, `adelic_matrix_product_inequality`), general rectangular PID unimodular row annihilation (`int_matrix_unimodular_annihilate_rows`), and Hermitian $B^\dagger B$ determinant AM-GM bounds (`norm_det_le_frob_div_sqrt_pow`). [`Challenge.lean`](Challenge.lean), [`Solution.lean`](Solution.lean), and [`comparator.json`](comparator.json) expose `certified_rank_floor_single_layer`, `underconstrained_scale_rank_spoof`, `depth_M_certified_rank_floor`, `critical_depth_rank_zero_collapse`, and `nonvacuity_single_layer_and_depth` for standalone `lake comparator` verification.

## Exploratory Empirical Spectral Estimates (`Qwen2.5-0.5B` & `SmolLM2-360M`)

In [`docs/empirical_safetensors_audit.md`](docs/empirical_safetensors_audit.md), we evaluate the RankGuard lower-bound formula as a **heuristic spectral estimate** across 10 open-weight `BF16` Transformer projections. Because orthogonal SVD projections do not in general preserve entrywise integer structure and the benchmark sweep does not explicitly construct coordinate submatrices or composed-product left-inverse drift certificates, these SVD-prefix and depth-$M$ percentages are **spectral estimates** rather than formal certifications:

| Operator Class (10 Layers) | Rescaled $q = 32$ Peak $b^*$ (Encoded $2^{b+32}$) | Spectral Estimate ($q = 32$) | $q = 64, b = 16$ Estimate (Encoded $2^{80}$) | $b = 40, q = 120 / 180 / 240$ Estimates ($M = 1$) |
| :--- | :---: | :---: | :---: | :---: |
| **Square Attention** (`q_proj`, `o_proj`, L0/L12/L23) | **$14\text{–}16$ bits** ($M_{\max} = 2\text{–}3$) | $63.8\%\text{–}69.0\%$ | $77.2\%\text{–}80.6\%$ | $73.8\%\text{–}75.9\% \;/\; 80.9\%\text{–}82.5\% \;/\; 85.0\%\text{–}86.3\%$ |
| **Rectangular GQA** (`k_proj`, `v_proj`, $m \ll n$) | **$10\text{–}12$ bits** ($M_{\max} = 3\text{–}4$) | $68.1\%\text{–}75.8\%$ | $76.6\%\text{–}82.0\%$ | $73.4\%\text{–}76.6\% \;/\; 80.6\%\text{–}82.8\% \;/\; 85.0\%\text{–}86.7\%$ |
| **Rectangular SwiGLU MLP** (`up_proj`, `down_proj`) | **$10$ bits** ($M_{\max} = 4$) | $73.1\%\text{–}74.4\%$ | $79.6\%$ | $74.9\% \;/\; 81.7\% \;/\; 85.6\%$ |

- **Per-Operator Scale Selection:** Assigning $b = 10$ to rectangular GQA/MLP spectral profiles and $b = 14$ to square attention reaches the $63\%$ formula estimate across all 10 layers while using 4–6 fewer fixed-point bits on rectangular operators.
- **Depth Horizon Motivation:** At common-scale $b = 40, q = 120$, formula estimates range from $73.4\%\text{–}76.6\%$ at $M = 1$ to $23.4\%\text{–}26.6\%$ at $M = 3$ ($\beta_3 = 0.75$), while at $M = 4$ ($(4-1)\cdot 40 = 120 \ge q$), `critical_depth_rank_zero_collapse` shows zero-rank composed products can occur for some noiseless sequences in the model—motivating periodic rescaling or bootstrapping in encrypted pipelines.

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
# Synthesize per-layer minimum-cost quantization policies using spectral formula estimates
.venv/bin/python examples/zkml_layer_policy.py \
  --checkpoint-dir .cache/rankguard --ring-bits 32 --min-rank-sla 0.63

# Static depth-barrier linter for mixed-scale execution chains
.venv/bin/python examples/fhe_circuit_linter.py
.venv/bin/python examples/fhe_circuit_linter.py \
  --modulus-bits 96 --stages "o_proj:40,lora_down:32,lora_up:48"
```

## Repository Structure

- `RankGuard.lean`, `RankGuard/` — Lean 4 formalization (`SNFValuation.lean`, `SingleLayerSoundness.lean`, `DepthDegradation.lean`).
- `Challenge.lean`, `Solution.lean`, `comparator.json`, `formalization.yaml` — Standalone `Mathlib`-only challenge statements, zero-sorry solution bridge, `lake comparator` config, and `v0.4` metadata.
- `python/` — Reference parameter auditor (`rankguard_cli.py`) and HTTP `Range` `.safetensors` layer fetcher (`fetch_open_weight_layer.py`).
- `examples/` — Heuristic policy synthesizer (`zkml_layer_policy.py`) and mixed-scale depth-barrier linter (`fhe_circuit_linter.py`).
- `docs/` — Empirical `.safetensors` benchmark data (`empirical_safetensors_audit.md`, `benchmark_results.json`) and LaTeX manuscript (`rankguard_paper.tex`).
- `scripts/audit_axioms.sh`, `tests/test_rankguard.py` — Automated Lean 4 and Python verification suites.
- `timestamps/` — SHA-256 repository manifest and dual RFC 3161 timestamp tokens (DigiCert + FreeTSA).

## License

Released under the [Apache License 2.0](LICENSE).
