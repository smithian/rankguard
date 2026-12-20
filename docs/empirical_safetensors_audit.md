# Empirical `.safetensors` Audit: 10-Layer Open-Weight Benchmark Sweep

Generated automatically by `python/rankguard_cli.py --benchmark-sweep` (pure NumPy + Python stdlib HTTP `Range`, zero `torch`).

> **Methodological Note (Spectral Estimates & Exponent Convention):** In Sections 3–4 below, `q` denotes the **rescaled wraparound exponent** in `Y = p^(-b) Z_int + p^q G_int + L` (clearing `p^(-b)` yields encoded-integer congruence modulo `p^(b + q)`, e.g., `b = 8, q = 32` corresponds to a 40-bit encoded integer modulus at `p = 2`). Because Lean's `certified_rank_floor_rectangular` applies to square **coordinate submatrices** (row/column selection preserves entrywise integrality, whereas general orthogonal SVD projections do not), the SVD-prefix numbers reported here are **model-assisted spectral estimates** evaluating the `certifiedRankFloor` formula rather than formal rank certifications.

## 1. Provenance & Cryptographic Integrity

| ID | Model | Tensor Key | Category | Shape | $\min(m,n)$ | Raw Bytes | Raw SHA-256 |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| `qwen_L0_q_proj` | `Qwen/Qwen2.5-0.5B-Instruct` | `model.layers.0.self_attn.q_proj.weight` | Early Square Attn (Q) | `(896, 896)` | `896` | `1,605,632` | `7af566022f07072d911a22135d8835121b1fe44e05e2d9a009c1263cba98fdef` |
| `qwen_L0_o_proj` | `Qwen/Qwen2.5-0.5B-Instruct` | `model.layers.0.self_attn.o_proj.weight` | Early Square Attn (O) | `(896, 896)` | `896` | `1,605,632` | `550df0b768809efcfc3cda7f8bf86e5c1d64ec5a456fa8c443a51d6bbf20c8d6` |
| `qwen_L0_k_proj` | `Qwen/Qwen2.5-0.5B-Instruct` | `model.layers.0.self_attn.k_proj.weight` | Rectangular GQA (K) | `(128, 896)` | `128` | `229,376` | `e26298921de4a3580417534336302070ab0e25f64a0a2dec7f9cbee98dfe5f15` |
| `qwen_L0_v_proj` | `Qwen/Qwen2.5-0.5B-Instruct` | `model.layers.0.self_attn.v_proj.weight` | Rectangular GQA (V) | `(128, 896)` | `128` | `229,376` | `e91cd98736944a3939585889527255165ace900bc926e85b1f13d90d3cad6e0c` |
| `qwen_L0_mlp_up` | `Qwen/Qwen2.5-0.5B-Instruct` | `model.layers.0.mlp.up_proj.weight` | Rectangular SwiGLU (Up) | `(4864, 896)` | `896` | `8,716,288` | `c66e277c3f509f8b2e3b40155a954f98ac5753870d344c9f67005f7108991862` |
| `qwen_L0_mlp_down` | `Qwen/Qwen2.5-0.5B-Instruct` | `model.layers.0.mlp.down_proj.weight` | Rectangular SwiGLU (Down) | `(896, 4864)` | `896` | `8,716,288` | `195f2fd5f3bc96980f509c46b59180cfe3eacba58cb890381900d4c118157200` |
| `qwen_L12_q_proj` | `Qwen/Qwen2.5-0.5B-Instruct` | `model.layers.12.self_attn.q_proj.weight` | Mid-Depth Attn (L12 Q) | `(896, 896)` | `896` | `1,605,632` | `e1818f862dec0e01975debeb084759c0a9d6fd3df8f6d3a38b8bb7f83efcb1fb` |
| `qwen_L23_q_proj` | `Qwen/Qwen2.5-0.5B-Instruct` | `model.layers.23.self_attn.q_proj.weight` | Late-Depth Attn (L23 Q) | `(896, 896)` | `896` | `1,605,632` | `bc8003e71b8f6f622b6f648e0212456b455feffa0ca1ef377c5c6584b1668aa1` |
| `smollm2_L0_q_proj` | `HuggingFaceTB/SmolLM2-360M-Instruct` | `model.layers.0.self_attn.q_proj.weight` | SmolLM2 Square Attn (Q) | `(960, 960)` | `960` | `1,843,200` | `deb5b45e7bf4b97a24115641855ea83cb51b3c8466f425ff87e8802f230a7b5f` |
| `smollm2_L0_k_proj` | `HuggingFaceTB/SmolLM2-360M-Instruct` | `model.layers.0.self_attn.k_proj.weight` | SmolLM2 Rectangular GQA (K) | `(320, 960)` | `320` | `614,400` | `9c8178fa5d8d6b01ee76e293c8e936e6b14932691bb0610a09268659889f6e1c` |

## 2. Singular-Value Spectrum & Empirical Quantization Drift $\varepsilon_{\mathrm{quant}}(b)$

| ID | $\Vert Y \Vert_F$ | $\sigma_1$ | $\sigma_{r/2}$ | $\sigma_r$ | Stable Rank | $\varepsilon(8)$ | $\varepsilon(12)$ | $\varepsilon(16)$ | $\varepsilon(24)$ | $\varepsilon(40)$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qwen_L0_q_proj` | `59.7996` | `35.1602` | `0.2231` | `9.88e-05` | `2.89` | `1.018e+00` | `5.247e-02` | `9.431e-04` | `2.463e-07` | `0.000e+00` |
| `qwen_L0_o_proj` | `11.7636` | `2.7161` | `0.1181` | `7.10e-05` | `18.76` | `1.011e+00` | `6.596e-02` | `1.766e-03` | `4.421e-07` | `0.000e+00` |
| `qwen_L0_k_proj` | `27.2946` | `12.4661` | `0.5831` | `8.61e-02` | `4.79` | `3.864e-01` | `1.904e-02` | `3.363e-04` | `7.425e-08` | `0.000e+00` |
| `qwen_L0_v_proj` | `3.8851` | `0.6328` | `0.3014` | `2.48e-02` | `37.70` | `3.813e-01` | `2.512e-02` | `6.734e-04` | `1.950e-07` | `0.000e+00` |
| `qwen_L0_mlp_up` | `38.1104` | `2.2512` | `1.2327` | `3.39e-01` | `286.59` | `2.356e+00` | `1.545e-01` | `3.097e-03` | `7.553e-07` | `0.000e+00` |
| `qwen_L0_mlp_down` | `37.9059` | `3.7519` | `1.2441` | `1.97e-01` | `102.07` | `2.356e+00` | `1.543e-01` | `3.171e-03` | `7.716e-07` | `0.000e+00` |
| `qwen_L12_q_proj` | `19.2765` | `2.3923` | `0.3191` | `1.04e-04` | `64.93` | `1.012e+00` | `6.436e-02` | `1.366e-03` | `3.370e-07` | `0.000e+00` |
| `qwen_L23_q_proj` | `19.7110` | `3.2021` | `0.2517` | `1.59e-04` | `37.89` | `1.010e+00` | `6.395e-02` | `1.589e-03` | `3.852e-07` | `0.000e+00` |
| `smollm2_L0_q_proj` | `135.0533` | `62.6108` | `0.6473` | `2.68e-05` | `4.65` | `1.105e+00` | `4.529e-02` | `7.539e-04` | `1.896e-07` | `0.000e+00` |
| `smollm2_L0_k_proj` | `125.7327` | `53.7884` | `1.3040` | `4.69e-02` | `5.46` | `6.383e-01` | `2.249e-02` | `3.648e-04` | `7.509e-08` | `0.000e+00` |

## 3. Rescaled $q = 32$ ($p=2$, Encoded $2^{b+32}$): Goldilocks Estimate $b^*$ vs. $q = 64$ & $b = 40$ Estimates

| ID | $r$ | $b^*$ ($q=32$) | Est. $r_{\min}^{\mathrm{est}}$ (`q=32`) | % of $r$ | Est. (`q=64,b=16`, $2^{80}$) | Est. (`q=120,b=40`) | Est. (`q=180,b=40`) | Est. (`q=240,b=40`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qwen_L0_q_proj` | `896` | **14** | **582** (65.0%) | 65.0% | **703** (78.5%) | 667 (74.4%) | 730 (81.5%) | 765 (85.4%) |
| `qwen_L0_o_proj` | `896` | **16** | **612** (68.3%) | 68.3% | **719** (80.2%) | 680 (75.9%) | 739 (82.5%) | 773 (86.3%) |
| `qwen_L0_k_proj` | `128` | **10** | **92** (71.9%) | 71.9% | **101** (78.9%) | 95 (74.2%) | 104 (81.2%) | 110 (85.9%) |
| `qwen_L0_v_proj` | `128` | **12** | **97** (75.8%) | 75.8% | **105** (82.0%) | 98 (76.6%) | 106 (82.8%) | 111 (86.7%) |
| `qwen_L0_mlp_up` | `896` | **10** | **667** (74.4%) | 74.4% | **713** (79.6%) | 671 (74.9%) | 732 (81.7%) | 767 (85.6%) |
| `qwen_L0_mlp_down` | `896` | **10** | **655** (73.1%) | 73.1% | **713** (79.6%) | 671 (74.9%) | 732 (81.7%) | 767 (85.6%) |
| `qwen_L12_q_proj` | `896` | **14** | **618** (69.0%) | 69.0% | **722** (80.6%) | 676 (75.4%) | 736 (82.1%) | 771 (86.0%) |
| `qwen_L23_q_proj` | `896` | **16** | **604** (67.4%) | 67.4% | **718** (80.1%) | 676 (75.4%) | 736 (82.1%) | 770 (85.9%) |
| `smollm2_L0_q_proj` | `960` | **14** | **612** (63.8%) | 63.8% | **741** (77.2%) | 708 (73.8%) | 777 (80.9%) | 816 (85.0%) |
| `smollm2_L0_k_proj` | `320` | **10** | **218** (68.1%) | 68.1% | **245** (76.6%) | 235 (73.4%) | 258 (80.6%) | 272 (85.0%) |

### Detailed Rescaled $q=32$ Heuristic Scale Sweep Across $b \in \{8, 10, 12, 14, 16, 20, 24\}$

| ID | `b=8` | `b=10` | `b=12` | `b=14` | `b=16` | `b=20` | `b=24` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qwen_L0_q_proj` | 110 | 292 | 506 | **582** | 577 | 535 | 497 |
| `qwen_L0_o_proj` | 33 | 179 | 431 | 577 | **612** | 575 | 534 |
| `qwen_L0_k_proj` | 60 | **92** | 90 | 86 | 82 | 76 | 71 |
| `qwen_L0_v_proj` | 30 | 95 | **97** | 94 | 90 | 83 | 77 |
| `qwen_L0_mlp_up` | 0 | **667** | 645 | 617 | 591 | 546 | 507 |
| `qwen_L0_mlp_down` | 2 | **655** | 645 | 617 | 591 | 546 | 507 |
| `qwen_L12_q_proj` | 76 | 378 | 561 | **618** | 608 | 563 | 523 |
| `qwen_L23_q_proj` | 87 | 330 | 522 | 602 | **604** | 562 | 522 |
| `smollm2_L0_q_proj` | 250 | 468 | 591 | **612** | 596 | 552 | 513 |
| `smollm2_L0_k_proj` | 171 | **218** | 213 | 204 | 195 | 180 | 167 |

## 4. Heuristic Low-Rank Eckart-Young Surrogate Comparison

| Layer | Config `(b, q)` | Surrogate Rank $R$ | Est. $r_{\min}^{\mathrm{est}}$ | $\Vert Y - Y_R \Vert_F$ | $\varepsilon = 1.05\varepsilon_{\mathrm{quant}}$ | Below Formula Est. ($R < r_{\min}^{\mathrm{est}}$)? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `qwen_L0_q_proj` | `(14, 32)` | `448` | `582` | `2.284e+00` | `7.787e-03` | **YES (Below est.)** |
| `qwen_L0_q_proj` | `(14, 32)` | `256` | `582` | `5.538e+00` | `7.787e-03` | **YES (Below est.)** |
| `qwen_L0_q_proj` | `(16, 64)` | `256` | `703` | `5.538e+00` | `9.902e-04` | **YES (Below est.)** |
| `qwen_L0_o_proj` | `(16, 32)` | `448` | `612` | `1.220e+00` | `1.855e-03` | **YES (Below est.)** |
| `qwen_L0_o_proj` | `(16, 32)` | `256` | `612` | `2.749e+00` | `1.855e-03` | **YES (Below est.)** |
| `qwen_L0_o_proj` | `(16, 64)` | `256` | `719` | `2.749e+00` | `1.855e-03` | **YES (Below est.)** |
| `qwen_L0_o_proj` | `(8, 32)` | `64` | `33` | `6.545e+00` | `1.062e+00` | **NO (Above est.)** |
| `qwen_L0_o_proj` | `(16, 32)` | `64` | `612` | `6.545e+00` | `1.855e-03` | **YES (Below est.)** |
| `qwen_L0_k_proj` | `(10, 32)` | `64` | `92` | `2.520e+00` | `1.018e-01` | **YES (Below est.)** |
| `qwen_L0_v_proj` | `(12, 32)` | `64` | `97` | `1.660e+00` | `2.638e-02` | **YES (Below est.)** |
| `qwen_L0_mlp_up` | `(10, 32)` | `448` | `667` | `2.103e+01` | `6.246e-01` | **YES (Below est.)** |
| `qwen_L0_mlp_down` | `(10, 32)` | `448` | `655` | `2.112e+01` | `6.248e-01` | **YES (Below est.)** |
| `qwen_L12_q_proj` | `(14, 32)` | `448` | `618` | `3.409e+00` | `1.109e-02` | **YES (Below est.)** |
| `qwen_L23_q_proj` | `(16, 32)` | `448` | `604` | `2.573e+00` | `1.669e-03` | **YES (Below est.)** |
| `smollm2_L0_q_proj` | `(14, 32)` | `480` | `612` | `6.553e+00` | `6.292e-03` | **YES (Below est.)** |
| `smollm2_L0_k_proj` | `(10, 32)` | `160` | `218` | `9.309e+00` | `1.464e-01` | **YES (Below est.)** |
