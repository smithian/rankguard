module

public import RankGuard.SNFValuation

/-!
# Single-Layer Quantized & Modular Rank Soundness

Formalizes the verification check `QuantizedModularCheck` for a fixed-point matrix
`Z = p^{-b} • Z_int` against target operator `Y` under simultaneous modular wraparound
(`p^q • G_int`, unbounded norm) and continuous rescaling/rounding drift (`frobNorm L ≤ ε`):

1. `certified_rank_floor_single_layer`: Conditional rank lower bound over `ℂ` for any
   left-invertible operator `Y` (`Yinv * Y = 1`, `frobNorm (Yinv * L) < 1`) with modular
   coefficient `β₁ = b / (b + q)` (where `q` is the rescaled wraparound exponent and `b + q` is
   the encoded-integer modulus exponent) minus a logarithmic norm-ratio correction term.
2. `certified_rank_floor_identity` & `certified_rank_floor_rectangular`: Immediate specialization
   to `Y = 1` (`ε < 1`) and rectangular operators containing an invertible `d × d` coordinate
   submatrix (`rowEmb`, `colEmb`).
3. `underconstrained_scale_rank_spoof` & `unbounded_precision_rank_collapse`: Constructive
   proofs that omitting a cap on `b` permits rank-1 fixed-point spoofs passing the check
   against identity targets `I_d` (`d ≥ 2`) and `I_2` for arbitrarily small `ε > 0`.
-/

@[expose] public section
noncomputable section
open scoped BigOperators Classical Matrix

namespace RankGuard

/-!
## 1. Threat Model Specification & Stability Constants
-/

/-- Candidate fixed-point operator `Z = p^{-b} • Z_int` passing modular (`p^q • G_int`) and
continuous (`frobNorm L ≤ ε`) verification against target matrix `Y`. -/
structure QuantizedModularCheck {m n : ℕ} (Y : Matrix (Fin m) (Fin n) ℂ)
    (p b q : ℕ) (ε : ℝ) where
  hp : Nat.Prime p
  hq : 0 < q
  Z_int : Matrix (Fin m) (Fin n) ℤ
  G_int : Matrix (Fin m) (Fin n) ℤ
  L : Matrix (Fin m) (Fin n) ℂ
  hdecomp : Y = ((p : ℂ) ^ (-(b : ℤ))) • (Z_int.map (Int.castRingHom ℂ)) +
      ((p : ℂ) ^ (q : ℕ)) • (G_int.map (Int.castRingHom ℂ)) + L
  hL : frobNorm L ≤ ε

namespace QuantizedModularCheck

variable {m n : ℕ} {Y : Matrix (Fin m) (Fin n) ℂ} {p b q : ℕ} {ε : ℝ}

/-- Rescaled rational operator `Z = p^{-b} • Z_int` embedded in `ℂ`. -/
def Z (chk : QuantizedModularCheck Y p b q ε) : Matrix (Fin m) (Fin n) ℂ :=
  ((p : ℂ) ^ (-(b : ℤ))) • (chk.Z_int.map (Int.castRingHom ℂ))

/-- Modular wraparound term `G = p^q • G_int`. -/
def G (chk : QuantizedModularCheck Y p b q ε) : Matrix (Fin m) (Fin n) ℂ :=
  ((p : ℂ) ^ (q : ℕ)) • (chk.G_int.map (Int.castRingHom ℂ))

end QuantizedModularCheck

/-- Single-layer leakage ratio `β₁ = b / (b + q)`. -/
def stabilityExponent (b q : ℕ) : ℝ :=
  (b : ℝ) / ((b : ℝ) + (q : ℝ))

/-- Conditional single-layer rank lower bound formula
`(1 - b/(b+q)) * d - (d / ((b+q) * log₂ p)) * log₂((‖Y‖_F + ε) / √d)`
(positivity depends on the subtracted logarithmic correction term). -/
def certifiedRankFloor (d p b q : ℕ) (normY ε : ℝ) : ℝ :=
  (1 - stabilityExponent b q) * (d : ℝ) -
    ((d : ℝ) / (((b : ℝ) + (q : ℝ)) * Real.logb 2 (p : ℝ))) *
      Real.logb 2 ((normY + ε) / Real.sqrt (d : ℝ))

/-!
## 2. Conditional Single-Layer Rank Lower Bounds
-/

/-- **Single-Layer Conditional Rank Floor:**
For any `0 < d`, `Y Yinv` with `Yinv * Y = 1`, and `chk : QuantizedModularCheck Y p b q ε`
satisfying `frobNorm (Yinv * chk.L) < 1`, the complex rank of `chk.Z` obeys
`certifiedRankFloor d p b q (frobNorm Y) ε ≤ chk.Z.rank` independently of `‖chk.G_int‖_F`
(with `p^q` in rescaled units and `p^{b+q}` modulo encoded integers `Z_int`). -/
theorem certified_rank_floor_single_layer
    {d p b q : ℕ} (hd : 0 < d) (Y Yinv : Matrix (Fin d) (Fin d) ℂ)
    (hinv : Yinv * Y = 1) (ε : ℝ)
    (chk : QuantizedModularCheck Y p b q ε)
    (hL_inv : frobNorm (Yinv * chk.L) < 1) :
    certifiedRankFloor d p b q (frobNorm Y) ε ≤ (chk.Z.rank : ℝ) := by
  classical
  have hp := chk.hp
  have hq := chk.hq
  have hp_gt1 : (1 : ℝ) < (p : ℝ) := by exact_mod_cast hp.one_lt
  have hpC_ne : (p : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr hp.ne_zero
  have hpR_pos : (0 : ℝ) < (p : ℝ) := lt_trans zero_lt_one hp_gt1
  have hZ_eq : chk.Z = ((p : ℂ) ^ (-(b : ℤ))) • (chk.Z_int.map (Int.castRingHom ℂ)) := rfl
  have hAC_rank : (chk.Z_int.map (Int.castRingHom ℂ)).rank = chk.Z.rank := by
    have hsm1 : chk.Z = ((p : ℂ) ^ (-(b : ℤ)) • (1 : Matrix (Fin d) (Fin d) ℂ)) *
        (chk.Z_int.map (Int.castRingHom ℂ)) := by
      rw [hZ_eq, Matrix.smul_mul, Matrix.one_mul]
    rw [hsm1]
    have h1 : (((p : ℂ) ^ (-(b : ℤ)) • (1 : Matrix (Fin d) (Fin d) ℂ)) *
        chk.Z_int.map (Int.castRingHom ℂ)).rank ≤ (chk.Z_int.map (Int.castRingHom ℂ)).rank :=
      Matrix.rank_mul_le_right _ _
    have h2 : (chk.Z_int.map (Int.castRingHom ℂ)).rank ≤
        (((p : ℂ) ^ (-(b : ℤ)) • (1 : Matrix (Fin d) (Fin d) ℂ)) *
          chk.Z_int.map (Int.castRingHom ℂ)).rank := by
      have hback : ((p : ℂ) ^ (b : ℤ) • (1 : Matrix (Fin d) (Fin d) ℂ)) *
          (((p : ℂ) ^ (-(b : ℤ)) • (1 : Matrix (Fin d) (Fin d) ℂ)) *
            chk.Z_int.map (Int.castRingHom ℂ)) = chk.Z_int.map (Int.castRingHom ℂ) := by
        rw [← Matrix.mul_assoc, Matrix.smul_mul, Matrix.mul_smul, Matrix.one_mul, ← smul_assoc,
          smul_eq_mul, ← zpow_add₀ hpC_ne, add_neg_cancel, zpow_zero, one_smul, Matrix.one_mul]
      calc (chk.Z_int.map (Int.castRingHom ℂ)).rank
          = (((p : ℂ) ^ (b : ℤ) • (1 : Matrix (Fin d) (Fin d) ℂ)) *
              (((p : ℂ) ^ (-(b : ℤ)) • (1 : Matrix (Fin d) (Fin d) ℂ)) *
                chk.Z_int.map (Int.castRingHom ℂ))).rank := by rw [hback]
        _ ≤ (((p : ℂ) ^ (-(b : ℤ)) • (1 : Matrix (Fin d) (Fin d) ℂ)) *
              chk.Z_int.map (Int.castRingHom ℂ)).rank := Matrix.rank_mul_le_right _ _
    exact (le_antisymm h1 h2).symm
  obtain ⟨P, Pinv, Zrows, hPPinv, hZ_card, hZ_zero⟩ := int_matrix_unimodular_annihilate_rows chk.Z_int
  let rNat : ℕ := (chk.Z_int.map (Int.castRingHom ℂ)).rank
  have hrNat_eq : rNat = chk.Z.rank := hAC_rank
  have hrNat_le : rNat ≤ d := by
    calc rNat ≤ Fintype.card (Fin d) := Matrix.rank_le_card_height _
      _ = d := Fintype.card_fin d
  let P_C : Matrix (Fin d) (Fin d) ℂ := P.map (Int.castRingHom ℂ)
  let Pinv_C : Matrix (Fin d) (Fin d) ℂ := Pinv.map (Int.castRingHom ℂ)
  have hP_C_inv : P_C * Pinv_C = 1 := by
    have hm := congrArg (Matrix.map · (Int.castRingHom ℂ)) hPPinv
    change Matrix.map P (Int.castRingHom ℂ) * Matrix.map Pinv (Int.castRingHom ℂ) = 1
    rw [← Matrix.map_mul, hm, Matrix.map_one _ (map_zero _) (map_one _)]
  have hP_C_det_ne : P_C.det ≠ 0 := by
    intro h0
    have h1 := congrArg Matrix.det hP_C_inv
    rw [Matrix.det_mul, h0, zero_mul, Matrix.det_one] at h1
    exact zero_ne_one h1
  let W : Matrix (Fin d) (Fin d) ℂ := P_C * (Y - chk.L)
  let scaleVec : Fin d → ℂ := fun i =>
    if i ∈ Zrows then (p : ℂ) ^ (-(q : ℤ)) else (p : ℂ) ^ (b : ℤ)
  let W_int : Matrix (Fin d) (Fin d) ℤ := fun i j =>
    if i ∈ Zrows then (P * chk.G_int) i j
    else (p : ℤ) ^ (b + q) * (P * chk.G_int) i j + (P * chk.Z_int) i j
  have hYL_split : Y - chk.L = ((p : ℂ) ^ (-(b : ℤ))) • (chk.Z_int.map (Int.castRingHom ℂ)) +
      ((p : ℂ) ^ (q : ℕ)) • (chk.G_int.map (Int.castRingHom ℂ)) := by
    have h := chk.hdecomp
    simp only [h, add_sub_cancel_right]
  have hscaled_eq : Matrix.diagonal scaleVec * W = W_int.map (Int.castRingHom ℂ) := by
    ext i j
    rw [Matrix.diagonal_mul]
    have hW_split : W = ((p : ℂ) ^ (-(b : ℤ))) • ((P * chk.Z_int).map (Int.castRingHom ℂ)) +
        ((p : ℂ) ^ (q : ℕ)) • ((P * chk.G_int).map (Int.castRingHom ℂ)) := by
      dsimp [W, P_C]
      rw [hYL_split, Matrix.mul_add, Matrix.mul_smul, Matrix.mul_smul]
      change (p : ℂ) ^ (-(b : ℤ)) • (Matrix.map P (Int.castRingHom ℂ) * Matrix.map chk.Z_int (Int.castRingHom ℂ)) +
          (p : ℂ) ^ q • (Matrix.map P (Int.castRingHom ℂ) * Matrix.map chk.G_int (Int.castRingHom ℂ)) =
        (p : ℂ) ^ (-(b : ℤ)) • Matrix.map (P * chk.Z_int) (Int.castRingHom ℂ) +
          (p : ℂ) ^ q • Matrix.map (P * chk.G_int) (Int.castRingHom ℂ)
      rw [← Matrix.map_mul, ← Matrix.map_mul]
    rw [hW_split]
    by_cases hi : i ∈ Zrows
    · have hPA0 : (P * chk.Z_int) i j = 0 := hZ_zero i hi j
      rw [Matrix.map_apply]
      dsimp only [W_int]
      rw [ite_eq_left hi]
      simp only [scaleVec, hi, ↓reduceIte, Matrix.add_apply, Matrix.smul_apply,
        Matrix.map_apply, Int.coe_castRingHom, smul_eq_mul, hPA0, Int.cast_zero, mul_zero,
        zero_add]
      have hzpow : (p : ℂ) ^ (-(q : ℤ)) * (p : ℂ) ^ (q : ℕ) = 1 := by
        rw [← zpow_natCast (p : ℂ) q, ← zpow_add₀ hpC_ne, neg_add_cancel, zpow_zero]
      calc (p : ℂ) ^ (-(q : ℤ)) * ((p : ℂ) ^ (q : ℕ) * ((P * chk.G_int) i j : ℂ))
          = ((p : ℂ) ^ (-(q : ℤ)) * (p : ℂ) ^ (q : ℕ)) * ((P * chk.G_int) i j : ℂ) := by ring
        _ = ((P * chk.G_int) i j : ℂ) := by rw [hzpow, one_mul]
    · rw [Matrix.map_apply]
      dsimp only [W_int]
      rw [ite_eq_right hi]
      simp only [scaleVec, hi, ↓reduceIte, Matrix.add_apply, Matrix.smul_apply,
        Matrix.map_apply, Int.coe_castRingHom, smul_eq_mul]
      have hb_eq : (p : ℂ) ^ (b : ℤ) * (p : ℂ) ^ (-(b : ℤ)) = 1 := by
        rw [← zpow_add₀ hpC_ne, add_neg_cancel, zpow_zero]
      have hbq_eq : (p : ℂ) ^ (b : ℤ) * (p : ℂ) ^ (q : ℕ) = (p : ℂ) ^ (b + q) := by
        rw [← zpow_natCast (p : ℂ) q, ← zpow_natCast (p : ℂ) (b + q),
          ← zpow_add₀ hpC_ne, Nat.cast_add]
      rw [mul_add, ← mul_assoc, hb_eq, one_mul, ← mul_assoc, hbq_eq]
      push_cast
      ring
  let k : ℤ := W_int.det
  have hk_det : (Matrix.diagonal scaleVec).det * W.det = (k : ℂ) := by
    have hdet := congrArg Matrix.det hscaled_eq
    have hdet_map : (W_int.map (Int.castRingHom ℂ)).det = (k : ℂ) :=
      (RingHom.map_det (Int.castRingHom ℂ) W_int).symm
    rw [Matrix.det_mul, hdet_map] at hdet
    exact hdet
  have hYL_det_ne : (Y - chk.L).det ≠ 0 :=
    det_sub_ne_zero_of_inv_mul_frob_lt_one Y Yinv chk.L hinv hL_inv
  have hk_ne0 : k ≠ 0 := by
    intro hk0
    have hW_ne : W.det ≠ 0 := by
      dsimp [W]; rw [Matrix.det_mul]; exact mul_ne_zero hP_C_det_ne hYL_det_ne
    have hdiag_ne : (Matrix.diagonal scaleVec).det ≠ 0 := by
      rw [Matrix.det_diagonal]
      refine Finset.prod_ne_zero_iff.mpr fun i _ => ?_
      dsimp [scaleVec]
      split_ifs <;> positivity
    rw [hk0, Int.cast_zero] at hk_det
    exact absurd hk_det (mul_ne_zero hdiag_ne hW_ne)
  have hk_norm_ge1 : (1 : ℝ) ≤ ‖(k : ℂ)‖ := by
    have h1 : (1 : ℤ) ≤ |k| := Int.one_le_abs hk_ne0
    have h1R : (1 : ℝ) ≤ |(k : ℝ)| := by exact_mod_cast h1
    simpa using h1R
  have hP_norm : ‖P_C.det‖ = 1 := by
    have hPu : IsUnit P.det := by
      have hm := congrArg Matrix.det hPPinv
      rw [Matrix.det_mul, Matrix.det_one] at hm
      exact isUnit_iff_exists_inv.mpr ⟨Pinv.det, hm⟩
    have hmap : P_C.det = (P.det : ℂ) := (RingHom.map_det (Int.castRingHom ℂ) P).symm
    rw [hmap]
    rcases Int.isUnit_iff.mp hPu with h1 | hm1
    · simp [h1]
    · simp [hm1]
  have hdiag_prod : ‖(Matrix.diagonal scaleVec).det‖ =
      (p : ℝ) ^ ((b : ℝ) * (rNat : ℝ) - (q : ℝ) * ((d - rNat : ℕ) : ℝ)) := by
    rw [Matrix.det_diagonal]
    have h_exp : (∏ i : Fin d, scaleVec i) =
        (p : ℂ) ^ (∑ i : Fin d, if i ∈ Zrows then -(q : ℤ) else (b : ℤ)) := by
      have hterm : ∀ i : Fin d, scaleVec i =
          (p : ℂ) ^ (if i ∈ Zrows then -(q : ℤ) else (b : ℤ)) := fun i => by
        dsimp [scaleVec]; split_ifs <;> rfl
      simp_rw [hterm]
      clear hterm
      induction (Finset.univ : Finset (Fin d)) using Finset.induction_on with
      | empty => simp
      | insert a s ha ih => rw [Finset.prod_insert ha, Finset.sum_insert ha, ih, zpow_add₀ hpC_ne]
    rw [h_exp]
    have hnorm_zpow : ∀ z : ℤ, ‖(p : ℂ) ^ z‖ = (p : ℝ) ^ (z : ℝ) := fun z => by
      rw [norm_zpow, Complex.norm_natCast, Real.rpow_intCast]
    rw [hnorm_zpow]
    congr 1
    have hcomp_card : (Finset.univ \ Zrows).card = rNat := by
      rw [Finset.card_sdiff_of_subset (Finset.subset_univ Zrows), Finset.card_univ, Fintype.card_fin,
        hZ_card]
      omega
    have hsum_split : (∑ i : Fin d, if i ∈ Zrows then -(q : ℤ) else (b : ℤ)) =
        ((b : ℤ) * (rNat : ℤ) - (q : ℤ) * ((d - rNat : ℕ) : ℤ)) := by
      have h1 : (∑ i : Fin d, if i ∈ Zrows then -(q : ℤ) else (b : ℤ)) =
          (∑ _i ∈ Zrows, -(q : ℤ)) + ∑ _i ∈ Finset.univ \ Zrows, (b : ℤ) := by
        rw [← Finset.sum_filter_add_sum_filter_not Finset.univ (· ∈ Zrows)]
        congr 1
        · rw [Finset.filter_mem_eq_inter, Finset.univ_inter]
          exact Finset.sum_congr rfl fun i hi => ite_eq_left hi
        · have hf : Finset.univ.filter (· ∉ Zrows) = Finset.univ \ Zrows := by ext i; simp
          rw [hf]
          exact Finset.sum_congr rfl fun i hi => ite_eq_right (Finset.mem_sdiff.mp hi).2
      rw [h1, Finset.sum_const, Finset.sum_const, hZ_card, hcomp_card, nsmul_eq_mul, nsmul_eq_mul]
      ring
    rw [hsum_split]
    push_cast
    ring
  have hd_pos : (0 : ℝ) < (d : ℝ) := Nat.cast_pos.mpr hd
  have hsqrt_pos : (0 : ℝ) < Real.sqrt (d : ℝ) := Real.sqrt_pos.mpr hd_pos
  have hfrob_YL_le : frobNorm (Y - chk.L) ≤ frobNorm Y + ε := by
    linarith [frobNorm_sub_le Y chk.L, chk.hL]
  have hYL_pos : 0 < frobNorm (Y - chk.L) := by
    by_contra hle
    have h0 : frobNorm (Y - chk.L) = 0 := le_antisymm (not_lt.mp hle) (frobNorm_nonneg _)
    have hdet_le := norm_det_le_frob_div_sqrt_pow hd (Y - chk.L)
    rw [h0, zero_div, zero_pow hd.ne'] at hdet_le
    have hnorm0 : ‖(Y - chk.L).det‖ = 0 := le_antisymm hdet_le (norm_nonneg _)
    exact hYL_det_ne (norm_eq_zero.mp hnorm0)
  have hYE_pos : 0 < frobNorm Y + ε := lt_of_lt_of_le hYL_pos hfrob_YL_le
  have hnorm_det_bd : ‖(Y - chk.L).det‖ ≤ ((frobNorm Y + ε) / Real.sqrt (d : ℝ)) ^ d := by
    have h1 := norm_det_le_frob_div_sqrt_pow hd (Y - chk.L)
    have h2 : frobNorm (Y - chk.L) / Real.sqrt (d : ℝ) ≤ (frobNorm Y + ε) / Real.sqrt (d : ℝ) :=
      div_le_div_of_nonneg_right hfrob_YL_le hsqrt_pos.le
    exact h1.trans (pow_le_pow_left₀ (div_nonneg (frobNorm_nonneg _) hsqrt_pos.le) h2 d)
  have hnorm_k_le : ‖(k : ℂ)‖ ≤
      (p : ℝ) ^ ((b : ℝ) * (rNat : ℝ) - (q : ℝ) * ((d - rNat : ℕ) : ℝ)) *
        ((frobNorm Y + ε) / Real.sqrt (d : ℝ)) ^ d := by
    rw [← hk_det, norm_mul, hdiag_prod]
    have hW_norm : ‖W.det‖ = ‖(Y - chk.L).det‖ := by
      dsimp [W]; rw [Matrix.det_mul, norm_mul, hP_norm, one_mul]
    rw [hW_norm]
    exact mul_le_mul_of_nonneg_left hnorm_det_bd (Real.rpow_nonneg hpR_pos.le _)
  have h_ineq_prod : (1 : ℝ) ≤
      (p : ℝ) ^ ((b : ℝ) * (rNat : ℝ) - (q : ℝ) * ((d - rNat : ℕ) : ℝ)) *
        ((frobNorm Y + ε) / Real.sqrt (d : ℝ)) ^ d :=
    hk_norm_ge1.trans hnorm_k_le
  have hlogp_pos : 0 < Real.logb 2 (p : ℝ) := Real.logb_pos (by norm_num) hp_gt1
  have h_ratio_pos : 0 < (frobNorm Y + ε) / Real.sqrt (d : ℝ) := div_pos hYE_pos hsqrt_pos
  have hppow_pos : 0 < (p : ℝ) ^ ((b : ℝ) * (rNat : ℝ) - (q : ℝ) * ((d - rNat : ℕ) : ℝ)) :=
    Real.rpow_pos_of_pos hpR_pos _
  have hlog_le : (0 : ℝ) ≤
      ((b : ℝ) * (rNat : ℝ) - (q : ℝ) * ((d - rNat : ℕ) : ℝ)) * Real.logb 2 (p : ℝ) +
      (d : ℝ) * Real.logb 2 ((frobNorm Y + ε) / Real.sqrt (d : ℝ)) := by
    have hlogb := Real.logb_le_logb_of_le (b := 2) (by norm_num) (by norm_num : (0 : ℝ) < 1) h_ineq_prod
    rw [Real.logb_one, Real.logb_mul hppow_pos.ne' (pow_ne_zero d h_ratio_pos.ne'),
      Real.logb_rpow_eq_mul_logb_of_pos hpR_pos, Real.logb_pow] at hlogb
    exact hlogb
  have hsub_cast : ((d - rNat : ℕ) : ℝ) = (d : ℝ) - (rNat : ℝ) := Nat.cast_sub hrNat_le
  have hbq_pos : (0 : ℝ) < (b : ℝ) + (q : ℝ) := by
    have hq_pos : (0 : ℝ) < (q : ℝ) := Nat.cast_pos.mpr hq
    linarith [Nat.cast_nonneg (α := ℝ) b]
  have hden_pos : 0 < ((b : ℝ) + (q : ℝ)) * Real.logb 2 (p : ℝ) := mul_pos hbq_pos hlogp_pos
  rw [hsub_cast] at hlog_le
  have hlin : ((q : ℝ) * (d : ℝ) - ((b : ℝ) + (q : ℝ)) * (rNat : ℝ)) * Real.logb 2 (p : ℝ) ≤
      (d : ℝ) * Real.logb 2 ((frobNorm Y + ε) / Real.sqrt (d : ℝ)) := by
    linarith
  have hdiv := div_le_div_of_nonneg_right hlin hden_pos.le
  have hlhs_eq : (((q : ℝ) * (d : ℝ) - ((b : ℝ) + (q : ℝ)) * (rNat : ℝ)) * Real.logb 2 (p : ℝ)) /
      (((b : ℝ) + (q : ℝ)) * Real.logb 2 (p : ℝ)) =
      (1 - stabilityExponent b q) * (d : ℝ) - (rNat : ℝ) := by
    dsimp [stabilityExponent]
    field_simp [hbq_pos.ne', hlogp_pos.ne']
    ring
  have hrhs_eq : ((d : ℝ) * Real.logb 2 ((frobNorm Y + ε) / Real.sqrt (d : ℝ))) /
      (((b : ℝ) + (q : ℝ)) * Real.logb 2 (p : ℝ)) =
      ((d : ℝ) / (((b : ℝ) + (q : ℝ)) * Real.logb 2 (p : ℝ))) *
        Real.logb 2 ((frobNorm Y + ε) / Real.sqrt (d : ℝ)) := by
    ring
  rw [hlhs_eq, hrhs_eq] at hdiv
  dsimp [certifiedRankFloor]
  rw [← hrNat_eq]
  linarith

/-- Identity specialization `Y = 1`, `ε < 1`:
`(1 - b/(b+q)) * d - (d / ((b+q) * log₂ p)) * log₂(1 + ε / √d) ≤ chk.Z.rank`. -/
theorem certified_rank_floor_identity
    {d p b q : ℕ} (hd : 0 < d) {ε : ℝ} (hε : ε < 1)
    (chk : QuantizedModularCheck (1 : Matrix (Fin d) (Fin d) ℂ) p b q ε) :
    (1 - stabilityExponent b q) * (d : ℝ) -
      ((d : ℝ) / (((b : ℝ) + (q : ℝ)) * Real.logb 2 (p : ℝ))) *
        Real.logb 2 (1 + ε / Real.sqrt (d : ℝ)) ≤ (chk.Z.rank : ℝ) := by
  have hL_inv : frobNorm ((1 : Matrix (Fin d) (Fin d) ℂ) * chk.L) < 1 := by
    rw [Matrix.one_mul]
    exact lt_of_le_of_lt chk.hL hε
  have hbd := certified_rank_floor_single_layer hd 1 1 (Matrix.one_mul 1) ε chk hL_inv
  have hsqrt_pos : (0 : ℝ) < Real.sqrt (d : ℝ) := Real.sqrt_pos.mpr (Nat.cast_pos.mpr hd)
  have h1 : (frobNorm (1 : Matrix (Fin d) (Fin d) ℂ) + ε) / Real.sqrt (d : ℝ) =
      1 + ε / Real.sqrt (d : ℝ) := by
    rw [frobNorm_one, add_div, div_self hsqrt_pos.ne']
  dsimp only [certifiedRankFloor] at hbd
  rw [h1] at hbd
  exact hbd

private lemma rank_submatrix_le {m n d₁ d₂ : ℕ}
    (A : Matrix (Fin m) (Fin n) ℂ) (r : Fin d₁ → Fin m) (c : Fin d₂ → Fin n) :
    (A.submatrix r c).rank ≤ A.rank := by
  classical
  let Qrow : Matrix (Fin d₁) (Fin m) ℂ := fun i k => if k = r i then 1 else 0
  let Qcol : Matrix (Fin n) (Fin d₂) ℂ := fun k j => if c j = k then 1 else 0
  have hfact : A.submatrix r c = Qrow * A * Qcol := by
    ext i j
    rw [Matrix.mul_apply, Matrix.submatrix_apply]
    have hmul : ∀ k : Fin n, (Qrow * A) i k = A (r i) k := by
      intro k
      rw [Matrix.mul_apply, Finset.sum_eq_single (r i)]
      · simp [Qrow]
      · intro s _ hs; simp [Qrow, hs]
      · intro hm; exact absurd (Finset.mem_univ _) hm
    simp_rw [hmul]
    rw [Finset.sum_eq_single (c j)]
    · simp [Qcol]
    · intro k _ hk; simp [Qcol, Ne.symm hk]
    · intro hm; exact absurd (Finset.mem_univ _) hm
  rw [hfact]
  exact (Matrix.rank_mul_le_left _ _).trans (Matrix.rank_mul_le_right _ _)

/-- **Rectangular Coordinate-Submatrix Rank Floor:**
If an arbitrary `m × n` target `Y` contains a `d × d` coordinate submatrix
`Y_sub = Y.submatrix rowEmb colEmb` (obtained by selecting rows and columns) with left inverse
`Yinv` satisfying `frobNorm Yinv * ε < 1`, then any `chk : QuantizedModularCheck Y p b q ε`
satisfies `certifiedRankFloor d p b q (frobNorm Y_sub) ε ≤ chk.Z.rank`. -/
theorem certified_rank_floor_rectangular
    {m n d p b q : ℕ} (hd : 0 < d) (Y : Matrix (Fin m) (Fin n) ℂ)
    (rowEmb : Fin d ↪ Fin m) (colEmb : Fin d ↪ Fin n)
    (Yinv : Matrix (Fin d) (Fin d) ℂ)
    (hinv : Yinv * (Y.submatrix rowEmb colEmb) = 1)
    {ε : ℝ} (hε : frobNorm Yinv * ε < 1)
    (chk : QuantizedModularCheck Y p b q ε) :
    certifiedRankFloor d p b q (frobNorm (Y.submatrix rowEmb colEmb)) ε ≤ (chk.Z.rank : ℝ) := by
  let subChk : QuantizedModularCheck (Y.submatrix rowEmb colEmb) p b q ε :=
    { hp := chk.hp
      hq := chk.hq
      Z_int := chk.Z_int.submatrix rowEmb colEmb
      G_int := chk.G_int.submatrix rowEmb colEmb
      L := chk.L.submatrix rowEmb colEmb
      hdecomp := by
        ext i j
        have h := congrFun (congrFun chk.hdecomp (rowEmb i)) (colEmb j)
        simpa [Matrix.submatrix_apply, Matrix.add_apply, Matrix.smul_apply, smul_eq_mul] using h
      hL := (frobNorm_submatrix_le rowEmb colEmb chk.L).trans chk.hL }
  have hLinv : frobNorm (Yinv * subChk.L) < 1 := by
    calc frobNorm (Yinv * subChk.L)
        ≤ frobNorm Yinv * frobNorm subChk.L := frobNorm_mul_le Yinv subChk.L
      _ ≤ frobNorm Yinv * ε := mul_le_mul_of_nonneg_left subChk.hL (frobNorm_nonneg Yinv)
      _ < 1 := hε
  have hsub := certified_rank_floor_single_layer hd (Y.submatrix rowEmb colEmb) Yinv hinv ε subChk hLinv
  have hrank : subChk.Z.rank ≤ chk.Z.rank := by
    have hZsub : subChk.Z = chk.Z.submatrix rowEmb colEmb := by
      ext i j
      simp [QuantizedModularCheck.Z, subChk, Matrix.submatrix_apply, smul_eq_mul]
    rw [hZsub]
    exact rank_submatrix_le chk.Z rowEmb colEmb
  exact hsub.trans (by exact_mod_cast hrank)

/-!
## 3. Constructive Low-Rank Spoofing Attacks (Necessity of Scale Bound `b`)
-/

/-- **Underconstrained Scale Spoofing Attack:**
If the verifier does not cap fixed-point scale `b`, for ANY `2 ≤ d`, prime `p`, `0 < q`, and `0 < ε`,
there exist a finite fixed-point precision `b` and a matrix `Z ∈ p^{-b} ℤ^{d × d}` with exact
complex rank **`1`** that passes `QuantizedModularCheck` against `I_d`! -/
theorem underconstrained_scale_rank_spoof
    {d p q : ℕ} (hd : 2 ≤ d) (hp : Nat.Prime p) (hq : 0 < q) {ε : ℝ} (hε : 0 < ε) :
    ∃ (b : ℕ) (chk : QuantizedModularCheck (1 : Matrix (Fin d) (Fin d) ℂ) p b q ε),
      chk.Z.rank = 1 := by
  obtain ⟨m, hm⟩ := exists_nat_gt ((d : ℝ) / ε)
  have hm_pos : 0 < m := by
    by_contra h0
    have hm0 : m = 0 := by omega
    subst hm0
    have h1 : (0 : ℝ) < (d : ℝ) / ε := div_pos (by exact_mod_cast (by omega : 0 < d)) hε
    linarith
  let k : ℕ := max q m
  have hkq : q ≤ k := le_max_left q m
  have hkm : m ≤ k := le_max_right q m
  let b : ℕ := (d - 1) * k
  let Z_int : Matrix (Fin d) (Fin d) ℤ := fun i j =>
    if i.val ≤ j.val then (p : ℤ) ^ (b + k * (j.val - i.val))
    else (p : ℤ) ^ (b - k * (i.val - j.val))
  let G_int : Matrix (Fin d) (Fin d) ℤ := fun i j =>
    if i.val < j.val then -((p : ℤ) ^ (k * (j.val - i.val) - q)) else 0
  let L : Matrix (Fin d) (Fin d) ℂ := fun i j =>
    if j.val < i.val then -((p : ℂ) ^ (-( (k * (i.val - j.val) : ℕ) : ℤ))) else 0
  have hpC_ne : (p : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr hp.ne_zero
  have hZ_entry : ∀ i j : Fin d,
      ((p : ℂ) ^ (-(b : ℤ))) * (Z_int i j : ℂ) =
        (p : ℂ) ^ (-( (k * i.val : ℕ) : ℤ)) * (p : ℂ) ^ ((k * j.val : ℕ) : ℤ) := by
    intro i j
    dsimp [Z_int]
    by_cases hij : i.val ≤ j.val
    · rw [ite_eq_left hij]
      push_cast
      rw [← zpow_natCast (p : ℂ) (b + k * (j.val - i.val)), ← zpow_add₀ hpC_ne,
        ← zpow_add₀ hpC_ne]
      congr 1
      have hsub : ((j.val - i.val : ℕ) : ℤ) = (j.val : ℤ) - (i.val : ℤ) := Int.ofNat_sub hij
      push_cast
      rw [hsub]
      ring
    · have hji : j.val < i.val := by omega
      have hle_b : k * (i.val - j.val) ≤ b := by
        have hij_le : i.val - j.val ≤ d - 1 := by omega
        dsimp [b]
        exact (Nat.mul_le_mul_left k hij_le).trans_eq (mul_comm k (d - 1))
      rw [ite_eq_right hij]
      push_cast
      rw [← zpow_natCast (p : ℂ) (b - k * (i.val - j.val)), ← zpow_add₀ hpC_ne,
        ← zpow_add₀ hpC_ne]
      congr 1
      have hsub1 : ((b - k * (i.val - j.val) : ℕ) : ℤ) = (b : ℤ) - ((k * (i.val - j.val) : ℕ) : ℤ) :=
        Int.ofNat_sub hle_b
      have hsub2 : ((i.val - j.val : ℕ) : ℤ) = (i.val : ℤ) - (j.val : ℤ) := Int.ofNat_sub hji.le
      rw [hsub1]
      push_cast
      rw [hsub2]
      ring
  have hdecomp : (1 : Matrix (Fin d) (Fin d) ℂ) =
      ((p : ℂ) ^ (-(b : ℤ))) • (Z_int.map (Int.castRingHom ℂ)) +
      ((p : ℂ) ^ (q : ℕ)) • (G_int.map (Int.castRingHom ℂ)) + L := by
    ext i j
    simp only [Matrix.add_apply, Matrix.smul_apply, Matrix.map_apply, Int.coe_castRingHom,
      smul_eq_mul, hZ_entry i j]
    rcases lt_trichotomy i.val j.val with hij | hij | hji
    · have h1_ij : (1 : Matrix (Fin d) (Fin d) ℂ) i j = 0 := Matrix.one_apply_ne (Fin.ne_of_lt hij)
      have hL_ij : L i j = 0 := ite_eq_right (by omega)
      have hG_ij : G_int i j = -((p : ℤ) ^ (k * (j.val - i.val) - q)) := ite_eq_left hij
      have hdiff_ge : q ≤ k * (j.val - i.val) := by
        have h1 : 1 ≤ j.val - i.val := by omega
        calc q ≤ k := hkq
          _ = k * 1 := (mul_one k).symm
          _ ≤ k * (j.val - i.val) := Nat.mul_le_mul_left k h1
      rw [h1_ij, hL_ij, hG_ij, add_zero]
      have hGcast : (p : ℂ) ^ (q : ℕ) * ((-((p : ℤ) ^ (k * (j.val - i.val) - q)) : ℤ) : ℂ) =
          -((p : ℂ) ^ ((q : ℤ) + ((k * (j.val - i.val) - q : ℕ) : ℤ))) := by
        push_cast
        rw [← zpow_natCast (p : ℂ) q, ← zpow_natCast (p : ℂ) (k * (j.val - i.val) - q),
          mul_neg, ← zpow_add₀ hpC_ne]
      have hZcomb : (p : ℂ) ^ (-((k * i.val : ℕ) : ℤ)) * (p : ℂ) ^ ((k * j.val : ℕ) : ℤ) =
          (p : ℂ) ^ (-((k * i.val : ℕ) : ℤ) + ((k * j.val : ℕ) : ℤ)) :=
        (zpow_add₀ hpC_ne _ _).symm
      rw [hGcast, hZcomb]
      have h_exp : -((k * i.val : ℕ) : ℤ) + ((k * j.val : ℕ) : ℤ) =
          (q : ℤ) + ((k * (j.val - i.val) - q : ℕ) : ℤ) := by
        have hsub1 : ((k * (j.val - i.val) - q : ℕ) : ℤ) = ((k * (j.val - i.val) : ℕ) : ℤ) - (q : ℤ) :=
          Int.ofNat_sub hdiff_ge
        have hsub2 : ((j.val - i.val : ℕ) : ℤ) = (j.val : ℤ) - (i.val : ℤ) := Int.ofNat_sub hij.le
        rw [hsub1]
        push_cast
        rw [hsub2]
        ring
      rw [h_exp, add_neg_cancel]
    · have hij' : i = j := Fin.ext hij
      subst hij'
      have hG_ij : G_int i i = 0 := ite_eq_right (by omega)
      have hL_ij : L i i = 0 := ite_eq_right (by omega)
      rw [Matrix.one_apply_eq, hG_ij, hL_ij, Int.cast_zero, mul_zero, add_zero, add_zero,
        ← zpow_add₀ hpC_ne, neg_add_cancel, zpow_zero]
    · have h1_ij : (1 : Matrix (Fin d) (Fin d) ℂ) i j = 0 := Matrix.one_apply_ne (Fin.ne_of_lt hji).symm
      have hG_ij : G_int i j = 0 := ite_eq_right (by omega)
      have hL_ij : L i j = -((p : ℂ) ^ (-( (k * (i.val - j.val) : ℕ) : ℤ))) := ite_eq_left hji
      rw [h1_ij, hG_ij, hL_ij, Int.cast_zero, mul_zero, add_zero, ← zpow_add₀ hpC_ne]
      have h_exp : -((k * i.val : ℕ) : ℤ) + ((k * j.val : ℕ) : ℤ) = -((k * (i.val - j.val) : ℕ) : ℤ) := by
        have hsub : ((i.val - j.val : ℕ) : ℤ) = (i.val : ℤ) - (j.val : ℤ) := Int.ofNat_sub hji.le
        push_cast
        rw [hsub]
        ring
      rw [h_exp, add_neg_cancel]
  have hpk_bound : (p : ℝ) ^ (-(k : ℤ)) ≤ ε / (d : ℝ) := by
    have hd_pos : (0 : ℝ) < (d : ℝ) := by exact_mod_cast (by omega : 0 < d)
    have hp_ge2 : (2 : ℕ) ≤ p := hp.two_le
    have hpk_ge_k : k < p ^ k := by
      calc k < 2 ^ k := Nat.lt_two_pow_self
        _ ≤ p ^ k := Nat.pow_le_pow_left hp_ge2 k
    have hpk_R : (d : ℝ) / ε < (p : ℝ) ^ k := by
      calc (d : ℝ) / ε < (m : ℝ) := hm
        _ ≤ (k : ℝ) := by exact_mod_cast hkm
        _ < ((p ^ k : ℕ) : ℝ) := by exact_mod_cast hpk_ge_k
        _ = (p : ℝ) ^ k := by push_cast; rfl
    rw [zpow_neg, zpow_natCast, inv_eq_one_div, div_le_div_iff₀ (by positivity) hd_pos]
    rw [div_lt_iff₀ hε] at hpk_R
    linarith
  have hL_frob : frobNorm L ≤ ε := by
    have hpt_le : ∀ i j : Fin d, ‖L i j‖ ^ 2 ≤ ((p : ℝ) ^ (-(k : ℤ))) ^ 2 := by
      intro i j
      dsimp [L]
      by_cases hji : j.val < i.val
      · rw [ite_eq_left hji, norm_neg, norm_zpow, Complex.norm_natCast]
        have hdiff : 1 ≤ i.val - j.val := by omega
        have hk_le : (k : ℤ) ≤ ((k * (i.val - j.val) : ℕ) : ℤ) := by
          have : k ≤ k * (i.val - j.val) := Nat.le_mul_of_pos_right k hdiff
          exact_mod_cast this
        have hp_le : (p : ℝ) ^ (-((k * (i.val - j.val) : ℕ) : ℤ)) ≤ (p : ℝ) ^ (-(k : ℤ)) :=
          zpow_le_zpow_right₀ (by exact_mod_cast hp.one_le : (1 : ℝ) ≤ p) (by linarith)
        exact pow_le_pow_left₀ (zpow_nonneg (by positivity) _) hp_le 2
      · rw [ite_eq_right hji, norm_zero, zero_pow two_ne_zero]
        exact sq_nonneg _
    have hsum_sq : ∑ i : Fin d, ∑ j : Fin d, ‖L i j‖ ^ 2 ≤ ((d : ℝ) * (p : ℝ) ^ (-(k : ℤ))) ^ 2 := by
      calc ∑ i : Fin d, ∑ j : Fin d, ‖L i j‖ ^ 2
          ≤ ∑ _i : Fin d, ∑ _j : Fin d, ((p : ℝ) ^ (-(k : ℤ))) ^ 2 :=
            Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => hpt_le i j
        _ = ((d : ℝ) * (p : ℝ) ^ (-(k : ℤ))) ^ 2 := by
            simp [Finset.sum_const, nsmul_eq_mul]; ring
    have hd_pos : (0 : ℝ) < (d : ℝ) := by exact_mod_cast (by omega : 0 < d)
    have hmul_le : (d : ℝ) * (p : ℝ) ^ (-(k : ℤ)) ≤ ε := by
      calc (d : ℝ) * (p : ℝ) ^ (-(k : ℤ))
          ≤ (d : ℝ) * (ε / (d : ℝ)) := mul_le_mul_of_nonneg_left hpk_bound hd_pos.le
        _ = ε := mul_div_cancel₀ ε hd_pos.ne'
    exact (Real.sqrt_le_iff.mpr ⟨hε.le, hsum_sq.trans (pow_le_pow_left₀ (by positivity) hmul_le 2)⟩)
  let chk : QuantizedModularCheck (1 : Matrix (Fin d) (Fin d) ℂ) p b q ε :=
    ⟨hp, hq, Z_int, G_int, L, hdecomp, hL_frob⟩
  refine ⟨b, chk, ?_⟩
  let uMat : Matrix (Fin d) (Fin 1) ℂ := fun i _ => (p : ℂ) ^ (-((k * i.val : ℕ) : ℤ))
  let vMat : Matrix (Fin 1) (Fin d) ℂ := fun _ j => (p : ℂ) ^ ((k * j.val : ℕ) : ℤ)
  have hZ_fac : chk.Z = uMat * vMat := by
    ext i j
    simp only [QuantizedModularCheck.Z, chk, Matrix.smul_apply, Matrix.map_apply,
      Int.coe_castRingHom, smul_eq_mul, hZ_entry i j]
    rw [Matrix.mul_apply, Fin.sum_univ_one]
  have hle1 : chk.Z.rank ≤ 1 := by
    rw [hZ_fac]
    exact (Matrix.rank_mul_le_left uMat vMat).trans (Matrix.rank_le_width uMat)
  have hge1 : 1 ≤ chk.Z.rank := by
    let lMat : Matrix (Fin 1) (Fin d) ℂ := fun _ j => if j.val = 0 then 1 else 0
    let rMat : Matrix (Fin d) (Fin 1) ℂ := fun i _ => if i.val = 0 then 1 else 0
    have hid : lMat * chk.Z * rMat = (1 : Matrix (Fin 1) (Fin 1) ℂ) := by
      ext a b
      fin_cases a; fin_cases b
      have h0 : chk.Z ⟨0, by omega⟩ ⟨0, by omega⟩ = 1 := by
        simp only [QuantizedModularCheck.Z, chk, Matrix.smul_apply, Matrix.map_apply,
          Int.coe_castRingHom, smul_eq_mul, hZ_entry]
        simp
      have hZmul : (chk.Z * rMat) ⟨0, by omega⟩ 0 = 1 := by
        rw [Matrix.mul_apply, Finset.sum_eq_single ⟨0, by omega⟩]
        · simp [rMat, h0]
        · intro i _ hi
          have hi0 : i.val ≠ 0 := fun h => hi (Fin.ext h)
          simp [rMat, hi0]
        · intro hm; exact absurd (Finset.mem_univ _) hm
      rw [Matrix.mul_assoc, Matrix.mul_apply, Matrix.one_apply_eq, Finset.sum_eq_single ⟨0, by omega⟩]
      · simp [lMat, hZmul]
      · intro j _ hj
        have hj0 : j.val ≠ 0 := fun h => hj (Fin.ext h)
        simp [lMat, hj0]
      · intro hm; exact absurd (Finset.mem_univ _) hm
    have hr : (1 : Matrix (Fin 1) (Fin 1) ℂ).rank ≤ chk.Z.rank := by
      rw [← hid]
      exact (Matrix.rank_mul_le_left _ rMat).trans (Matrix.rank_mul_le_right lMat _)
    simpa using hr
  omega

/-- **Unbounded Continuous Rank Collapse (`2 × 2` Tightness Counterexample):**
Dropping fixed-point `b`-quantization completely allows exact rank-1 complex approximations `Z`
matching `I_2` up to `p^q • G_int + L` with arbitrarily small `frobNorm L < ε`. -/
theorem unbounded_precision_rank_collapse
    {p q : ℕ} (hp : Nat.Prime p) (hq : 0 < q) {ε : ℝ} (hε : 0 < ε) :
    ∃ (G_int : Matrix (Fin 2) (Fin 2) ℤ) (Z L : Matrix (Fin 2) (Fin 2) ℂ),
      (1 : Matrix (Fin 2) (Fin 2) ℂ) =
        Z + ((p : ℂ) ^ (q : ℕ)) • (G_int.map (Int.castRingHom ℂ)) + L ∧
      Z.rank = 1 ∧
      frobNorm L < ε := by
  obtain ⟨M, hM⟩ := exists_nat_gt (1 / ε)
  have hM_pos : 0 < M := by
    by_contra h0
    have hM0 : M = 0 := by omega
    subst hM0
    have h1 : 0 < 1 / ε := div_pos zero_lt_one hε
    linarith
  have hp_ge2 : (2 : ℕ) ≤ p ^ q :=
    calc 2 ≤ p := hp.two_le
      _ = p ^ 1 := (pow_one p).symm
      _ ≤ p ^ q := Nat.pow_le_pow_right hp.pos hq
  have hpq_ge2_R : (2 : ℝ) ≤ (p : ℝ) ^ q := by exact_mod_cast hp_ge2
  let t : ℂ := (p : ℂ) ^ q * (M : ℂ)
  have ht_ne : t ≠ 0 := by
    dsimp [t]
    exact mul_ne_zero (pow_ne_zero q (Nat.cast_ne_zero.mpr hp.ne_zero))
      (Nat.cast_ne_zero.mpr hM_pos.ne')
  let G_int : Matrix (Fin 2) (Fin 2) ℤ := !![0, -(M : ℤ); 0, 0]
  let Z : Matrix (Fin 2) (Fin 2) ℂ := !![1, t; t⁻¹, 1]
  let L : Matrix (Fin 2) (Fin 2) ℂ := !![0, 0; -t⁻¹, 0]
  refine ⟨G_int, Z, L, ?_, ?_, ?_⟩
  · ext i j; fin_cases i <;> fin_cases j <;> simp [G_int, Z, L, t]
  · let P : Matrix (Fin 2) (Fin 1) ℂ := !![1; t⁻¹]
    let Q : Matrix (Fin 1) (Fin 2) ℂ := !![1, t]
    have hZ_eq : Z = P * Q := by
      ext i j; fin_cases i <;> fin_cases j <;> simp [Z, P, Q, Matrix.mul_apply, ht_ne]
    have hle1 : Z.rank ≤ 1 := by
      rw [hZ_eq]; exact (Matrix.rank_mul_le_left P Q).trans (Matrix.rank_le_width P)
    have hge1 : 1 ≤ Z.rank := by
      let u0 : Matrix (Fin 1) (Fin 2) ℂ := !![1, 0]
      let v0 : Matrix (Fin 2) (Fin 1) ℂ := !![1; 0]
      have hid : u0 * Z * v0 = (1 : Matrix (Fin 1) (Fin 1) ℂ) := by
        ext i j; fin_cases i; fin_cases j; simp [u0, v0, Z, Matrix.mul_apply]
      have hr : (1 : Matrix (Fin 1) (Fin 1) ℂ).rank ≤ Z.rank := by
        rw [← hid]; exact (Matrix.rank_mul_le_left _ v0).trans (Matrix.rank_mul_le_right u0 _)
      simpa using hr
    omega
  · have hsum : frobNorm L = ‖t⁻¹‖ := by
      dsimp [frobNorm]
      simp [L, Fin.sum_univ_two]
    rw [hsum, norm_inv]
    have ht_norm : ‖t‖ = (p : ℝ) ^ q * (M : ℝ) := by
      dsimp [t]; rw [norm_mul, norm_pow, Complex.norm_natCast, Complex.norm_natCast]
    have hM_R : 1 / ε < (M : ℝ) := hM
    have ht_gt : 1 / ε < (p : ℝ) ^ q * (M : ℝ) := by nlinarith
    rw [one_div] at ht_gt
    rwa [ht_norm, inv_lt_comm₀ (by positivity) hε]

end RankGuard
end
