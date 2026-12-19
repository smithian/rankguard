module

public import RankGuard

/-!
# RankGuard Solution Proof Bridge

Discharges all declarations declared in `Challenge.lean` using only the standalone `RankGuard`
development and standard Lean/Mathlib axioms (`propext`, `Quot.sound`, `Classical.choice`).
-/

@[expose] public section
noncomputable section
open scoped BigOperators Classical Matrix

namespace RankGuard

/-- Proves Challenge Theorem 3 directly from `RankGuard.depth_M_matmul_certified_rank_floor`. -/
theorem depth_M_certified_rank_floor
    {d p b q M : ℕ} (hd : 0 < d) (hM : 1 ≤ M) (hq : (M - 1) * b < q)
    (Y : Fin M → Matrix (Fin d) (Fin d) ℂ) (ε : Fin M → ℝ) (hε : ∀ i, 0 ≤ ε i)
    (chk : ∀ i : Fin M, QuantizedModularCheck (Y i) p b q (ε i))
    (Yinv : Matrix (Fin d) (Fin d) ℂ) (hinv : Yinv * matProd M Y = 1)
    (hLinv : frobNorm Yinv * ((∏ i : Fin M, (frobNorm (Y i) + ε i)) - (∏ i : Fin M, frobNorm (Y i))) < 1) :
    let ε_M : ℝ := (∏ i : Fin M, (frobNorm (Y i) + ε i)) - (∏ i : Fin M, frobNorm (Y i))
    (1 - depthStabilityExponent b q M) * (d : ℝ) -
      ((d : ℝ) / (((b : ℝ) + (q : ℝ)) * Real.logb 2 (p : ℝ))) *
        Real.logb 2 ((frobNorm (matProd M Y) + ε_M) / Real.sqrt (d : ℝ)) ≤
      ((matProd M (fun i => (chk i).Z)).rank : ℝ) ∧
    ∀ k : Fin M,
      (1 - depthStabilityExponent b q M) * (d : ℝ) -
        ((d : ℝ) / (((b : ℝ) + (q : ℝ)) * Real.logb 2 (p : ℝ))) *
          Real.logb 2 ((frobNorm (matProd M Y) + ε_M) / Real.sqrt (d : ℝ)) ≤
        ((chk k).Z.rank : ℝ) :=
  depth_M_matmul_certified_rank_floor hd hM hq Y ε hε chk Yinv hinv hLinv

/-- Proves Challenge Theorem 4 directly from `RankGuard.critical_depth_zero_rank_spoof`. -/
theorem critical_depth_rank_zero_collapse
    {d p b q M : ℕ} (hd : 1 ≤ d) (hp : Nat.Prime p) (hq : 1 ≤ q) (hb : 1 ≤ b) (hM : 2 ≤ M)
    (hcrit : q ≤ (M - 1) * b) :
    ∃ (Y : Fin M → Matrix (Fin d) (Fin d) ℂ)
      (chk : ∀ i : Fin M, QuantizedModularCheck (Y i) p b q 0),
      matProd M Y = 1 ∧
      matProd M (fun i => (chk i).Z) = 0 :=
  critical_depth_zero_rank_spoof hd hp hq hb hM hcrit

/-- Concrete joint non-vacuity witness on `I_2` over `p = 2, b = 8, q = 32, ε = 0`. -/
theorem nonvacuity_single_layer_and_depth :
    ∃ (Y Yinv : Matrix (Fin 2) (Fin 2) ℂ)
      (chk : QuantizedModularCheck Y 2 8 32 0),
      Yinv * Y = 1 ∧
      frobNorm (Yinv * chk.L) < 1 ∧
      Yinv * matProd 2 (fun _ => Y) = 1 ∧
      frobNorm Yinv *
        ((∏ _i : Fin 2, (frobNorm Y + (0 : ℝ))) - (∏ _i : Fin 2, frobNorm Y)) < 1 ∧
      0 < certifiedRankFloor 2 2 8 32 (frobNorm Y) 0 := by
  let Y : Matrix (Fin 2) (Fin 2) ℂ := 1
  let Z_int : Matrix (Fin 2) (Fin 2) ℤ := ((2 : ℤ) ^ 8) • 1
  have hdecomp : Y = ((2 : ℂ) ^ (-(8 : ℤ))) • (Z_int.map (Int.castRingHom ℂ)) +
      ((2 : ℂ) ^ (32 : ℕ)) • ((0 : Matrix (Fin 2) (Fin 2) ℤ).map (Int.castRingHom ℂ)) + 0 := by
    ext i j
    simp only [Y, Z_int, Matrix.add_apply, Matrix.smul_apply, Matrix.map_apply,
      Int.coe_castRingHom, smul_eq_mul, Matrix.zero_apply, Int.cast_zero, mul_zero, add_zero]
    by_cases hij : i = j
    · subst hij
      simp only [Matrix.one_apply_eq, Int.cast_pow, Int.cast_ofNat, mul_one]
      have h2ne : (2 : ℂ) ≠ 0 := by norm_num
      rw [← zpow_natCast (2 : ℂ) 8, ← zpow_add₀ h2ne]
      norm_num
    · simp [hij]
  let chk : QuantizedModularCheck Y 2 8 32 0 :=
    { hp := Nat.prime_two
      hq := by decide
      Z_int := Z_int
      G_int := 0
      L := 0
      hdecomp := hdecomp
      hL := by simp }
  refine ⟨Y, 1, chk, ?_, ?_, ?_, ?_, ?_⟩
  · simp [Y]
  · simp [chk]
  · simp [Y, matProd]
  · simp
  · have hnorm1 : frobNorm Y = Real.sqrt (2 : ℝ) := by
      dsimp [Y]
      rw [frobNorm_one]
      norm_cast
    rw [hnorm1]
    have hsqrt_pos : (0 : ℝ) < Real.sqrt (2 : ℝ) := Real.sqrt_pos.mpr (by norm_num)
    have hdiv1 : (Real.sqrt (2 : ℝ) + 0) / Real.sqrt (2 : ℝ) = 1 := by
      rw [add_zero, div_self hsqrt_pos.ne']
    dsimp only [certifiedRankFloor, stabilityExponent]
    norm_cast
    rw [hdiv1, Real.logb_one, mul_zero, sub_zero]
    norm_num

end RankGuard
end
