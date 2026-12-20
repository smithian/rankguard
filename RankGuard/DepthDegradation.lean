module

public import RankGuard.SingleLayerSoundness

/-!
# Depth-`M` Composition & Kronecker Bit-Budget Degradation

Formalizes multi-layer composition (`matProd`) and `M`-fold Kronecker tensor powers (`kronPow`)
under simultaneous prime-power modular wraparound (`p^q • G_int`, unbounded Frobenius norm)
and continuous rescaling/rounding drift (`frobNorm L_i ≤ ε_i`) without intermediate range-cleaning:

1. `matmul_two_error_expansion` & `kronecker_two_error_expansion`: Exact preservation of the
   two-error decomposition across depth `M` (`(M - 1) * b < q`), with composed residual error
   bounded purely in terms of `frobNorm (Y_i)` and `ε_i` (completely independent of `‖G_int‖_F`),
   effective precision `M * b`, and degraded modulus exponent `q - (M - 1) * b`.
2. `depth_M_matmul_certified_rank_floor` & `depth_M_kronecker_certified_rank_floor`: Conditional
   rank lower bounds with depth-`M` modular coefficient `(M * b) / (b + q)` (minus a logarithmic
   norm-ratio correction) under `(M - 1) * b < q`, left-invertibility of the composed target,
   and `frobNorm Yinv * ε_M < 1`.
3. `critical_depth_collapse_witness` & `critical_depth_zero_rank_spoof`: Tightness of
   `(M - 1) * b < q` in this common-scale prime-power model: once `q ≤ (M - 1) * b`
   (`1 ≤ b`, `1 ≤ q`, `2 ≤ M`), `1 × 1` cross-terms lose integrality when `q < (M - 1) * b`,
   and zero-rank composed products can occur for some noiseless (`L = 0`) sequences whose target
   product is `I_d`, limiting uniform rank lower bounds beyond `(M - 1) * b < q`.
-/

@[expose] public section
noncomputable section
open scoped BigOperators Classical Matrix

namespace RankGuard

/-!
## 1. Depth-`M` Matrix Product, Kronecker Power, & Effective Bit-Budget Parameters
-/

/-- Sequential `M`-layer matrix product `Y_0 * Y_1 * ... * Y_{M-1}` (with `M = 0 ↦ 1`). -/
def matProd {d : ℕ} : (M : ℕ) → (Fin M → Matrix (Fin d) (Fin d) ℂ) → Matrix (Fin d) (Fin d) ℂ
  | 0, _ => 1
  | M + 1, Y => Y 0 * matProd M (fun i => Y i.succ)

/-- `M`-fold Kronecker tensor power `A^{⊗ M}` indexed directly on `Fin (d ^ M) × Fin (d ^ M)`. -/
def kronPow {d : ℕ} (A : Matrix (Fin d) (Fin d) ℂ) :
    (M : ℕ) → Matrix (Fin (d ^ M)) (Fin (d ^ M)) ℂ
  | 0 => 1
  | M + 1 =>
    Matrix.reindex finProdFinEquiv finProdFinEquiv (Matrix.kroneckerMap (· * ·) (kronPow A M) A)

lemma frobNorm_matProd_le {d : ℕ} :
    ∀ (M : ℕ), 1 ≤ M → ∀ (Y : Fin M → Matrix (Fin d) (Fin d) ℂ),
      frobNorm (matProd M Y) ≤ ∏ i : Fin M, frobNorm (Y i)
  | 0, hM, _ => by omega
  | 1, _, Y => by
    dsimp [matProd]
    rw [Matrix.mul_one, Fin.prod_univ_one]
  | M + 2, _, Y => by
    dsimp [matProd]
    rw [Fin.prod_univ_succ]
    calc frobNorm (Y 0 * matProd (M + 1) fun i => Y i.succ)
        ≤ frobNorm (Y 0) * frobNorm (matProd (M + 1) fun i => Y i.succ) := frobNorm_mul_le _ _
      _ ≤ frobNorm (Y 0) * ∏ i : Fin (M + 1), frobNorm (Y i.succ) :=
          mul_le_mul_of_nonneg_left (frobNorm_matProd_le (M + 1) (by omega) _) (frobNorm_nonneg _)

lemma frobNorm_kronPow_le {d : ℕ} (A : Matrix (Fin d) (Fin d) ℂ) :
    ∀ M : ℕ, frobNorm (kronPow A M) ≤ frobNorm A ^ M
  | 0 => by
    dsimp [kronPow]
    change frobNorm (1 : Matrix (Fin 1) (Fin 1) ℂ) ≤ frobNorm A ^ 0
    rw [frobNorm_one, pow_zero]
    norm_num
  | M + 1 => by
    dsimp [kronPow]
    change frobNorm (Matrix.reindex finProdFinEquiv finProdFinEquiv
      (Matrix.kroneckerMap (· * ·) (kronPow A M) A)) ≤ frobNorm A ^ (M + 1)
    rw [frobNorm_reindex_eq, frobNorm_kronecker_eq, pow_succ]
    exact mul_le_mul_of_nonneg_right (frobNorm_kronPow_le A M) (frobNorm_nonneg A)

lemma frobNorm_kronPow_eq {d : ℕ} (A : Matrix (Fin d) (Fin d) ℂ) :
    ∀ M : ℕ, 1 ≤ M → frobNorm (kronPow A M) = frobNorm A ^ M
  | 0, h => by omega
  | 1, _ => by
    dsimp [kronPow]
    change frobNorm (Matrix.reindex finProdFinEquiv finProdFinEquiv
      (Matrix.kroneckerMap (· * ·) (1 : Matrix (Fin 1) (Fin 1) ℂ) A)) = frobNorm A ^ 1
    rw [frobNorm_reindex_eq, frobNorm_kronecker_eq, frobNorm_one]
    simp
  | M + 2, _ => by
    have ih := frobNorm_kronPow_eq A (M + 1) (by omega)
    dsimp only [kronPow]
    change frobNorm (Matrix.reindex finProdFinEquiv finProdFinEquiv
      (Matrix.kroneckerMap (· * ·) (kronPow A (M + 1)) A)) = frobNorm A ^ (M + 2)
    rw [frobNorm_reindex_eq, frobNorm_kronecker_eq, ih]
    ring

/-- Effective modular exponent after `M` un-truncated layers: `q_eff = q - (M - 1) * b`. -/
def depthEffectiveQ (b q M : ℕ) : ℕ :=
  q - (M - 1) * b

/-- Effective depth-`M` leakage fraction `β_M = (M * b) / (b + q)`. -/
def depthStabilityExponent (b q M : ℕ) : ℝ :=
  ((M : ℝ) * (b : ℝ)) / ((b : ℝ) + (q : ℝ))

/-- Checking at precision `b_eff = M * b` and degraded modulus `q_eff = q - (M - 1) * b` preserves
total bit budget `b_eff + q_eff = b + q` and yields exact leakage ratio `(M * b) / (b + q)`. -/
theorem stabilityExponent_depth_eq {b q M : ℕ} (hM : 1 ≤ M) (hq : (M - 1) * b < q) :
    stabilityExponent (M * b) (q - (M - 1) * b) = depthStabilityExponent b q M := by
  have hle : (M - 1) * b ≤ q := hq.le
  have hsum : ((M * b : ℕ) : ℝ) + ((q - (M - 1) * b : ℕ) : ℝ) = (b : ℝ) + (q : ℝ) := by
    have hsub : ((q - (M - 1) * b : ℕ) : ℝ) = (q : ℝ) - (((M - 1 : ℕ) : ℝ) * (b : ℝ)) := by
      rw [Nat.cast_sub hle, Nat.cast_mul]
    have hM1 : ((M - 1 : ℕ) : ℝ) = (M : ℝ) - 1 := by rw [Nat.cast_sub hM, Nat.cast_one]
    rw [hsub, hM1]
    push_cast
    ring
  dsimp [stabilityExponent, depthStabilityExponent]
  rw [hsum]
  push_cast
  rfl

/-!
## 2. Unbounded-`G`-Safe Two-Error Multiplication Laws
-/

private lemma matmul_combine {d p b₁ q₁ b₂ q₂ q_out : ℕ}
    {Y₁ Y₂ : Matrix (Fin d) (Fin d) ℂ} {ε₁ ε₂ V₂ : ℝ}
    (chk₁ : QuantizedModularCheck Y₁ p b₁ q₁ ε₁)
    (chk₂ : QuantizedModularCheck Y₂ p b₂ q₂ ε₂)
    (hq_out : 0 < q_out) (hq1 : q_out + b₂ ≤ q₁) (hq2 : q_out + b₁ ≤ q₂)
    (hV₂ : frobNorm Y₂ ≤ V₂) (hε₁ : 0 ≤ ε₁) (_hε₂ : 0 ≤ ε₂) :
    ∃ chk : QuantizedModularCheck (Y₁ * Y₂) p (b₁ + b₂) q_out
        ((frobNorm Y₁ + ε₁) * (V₂ + ε₂) - frobNorm Y₁ * V₂),
      chk.Z = chk₁.Z * chk₂.Z := by
  have hp := chk₁.hp
  have hpC_ne : (p : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr hp.ne_zero
  have hqq : q_out ≤ q₁ + q₂ := by omega
  let G_out_int : Matrix (Fin d) (Fin d) ℤ :=
    (p : ℤ) ^ (q₁ - (q_out + b₂)) • (chk₁.G_int * chk₂.Z_int) +
    (p : ℤ) ^ (q₂ - (q_out + b₁)) • (chk₁.Z_int * chk₂.G_int) +
    (p : ℤ) ^ (q₁ + q₂ - q_out) • (chk₁.G_int * chk₂.G_int)
  let L_out : Matrix (Fin d) (Fin d) ℂ :=
    chk₁.L * Y₂ + (Y₁ - chk₁.L) * chk₂.L
  have hmod_term1 : ((p : ℂ) ^ (q_out : ℕ)) * ((p : ℂ) ^ (q₁ - (q_out + b₂))) =
      ((p : ℂ) ^ (q₁ : ℕ)) * ((p : ℂ) ^ (-(b₂ : ℤ))) := by
    rw [← zpow_natCast (p : ℂ) q_out, ← zpow_natCast (p : ℂ) (q₁ - (q_out + b₂)),
      ← zpow_natCast (p : ℂ) q₁, ← zpow_add₀ hpC_ne, ← zpow_add₀ hpC_ne]
    congr 1
    have hsub : ((q₁ - (q_out + b₂) : ℕ) : ℤ) = (q₁ : ℤ) - ((q_out : ℤ) + (b₂ : ℤ)) := by
      exact_mod_cast Int.ofNat_sub hq1
    rw [hsub]
    ring
  have hmod_term2 : ((p : ℂ) ^ (q_out : ℕ)) * ((p : ℂ) ^ (q₂ - (q_out + b₁))) =
      ((p : ℂ) ^ (-(b₁ : ℤ))) * ((p : ℂ) ^ (q₂ : ℕ)) := by
    rw [← zpow_natCast (p : ℂ) q_out, ← zpow_natCast (p : ℂ) (q₂ - (q_out + b₁)),
      ← zpow_natCast (p : ℂ) q₂, ← zpow_add₀ hpC_ne, ← zpow_add₀ hpC_ne]
    congr 1
    have hsub : ((q₂ - (q_out + b₁) : ℕ) : ℤ) = (q₂ : ℤ) - ((q_out : ℤ) + (b₁ : ℤ)) := by
      exact_mod_cast Int.ofNat_sub hq2
    rw [hsub]
    ring
  have hmod_term3 : ((p : ℂ) ^ (q_out : ℕ)) * ((p : ℂ) ^ (q₁ + q₂ - q_out)) =
      ((p : ℂ) ^ (q₁ : ℕ)) * ((p : ℂ) ^ (q₂ : ℕ)) := by
    rw [← zpow_natCast (p : ℂ) q_out, ← zpow_natCast (p : ℂ) (q₁ + q₂ - q_out),
      ← zpow_natCast (p : ℂ) q₁, ← zpow_natCast (p : ℂ) q₂, ← zpow_add₀ hpC_ne, ← zpow_add₀ hpC_ne]
    congr 1
    have hsub : ((q₁ + q₂ - q_out : ℕ) : ℤ) = ((q₁ : ℤ) + (q₂ : ℤ)) - (q_out : ℤ) := by
      exact_mod_cast Int.ofNat_sub hqq
    rw [hsub]
    ring
  have hmap_mul : ∀ A B : Matrix (Fin d) (Fin d) ℤ,
      A.map (Int.castRingHom ℂ) * B.map (Int.castRingHom ℂ) = (A * B).map (Int.castRingHom ℂ) := by
    intro A B
    ext i j
    simp [Matrix.mul_apply]
  have hZprod : chk₁.Z * chk₂.Z =
      ((p : ℂ) ^ (-((b₁ + b₂ : ℕ) : ℤ))) • ((chk₁.Z_int * chk₂.Z_int).map (Int.castRingHom ℂ)) := by
    dsimp only [QuantizedModularCheck.Z]
    rw [Matrix.smul_mul, Matrix.mul_smul, hmap_mul, smul_smul, ← zpow_add₀ hpC_ne]
    congr 2
    push_cast
    ring
  have hdecomp : Y₁ * Y₂ =
      ((p : ℂ) ^ (-((b₁ + b₂ : ℕ) : ℤ))) • ((chk₁.Z_int * chk₂.Z_int).map (Int.castRingHom ℂ)) +
      ((p : ℂ) ^ (q_out : ℕ)) • (G_out_int.map (Int.castRingHom ℂ)) + L_out := by
    have hcore : (Y₁ - chk₁.L) * (Y₂ - chk₂.L) = chk₁.Z * chk₂.Z +
        ((p : ℂ) ^ (q_out : ℕ)) • (G_out_int.map (Int.castRingHom ℂ)) := by
      have h1 : Y₁ - chk₁.L = chk₁.Z + chk₁.G := sub_eq_of_eq_add chk₁.hdecomp
      have h2 : Y₂ - chk₂.L = chk₂.Z + chk₂.G := sub_eq_of_eq_add chk₂.hdecomp
      rw [h1, h2, Matrix.add_mul, Matrix.mul_add, Matrix.mul_add]
      have hGZ : chk₁.G * chk₂.Z + chk₁.Z * chk₂.G + chk₁.G * chk₂.G =
          ((p : ℂ) ^ (q_out : ℕ)) • (G_out_int.map (Int.castRingHom ℂ)) := by
        dsimp only [QuantizedModularCheck.Z, QuantizedModularCheck.G, G_out_int]
        rw [Matrix.smul_mul, Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_smul,
          Matrix.smul_mul, Matrix.mul_smul, hmap_mul, hmap_mul, hmap_mul]
        ext i j
        simp only [Matrix.add_apply, Matrix.smul_apply, Matrix.map_apply, Int.coe_castRingHom,
          smul_eq_mul, Int.cast_add, Int.cast_mul, Int.cast_pow, Int.cast_natCast]
        rw [mul_add, mul_add, ← mul_assoc, ← mul_assoc, ← mul_assoc,
          ← hmod_term1, ← hmod_term2, ← hmod_term3]
        ring
      calc (chk₁.Z * chk₂.Z + chk₁.Z * chk₂.G) + (chk₁.G * chk₂.Z + chk₁.G * chk₂.G)
          = chk₁.Z * chk₂.Z + (chk₁.G * chk₂.Z + chk₁.Z * chk₂.G + chk₁.G * chk₂.G) := by
              abel
        _ = chk₁.Z * chk₂.Z + ((p : ℂ) ^ (q_out : ℕ)) • (G_out_int.map (Int.castRingHom ℂ)) := by
              rw [hGZ]
    have hsplit : Y₁ * Y₂ = (Y₁ - chk₁.L) * (Y₂ - chk₂.L) + L_out := by
      dsimp only [L_out]
      simp only [Matrix.sub_mul, Matrix.mul_sub]
      abel
    rw [hsplit, hcore, hZprod]
  have hL_bd : frobNorm L_out ≤ (frobNorm Y₁ + ε₁) * (V₂ + ε₂) - frobNorm Y₁ * V₂ := by
    have h1 : frobNorm (chk₁.L * Y₂) ≤ ε₁ * V₂ := by
      calc frobNorm (chk₁.L * Y₂)
          ≤ frobNorm chk₁.L * frobNorm Y₂ := frobNorm_mul_le _ _
        _ ≤ ε₁ * V₂ := mul_le_mul chk₁.hL hV₂ (frobNorm_nonneg Y₂) hε₁
    have h2 : frobNorm ((Y₁ - chk₁.L) * chk₂.L) ≤ (frobNorm Y₁ + ε₁) * ε₂ := by
      have hYL : frobNorm (Y₁ - chk₁.L) ≤ frobNorm Y₁ + ε₁ := by
        linarith [frobNorm_sub_le Y₁ chk₁.L, chk₁.hL]
      calc frobNorm ((Y₁ - chk₁.L) * chk₂.L)
          ≤ frobNorm (Y₁ - chk₁.L) * frobNorm chk₂.L := frobNorm_mul_le _ _
        _ ≤ (frobNorm Y₁ + ε₁) * ε₂ :=
            mul_le_mul hYL chk₂.hL (frobNorm_nonneg chk₂.L) (add_nonneg (frobNorm_nonneg Y₁) hε₁)
    have hid : ε₁ * V₂ + (frobNorm Y₁ + ε₁) * ε₂ =
        (frobNorm Y₁ + ε₁) * (V₂ + ε₂) - frobNorm Y₁ * V₂ := by ring
    calc frobNorm L_out
        ≤ frobNorm (chk₁.L * Y₂) + frobNorm ((Y₁ - chk₁.L) * chk₂.L) := frobNorm_add_le _ _
      _ ≤ ε₁ * V₂ + (frobNorm Y₁ + ε₁) * ε₂ := add_le_add h1 h2
      _ = (frobNorm Y₁ + ε₁) * (V₂ + ε₂) - frobNorm Y₁ * V₂ := hid
  let chk : QuantizedModularCheck (Y₁ * Y₂) p (b₁ + b₂) q_out
      ((frobNorm Y₁ + ε₁) * (V₂ + ε₂) - frobNorm Y₁ * V₂) :=
    ⟨hp, hq_out, chk₁.Z_int * chk₂.Z_int, G_out_int, L_out, hdecomp, hL_bd⟩
  refine ⟨chk, ?_⟩
  dsimp only [QuantizedModularCheck.Z, chk]
  exact hZprod.symm

private lemma prod_le_prod_fin {k : ℕ} {f g : Fin k → ℝ}
    (hf : ∀ i, 0 ≤ f i) (hfg : ∀ i, f i ≤ g i) :
    (∏ i : Fin k, f i) ≤ ∏ i : Fin k, g i := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [Fin.prod_univ_succ, Fin.prod_univ_succ]
    exact mul_le_mul (hfg 0) (ih (fun i => hf i.succ) (fun i => hfg i.succ))
      (Finset.prod_nonneg fun i _ => hf i.succ) (le_trans (hf 0) (hfg 0))

/-- **Sequential Depth-`M` Two-Error Composition Expansion (`(M - 1) * b < q`):**
Composing `M` layers `chk i` yields an explicit two-error check at effective precision `M * b`,
degraded modulus `q - (M - 1) * b`, and Frobenius residual ceiling
`∏ (‖Y_i‖_F + ε_i) - ∏ ‖Y_i‖_F`, completely independent of `‖G_int‖_F`. -/
theorem matmul_two_error_expansion {d p b q : ℕ} :
    ∀ (M : ℕ) (_hM : 1 ≤ M) (_hq : (M - 1) * b < q)
      (Y : Fin M → Matrix (Fin d) (Fin d) ℂ) (ε : Fin M → ℝ) (_hε : ∀ i, 0 ≤ ε i)
      (chk : ∀ i : Fin M, QuantizedModularCheck (Y i) p b q (ε i)),
      ∃ out : QuantizedModularCheck (matProd M Y) p (M * b) (q - (M - 1) * b)
          ((∏ i : Fin M, (frobNorm (Y i) + ε i)) - (∏ i : Fin M, frobNorm (Y i))),
        out.Z = matProd M (fun i => (chk i).Z)
  | 0, hM, _, _, _, _, _ => by omega
  | 1, _, hq, Y, ε, _hε, chk => by
    have hZ : (chk 0).Z = matProd 1 (fun i => (chk i).Z) := by
      dsimp [matProd]; rw [Matrix.mul_one]
    have hY : matProd 1 Y = Y 0 := by dsimp [matProd]; rw [Matrix.mul_one]
    have hprod_eq : (∏ i : Fin 1, (frobNorm (Y i) + ε i)) - (∏ i : Fin 1, frobNorm (Y i)) = ε 0 := by
      simp
    let out : QuantizedModularCheck (matProd 1 Y) p (1 * b) (q - (1 - 1) * b)
        ((∏ i : Fin 1, (frobNorm (Y i) + ε i)) - (∏ i : Fin 1, frobNorm (Y i))) :=
      { hp := (chk 0).hp
        hq := by simpa using (chk 0).hq
        Z_int := (chk 0).Z_int
        G_int := (chk 0).G_int
        L := (chk 0).L
        hdecomp := by
          rw [hY, one_mul, Nat.sub_self, zero_mul, Nat.sub_zero]
          exact (chk 0).hdecomp
        hL := by
          rw [hprod_eq]
          exact (chk 0).hL }
    refine ⟨out, ?_⟩
    ext i j
    dsimp [QuantizedModularCheck.Z, out]
    rw [one_mul]
    exact congrFun (congrFun hZ i) j
  | m + 2, _hM, hq, Y, ε, hε, chk => by
    have hq_prev : (m + 1 - 1) * b < q := by
      have hle : (m + 1 - 1) * b ≤ (m + 2 - 1) * b := Nat.mul_le_mul_right b (by omega)
      omega
    obtain ⟨prev, hprevZ⟩ := matmul_two_error_expansion (m + 1) (by omega) hq_prev
      (fun i => Y i.succ) (fun i => ε i.succ) (fun i => hε i.succ) (fun i => chk i.succ)
    have hm1 : (m + 2 - 1) * b = (m + 1) * b := by simp
    have hm0 : (m + 1 - 1) * b = m * b := by simp
    have hmul_step : (m + 1) * b = m * b + b := by ring
    have hq_out : 0 < q - (m + 2 - 1) * b := by rw [hm1]; omega
    have hq1 : (q - (m + 2 - 1) * b) + (m + 1) * b ≤ q := by rw [hm1]; omega
    have hq2 : (q - (m + 2 - 1) * b) + b ≤ q - (m + 1 - 1) * b := by
      rw [hm1, hm0, hmul_step]; omega
    have hV₂ : frobNorm (matProd (m + 1) fun i => Y i.succ) ≤ ∏ i : Fin (m + 1), frobNorm (Y i.succ) :=
      frobNorm_matProd_le (m + 1) (by omega) (fun i => Y i.succ)
    have hε_prev : 0 ≤ (∏ i : Fin (m + 1), (frobNorm (Y i.succ) + ε i.succ)) -
        ∏ i : Fin (m + 1), frobNorm (Y i.succ) :=
      sub_nonneg.mpr (prod_le_prod_fin (fun i => frobNorm_nonneg (Y i.succ)) fun i => by
        linarith [hε i.succ])
    obtain ⟨comb, hcombZ⟩ := matmul_combine (chk 0) prev hq_out hq1 hq2 hV₂ (hε 0) hε_prev
    have hb_eq : b + (m + 1) * b = (m + 2) * b := by ring
    have hcast : (-(((m + 2) * b : ℕ) : ℤ)) = (-((b + (m + 1) * b : ℕ) : ℤ)) := by
      rw [hb_eq]
    have hbd_eq' : (frobNorm (Y 0) + ε 0) * (∏ i : Fin (m + 1), frobNorm (Y i.succ) +
          ((∏ i : Fin (m + 1), (frobNorm (Y i.succ) + ε i.succ)) -
            ∏ i : Fin (m + 1), frobNorm (Y i.succ))) -
        frobNorm (Y 0) * ∏ i : Fin (m + 1), frobNorm (Y i.succ) =
        (∏ i : Fin (m + 2), (frobNorm (Y i) + ε i)) - ∏ i : Fin (m + 2), frobNorm (Y i) := by
      rw [Fin.prod_univ_succ (f := fun i => frobNorm (Y i) + ε i),
        Fin.prod_univ_succ (f := fun i => frobNorm (Y i))]
      ring
    let out : QuantizedModularCheck (matProd (m + 2) Y) p ((m + 2) * b) (q - (m + 2 - 1) * b)
        ((∏ i : Fin (m + 2), (frobNorm (Y i) + ε i)) - (∏ i : Fin (m + 2), frobNorm (Y i))) :=
      { hp := comb.hp
        hq := comb.hq
        Z_int := comb.Z_int
        G_int := comb.G_int
        L := comb.L
        hdecomp := by
          change Y 0 * matProd (m + 1) (fun i => Y i.succ) = _
          rw [hcast]
          exact comb.hdecomp
        hL := by
          rw [← hbd_eq']
          exact comb.hL }
    refine ⟨out, ?_⟩
    have hZ_eq : out.Z = comb.Z := by
      dsimp only [QuantizedModularCheck.Z, out]
      rw [hcast]
    rw [hZ_eq, hcombZ, hprevZ]
    rfl

/-- **Depth-`M` Matrix-Product Certified Rank Floor:**
If `(M - 1) * b < q` and `matProd M Y` has left inverse `Yinv` with `frobNorm Yinv * ε_M < 1`,
every layer `chk k` obeys the depth-degraded rank lower bound with leakage `(M * b) / (b + q)`. -/
theorem depth_M_matmul_certified_rank_floor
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
        ((chk k).Z.rank : ℝ) := by
  classical
  obtain ⟨out, houtZ⟩ := matmul_two_error_expansion M hM hq Y ε hε chk
  have hL_inv_mul : frobNorm (Yinv * out.L) < 1 := by
    calc frobNorm (Yinv * out.L)
        ≤ frobNorm Yinv * frobNorm out.L := frobNorm_mul_le _ _
      _ ≤ frobNorm Yinv * ((∏ i : Fin M, (frobNorm (Y i) + ε i)) - (∏ i : Fin M, frobNorm (Y i))) :=
          mul_le_mul_of_nonneg_left out.hL (frobNorm_nonneg Yinv)
      _ < 1 := hLinv
  have hcert := certified_rank_floor_single_layer hd (matProd M Y) Yinv hinv _ out hL_inv_mul
  have hsum_eq : ((M * b : ℕ) : ℝ) + ((q - (M - 1) * b : ℕ) : ℝ) = (b : ℝ) + (q : ℝ) := by
    have hle : (M - 1) * b ≤ q := hq.le
    have hsub : ((q - (M - 1) * b : ℕ) : ℝ) = (q : ℝ) - (((M - 1 : ℕ) : ℝ) * (b : ℝ)) := by
      rw [Nat.cast_sub hle, Nat.cast_mul]
    have hM1 : ((M - 1 : ℕ) : ℝ) = (M : ℝ) - 1 := by rw [Nat.cast_sub hM, Nat.cast_one]
    rw [hsub, hM1]
    push_cast
    ring
  dsimp only [certifiedRankFloor] at hcert
  rw [stabilityExponent_depth_eq hM hq, hsum_eq, houtZ] at hcert
  have hprod_rank_le : ∀ (N : ℕ) (Z : Fin N → Matrix (Fin d) (Fin d) ℂ) (k : Fin N),
      (matProd N Z).rank ≤ (Z k).rank := by
    intro N
    induction N with
    | zero => intro _ k; exact Fin.elim0 k
    | succ m ih =>
      intro Z k
      dsimp [matProd]
      refine Fin.cases ?_ ?_ k
      · exact Matrix.rank_mul_le_left _ _
      · intro k'
        exact (Matrix.rank_mul_le_right _ _).trans (ih (fun i => Z i.succ) k')
  refine ⟨hcert, fun k => hcert.trans (by exact_mod_cast hprod_rank_le M (fun i => (chk i).Z) k)⟩

private lemma kronecker_combine {d₁ d₂ p b₁ q₁ b₂ q₂ q_out : ℕ}
    {Y₁ : Matrix (Fin d₁) (Fin d₁) ℂ} {Y₂ : Matrix (Fin d₂) (Fin d₂) ℂ} {ε₁ ε₂ V₂ : ℝ}
    (chk₁ : QuantizedModularCheck Y₁ p b₁ q₁ ε₁)
    (chk₂ : QuantizedModularCheck Y₂ p b₂ q₂ ε₂)
    (hq_out : 0 < q_out) (hq1 : q_out + b₂ ≤ q₁) (hq2 : q_out + b₁ ≤ q₂)
    (hV₂ : frobNorm Y₂ ≤ V₂) (hε₁ : 0 ≤ ε₁) (_hε₂ : 0 ≤ ε₂) :
    ∃ chk : QuantizedModularCheck
        (Matrix.reindex finProdFinEquiv finProdFinEquiv (Matrix.kroneckerMap (· * ·) Y₁ Y₂))
        p (b₁ + b₂) q_out ((frobNorm Y₁ + ε₁) * (V₂ + ε₂) - frobNorm Y₁ * V₂),
      chk.Z = Matrix.reindex finProdFinEquiv finProdFinEquiv
        (Matrix.kroneckerMap (· * ·) chk₁.Z chk₂.Z) := by
  have hp := chk₁.hp
  have hpC_ne : (p : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr hp.ne_zero
  have hqq : q_out ≤ q₁ + q₂ := by omega
  let G_out_int : Matrix (Fin (d₁ * d₂)) (Fin (d₁ * d₂)) ℤ :=
    (p : ℤ) ^ (q₁ - (q_out + b₂)) •
      Matrix.reindex finProdFinEquiv finProdFinEquiv (Matrix.kroneckerMap (· * ·) chk₁.G_int chk₂.Z_int) +
    (p : ℤ) ^ (q₂ - (q_out + b₁)) •
      Matrix.reindex finProdFinEquiv finProdFinEquiv (Matrix.kroneckerMap (· * ·) chk₁.Z_int chk₂.G_int) +
    (p : ℤ) ^ (q₁ + q₂ - q_out) •
      Matrix.reindex finProdFinEquiv finProdFinEquiv (Matrix.kroneckerMap (· * ·) chk₁.G_int chk₂.G_int)
  let Z_out_int : Matrix (Fin (d₁ * d₂)) (Fin (d₁ * d₂)) ℤ :=
    Matrix.reindex finProdFinEquiv finProdFinEquiv (Matrix.kroneckerMap (· * ·) chk₁.Z_int chk₂.Z_int)
  let L_out : Matrix (Fin (d₁ * d₂)) (Fin (d₁ * d₂)) ℂ :=
    Matrix.reindex finProdFinEquiv finProdFinEquiv (Matrix.kroneckerMap (· * ·) chk₁.L Y₂) +
    Matrix.reindex finProdFinEquiv finProdFinEquiv (Matrix.kroneckerMap (· * ·) (Y₁ - chk₁.L) chk₂.L)
  have hmod_term1 : ((p : ℂ) ^ (q_out : ℕ)) * ((p : ℂ) ^ (q₁ - (q_out + b₂))) =
      ((p : ℂ) ^ (q₁ : ℕ)) * ((p : ℂ) ^ (-(b₂ : ℤ))) := by
    rw [← zpow_natCast (p : ℂ) q_out, ← zpow_natCast (p : ℂ) (q₁ - (q_out + b₂)),
      ← zpow_natCast (p : ℂ) q₁, ← zpow_add₀ hpC_ne, ← zpow_add₀ hpC_ne]
    congr 1
    have hsub : ((q₁ - (q_out + b₂) : ℕ) : ℤ) = (q₁ : ℤ) - ((q_out : ℤ) + (b₂ : ℤ)) :=
      Int.ofNat_sub hq1
    rw [hsub]; ring
  have hmod_term2 : ((p : ℂ) ^ (q_out : ℕ)) * ((p : ℂ) ^ (q₂ - (q_out + b₁))) =
      ((p : ℂ) ^ (-(b₁ : ℤ))) * ((p : ℂ) ^ (q₂ : ℕ)) := by
    rw [← zpow_natCast (p : ℂ) q_out, ← zpow_natCast (p : ℂ) (q₂ - (q_out + b₁)),
      ← zpow_natCast (p : ℂ) q₂, ← zpow_add₀ hpC_ne, ← zpow_add₀ hpC_ne]
    congr 1
    have hsub : ((q₂ - (q_out + b₁) : ℕ) : ℤ) = (q₂ : ℤ) - ((q_out : ℤ) + (b₁ : ℤ)) :=
      Int.ofNat_sub hq2
    rw [hsub]; ring
  have hmod_term3 : ((p : ℂ) ^ (q_out : ℕ)) * ((p : ℂ) ^ (q₁ + q₂ - q_out)) =
      ((p : ℂ) ^ (q₁ : ℕ)) * ((p : ℂ) ^ (q₂ : ℕ)) := by
    rw [← zpow_natCast (p : ℂ) q_out, ← zpow_natCast (p : ℂ) (q₁ + q₂ - q_out),
      ← zpow_natCast (p : ℂ) q₁, ← zpow_natCast (p : ℂ) q₂, ← zpow_add₀ hpC_ne, ← zpow_add₀ hpC_ne]
    congr 1
    have hsub : ((q₁ + q₂ - q_out : ℕ) : ℤ) = ((q₁ : ℤ) + (q₂ : ℤ)) - (q_out : ℤ) :=
      Int.ofNat_sub hqq
    rw [hsub]; ring
  have hdecomp : Matrix.reindex finProdFinEquiv finProdFinEquiv (Matrix.kroneckerMap (· * ·) Y₁ Y₂) =
      ((p : ℂ) ^ (-((b₁ + b₂ : ℕ) : ℤ))) • (Z_out_int.map (Int.castRingHom ℂ)) +
      ((p : ℂ) ^ (q_out : ℕ)) • (G_out_int.map (Int.castRingHom ℂ)) + L_out := by
    ext I J
    rcases hI : finProdFinEquiv.symm I with ⟨i₁, i₂⟩
    rcases hJ : finProdFinEquiv.symm J with ⟨j₁, j₂⟩
    have hY₁ := congrFun (congrFun chk₁.hdecomp i₁) j₁
    have hY₂ := congrFun (congrFun chk₂.hdecomp i₂) j₂
    simp only [Matrix.reindex_apply, Matrix.submatrix_apply, Matrix.kroneckerMap_apply,
      Matrix.add_apply, Matrix.sub_apply, Matrix.smul_apply, Matrix.map_apply,
      Int.coe_castRingHom, smul_eq_mul, G_out_int, Z_out_int, L_out, hI, hJ]
    rw [hY₁, hY₂]
    simp only [Matrix.add_apply, Matrix.smul_apply, Matrix.map_apply, Int.coe_castRingHom,
      smul_eq_mul, Int.cast_add, Int.cast_mul, Int.cast_pow, Int.cast_natCast]
    have hb_sum : (p : ℂ) ^ (-((b₁ + b₂ : ℕ) : ℤ)) =
        (p : ℂ) ^ (-(b₁ : ℤ)) * (p : ℂ) ^ (-(b₂ : ℤ)) := by
      rw [← zpow_add₀ hpC_ne]; congr 1; push_cast; ring
    rw [hb_sum]
    calc (((p : ℂ) ^ (-(b₁ : ℤ)) * (chk₁.Z_int i₁ j₁ : ℂ) +
            (p : ℂ) ^ q₁ * (chk₁.G_int i₁ j₁ : ℂ) + chk₁.L i₁ j₁) *
          ((p : ℂ) ^ (-(b₂ : ℤ)) * (chk₂.Z_int i₂ j₂ : ℂ) +
            (p : ℂ) ^ q₂ * (chk₂.G_int i₂ j₂ : ℂ) + chk₂.L i₂ j₂))
        = (p : ℂ) ^ (-(b₁ : ℤ)) * (p : ℂ) ^ (-(b₂ : ℤ)) *
            ((chk₁.Z_int i₁ j₁ : ℂ) * (chk₂.Z_int i₂ j₂ : ℂ)) +
          (((p : ℂ) ^ q₁ * (p : ℂ) ^ (-(b₂ : ℤ))) * ((chk₁.G_int i₁ j₁ : ℂ) * (chk₂.Z_int i₂ j₂ : ℂ)) +
           ((p : ℂ) ^ (-(b₁ : ℤ)) * (p : ℂ) ^ q₂) * ((chk₁.Z_int i₁ j₁ : ℂ) * (chk₂.G_int i₂ j₂ : ℂ)) +
           ((p : ℂ) ^ q₁ * (p : ℂ) ^ q₂) * ((chk₁.G_int i₁ j₁ : ℂ) * (chk₂.G_int i₂ j₂ : ℂ))) +
          (chk₁.L i₁ j₁ * ((p : ℂ) ^ (-(b₂ : ℤ)) * (chk₂.Z_int i₂ j₂ : ℂ) +
              (p : ℂ) ^ q₂ * (chk₂.G_int i₂ j₂ : ℂ) + chk₂.L i₂ j₂) +
            (((p : ℂ) ^ (-(b₁ : ℤ)) * (chk₁.Z_int i₁ j₁ : ℂ) +
              (p : ℂ) ^ q₁ * (chk₁.G_int i₁ j₁ : ℂ) + chk₁.L i₁ j₁) - chk₁.L i₁ j₁) * chk₂.L i₂ j₂) := by
          ring
      _ = _ := by
          rw [← hmod_term1, ← hmod_term2, ← hmod_term3]
          ring
  have hL_bd : frobNorm L_out ≤ (frobNorm Y₁ + ε₁) * (V₂ + ε₂) - frobNorm Y₁ * V₂ := by
    have h1 : frobNorm (Matrix.reindex finProdFinEquiv finProdFinEquiv (Matrix.kroneckerMap (· * ·) chk₁.L Y₂)) ≤
        ε₁ * V₂ := by
      rw [frobNorm_reindex_eq, frobNorm_kronecker_eq]
      exact mul_le_mul chk₁.hL hV₂ (frobNorm_nonneg Y₂) hε₁
    have h2 : frobNorm (Matrix.reindex finProdFinEquiv finProdFinEquiv (Matrix.kroneckerMap (· * ·) (Y₁ - chk₁.L) chk₂.L)) ≤
        (frobNorm Y₁ + ε₁) * ε₂ := by
      have hYL : frobNorm (Y₁ - chk₁.L) ≤ frobNorm Y₁ + ε₁ := by
        linarith [frobNorm_sub_le Y₁ chk₁.L, chk₁.hL]
      rw [frobNorm_reindex_eq, frobNorm_kronecker_eq]
      exact mul_le_mul hYL chk₂.hL (frobNorm_nonneg chk₂.L) (add_nonneg (frobNorm_nonneg Y₁) hε₁)
    have hid : ε₁ * V₂ + (frobNorm Y₁ + ε₁) * ε₂ =
        (frobNorm Y₁ + ε₁) * (V₂ + ε₂) - frobNorm Y₁ * V₂ := by ring
    calc frobNorm L_out
        ≤ frobNorm (Matrix.reindex finProdFinEquiv finProdFinEquiv (Matrix.kroneckerMap (· * ·) chk₁.L Y₂)) +
            frobNorm (Matrix.reindex finProdFinEquiv finProdFinEquiv (Matrix.kroneckerMap (· * ·) (Y₁ - chk₁.L) chk₂.L)) :=
          frobNorm_add_le _ _
      _ ≤ ε₁ * V₂ + (frobNorm Y₁ + ε₁) * ε₂ := add_le_add h1 h2
      _ = (frobNorm Y₁ + ε₁) * (V₂ + ε₂) - frobNorm Y₁ * V₂ := hid
  let chk : QuantizedModularCheck
      (Matrix.reindex finProdFinEquiv finProdFinEquiv (Matrix.kroneckerMap (· * ·) Y₁ Y₂)) p (b₁ + b₂) q_out
      ((frobNorm Y₁ + ε₁) * (V₂ + ε₂) - frobNorm Y₁ * V₂) :=
    ⟨hp, hq_out, Z_out_int, G_out_int, L_out, hdecomp, hL_bd⟩
  refine ⟨chk, ?_⟩
  ext I J
  dsimp only [QuantizedModularCheck.Z, chk, Z_out_int]
  simp only [Matrix.smul_apply, Matrix.map_apply, Matrix.reindex_apply, Matrix.submatrix_apply,
    Matrix.kroneckerMap_apply, Int.coe_castRingHom, smul_eq_mul, Int.cast_mul]
  have hb_sum : (p : ℂ) ^ (-((b₁ + b₂ : ℕ) : ℤ)) =
      (p : ℂ) ^ (-(b₁ : ℤ)) * (p : ℂ) ^ (-(b₂ : ℤ)) := by
    rw [← zpow_add₀ hpC_ne]; congr 1; push_cast; ring
  rw [hb_sum]
  ring

/-- **Depth-`M` Kronecker Two-Error Expansion (`(M - 1) * b < q`):**
Composing `kronPow Y M` preserves `QuantizedModularCheck` at effective scale `M * b`, degraded
modulus `q - (M - 1) * b`, and residual ceiling `(‖Y‖_F + ε)^M - ‖Y‖_F^M`. -/
theorem kronecker_two_error_expansion {d p b q : ℕ}
    {Y : Matrix (Fin d) (Fin d) ℂ} {ε : ℝ} (hε : 0 ≤ ε)
    (chk : QuantizedModularCheck Y p b q ε) :
    ∀ M : ℕ, 1 ≤ M → (M - 1) * b < q →
      ∃ out : QuantizedModularCheck (kronPow Y M) p (M * b) (q - (M - 1) * b)
          ((frobNorm Y + ε) ^ M - frobNorm Y ^ M),
        out.Z = kronPow chk.Z M
  | 0, hM, _ => by omega
  | 1, _, hq => by
    let Z1_int : Matrix (Fin (1 * d)) (Fin (1 * d)) ℤ :=
      Matrix.reindex finProdFinEquiv finProdFinEquiv
        (Matrix.kroneckerMap (· * ·) (1 : Matrix (Fin 1) (Fin 1) ℤ) chk.Z_int)
    let G1_int : Matrix (Fin (1 * d)) (Fin (1 * d)) ℤ :=
      Matrix.reindex finProdFinEquiv finProdFinEquiv
        (Matrix.kroneckerMap (· * ·) (1 : Matrix (Fin 1) (Fin 1) ℤ) chk.G_int)
    let L1 : Matrix (Fin (1 * d)) (Fin (1 * d)) ℂ :=
      Matrix.reindex finProdFinEquiv finProdFinEquiv
        (Matrix.kroneckerMap (· * ·) (1 : Matrix (Fin 1) (Fin 1) ℂ) chk.L)
    have hdecomp1 : kronPow Y 1 =
        ((p : ℂ) ^ (-((1 * b : ℕ) : ℤ))) • (Z1_int.map (Int.castRingHom ℂ)) +
        ((p : ℂ) ^ ((q - (1 - 1) * b : ℕ))) • (G1_int.map (Int.castRingHom ℂ)) + L1 := by
      change Matrix.reindex finProdFinEquiv finProdFinEquiv
          (Matrix.kroneckerMap (· * ·) (1 : Matrix (Fin 1) (Fin 1) ℂ) Y) =
        ((p : ℂ) ^ (-((1 * b : ℕ) : ℤ))) • (Z1_int.map (Int.castRingHom ℂ)) +
        ((p : ℂ) ^ ((q - (1 - 1) * b : ℕ))) • (G1_int.map (Int.castRingHom ℂ)) + L1
      ext I J
      rcases hI : finProdFinEquiv.symm I with ⟨i₁, i₂⟩
      rcases hJ : finProdFinEquiv.symm J with ⟨j₁, j₂⟩
      have hi1 : i₁ = 0 := Subsingleton.elim i₁ 0
      have hj1 : j₁ = 0 := Subsingleton.elim j₁ 0
      subst hi1; subst hj1
      have hY := congrFun (congrFun chk.hdecomp i₂) j₂
      simp only [Z1_int, G1_int, L1, Matrix.reindex_apply, Matrix.submatrix_apply,
        Matrix.kroneckerMap_apply, Matrix.add_apply, Matrix.smul_apply, Matrix.map_apply,
        Int.coe_castRingHom, smul_eq_mul, hI, hJ, Matrix.one_apply_eq, one_mul, Nat.sub_self,
        zero_mul, Nat.sub_zero]
      exact hY
    have hL1 : frobNorm L1 ≤ (frobNorm Y + ε) ^ 1 - frobNorm Y ^ 1 := by
      have hid : (frobNorm Y + ε) ^ 1 - frobNorm Y ^ 1 = ε := by ring
      rw [hid]
      dsimp only [L1]
      rw [frobNorm_reindex_eq, frobNorm_kronecker_eq, frobNorm_one]
      simpa using chk.hL
    let out : QuantizedModularCheck (kronPow Y 1) p (1 * b) (q - (1 - 1) * b)
        ((frobNorm Y + ε) ^ 1 - frobNorm Y ^ 1) :=
      ⟨chk.hp, by simpa using chk.hq, Z1_int, G1_int, L1, hdecomp1, hL1⟩
    refine ⟨out, ?_⟩
    change ((p : ℂ) ^ (-((1 * b : ℕ) : ℤ))) • (Z1_int.map (Int.castRingHom ℂ)) =
      Matrix.reindex finProdFinEquiv finProdFinEquiv
        (Matrix.kroneckerMap (· * ·) (1 : Matrix (Fin 1) (Fin 1) ℂ) chk.Z)
    ext I J
    dsimp only [QuantizedModularCheck.Z, Z1_int]
    simp only [Matrix.smul_apply, Matrix.map_apply, Matrix.reindex_apply, Matrix.submatrix_apply,
      Matrix.kroneckerMap_apply, Int.coe_castRingHom, smul_eq_mul, Int.cast_mul]
    have hi1 : (finProdFinEquiv.symm I).1 = 0 := Subsingleton.elim _ 0
    have hj1 : (finProdFinEquiv.symm J).1 = 0 := Subsingleton.elim _ 0
    rw [hi1, hj1, Matrix.one_apply_eq, Matrix.one_apply_eq]
    simp
  | m + 2, _, hq => by
    have hq_prev : (m + 1 - 1) * b < q := by
      have hle : (m + 1 - 1) * b ≤ (m + 2 - 1) * b := Nat.mul_le_mul_right b (by omega)
      omega
    obtain ⟨prev, hprevZ⟩ := kronecker_two_error_expansion hε chk (m + 1) (by omega) hq_prev
    have hm1 : (m + 2 - 1) * b = (m + 1) * b := by simp
    have hm0 : (m + 1 - 1) * b = m * b := by simp
    have hmul_step : (m + 1) * b = m * b + b := by ring
    have hq_out : 0 < q - (m + 2 - 1) * b := by rw [hm1]; omega
    have hq1 : (q - (m + 2 - 1) * b) + b ≤ q - (m + 1 - 1) * b := by
      rw [hm1, hm0, hmul_step]; omega
    have hq2 : (q - (m + 2 - 1) * b) + (m + 1) * b ≤ q := by rw [hm1]; omega
    have hε_prev : 0 ≤ (frobNorm Y + ε) ^ (m + 1) - frobNorm Y ^ (m + 1) := by
      refine sub_nonneg.mpr (pow_le_pow_left₀ (frobNorm_nonneg _) ?_ (m + 1))
      linarith
    obtain ⟨comb, hcombZ⟩ := kronecker_combine prev chk hq_out hq1 hq2 le_rfl hε_prev hε
    have hb_eq : (m + 1) * b + b = (m + 2) * b := by ring
    have hcast : (-(((m + 2) * b : ℕ) : ℤ)) = (-(((m + 1) * b + b : ℕ) : ℤ)) := by
      rw [hb_eq]
    have hV₁ : frobNorm (kronPow Y (m + 1)) = frobNorm Y ^ (m + 1) :=
      frobNorm_kronPow_eq Y (m + 1) (by omega)
    have hbd_eq : (frobNorm (kronPow Y (m + 1)) +
          ((frobNorm Y + ε) ^ (m + 1) - frobNorm Y ^ (m + 1))) * (frobNorm Y + ε) -
        frobNorm (kronPow Y (m + 1)) * frobNorm Y =
        (frobNorm Y + ε) ^ (m + 2) - frobNorm Y ^ (m + 2) := by
      rw [hV₁]
      ring
    let out : QuantizedModularCheck (kronPow Y (m + 2)) p ((m + 2) * b) (q - (m + 2 - 1) * b)
        ((frobNorm Y + ε) ^ (m + 2) - frobNorm Y ^ (m + 2)) :=
      { hp := comb.hp
        hq := comb.hq
        Z_int := comb.Z_int
        G_int := comb.G_int
        L := comb.L
        hdecomp := by
          change Matrix.reindex finProdFinEquiv finProdFinEquiv
            (Matrix.kroneckerMap (· * ·) (kronPow Y (m + 1)) Y) = _
          rw [hcast]
          exact comb.hdecomp
        hL := by
          rw [← hbd_eq]
          exact comb.hL }
    refine ⟨out, ?_⟩
    have hZ_eq : out.Z = comb.Z := by
      dsimp only [QuantizedModularCheck.Z, out]
      rw [hcast]
      rfl
    rw [hZ_eq, hcombZ, hprevZ]
    rfl

/-- **Depth-`M` Kronecker Conditional Rank Floor:**
If `(M - 1) * b < q`, `(kronPow Y M)` has left inverse `Yinv`, and
`frobNorm Yinv * ((frobNorm Y + ε)^M - frobNorm Y^M) < 1`, then `(kronPow chk.Z M).rank`
obeys the degraded depth-`M` lower bound on dimension `d ^ M`. -/
theorem depth_M_kronecker_certified_rank_floor
    {d p b q M : ℕ} (hd : 0 < d) (hM : 1 ≤ M) (hq : (M - 1) * b < q)
    {Y : Matrix (Fin d) (Fin d) ℂ} {ε : ℝ} (hε : 0 ≤ ε)
    (chk : QuantizedModularCheck Y p b q ε)
    (Yinv : Matrix (Fin (d ^ M)) (Fin (d ^ M)) ℂ) (hinv : Yinv * kronPow Y M = 1)
    (hLinv : frobNorm Yinv * ((frobNorm Y + ε) ^ M - frobNorm Y ^ M) < 1) :
    let ε_M : ℝ := (frobNorm Y + ε) ^ M - frobNorm Y ^ M
    (1 - depthStabilityExponent b q M) * ((d ^ M : ℕ) : ℝ) -
      (((d ^ M : ℕ) : ℝ) / (((b : ℝ) + (q : ℝ)) * Real.logb 2 (p : ℝ))) *
        Real.logb 2 ((frobNorm (kronPow Y M) + ε_M) / Real.sqrt ((d ^ M : ℕ) : ℝ)) ≤
      ((kronPow chk.Z M).rank : ℝ) := by
  classical
  obtain ⟨out, houtZ⟩ := kronecker_two_error_expansion hε chk M hM hq
  have hdM : 0 < d ^ M := Nat.pow_pos hd
  have hL_inv_mul : frobNorm (Yinv * out.L) < 1 := by
    calc frobNorm (Yinv * out.L)
        ≤ frobNorm Yinv * frobNorm out.L := frobNorm_mul_le _ _
      _ ≤ frobNorm Yinv * ((frobNorm Y + ε) ^ M - frobNorm Y ^ M) :=
          mul_le_mul_of_nonneg_left out.hL (frobNorm_nonneg Yinv)
      _ < 1 := hLinv
  have hcert := certified_rank_floor_single_layer hdM (kronPow Y M) Yinv hinv _ out hL_inv_mul
  have hsum_eq : ((M * b : ℕ) : ℝ) + ((q - (M - 1) * b : ℕ) : ℝ) = (b : ℝ) + (q : ℝ) := by
    have hle : (M - 1) * b ≤ q := hq.le
    have hsub : ((q - (M - 1) * b : ℕ) : ℝ) = (q : ℝ) - (((M - 1 : ℕ) : ℝ) * (b : ℝ)) := by
      rw [Nat.cast_sub hle, Nat.cast_mul]
    have hM1 : ((M - 1 : ℕ) : ℝ) = (M : ℝ) - 1 := by rw [Nat.cast_sub hM, Nat.cast_one]
    rw [hsub, hM1]
    push_cast
    ring
  dsimp only [certifiedRankFloor] at hcert
  rw [stabilityExponent_depth_eq hM hq, hsum_eq, houtZ] at hcert
  exact hcert

/-!
## 3. Sharp Depth Collapse Barriers (`q < (M - 1) * b` and `q ≤ (M - 1) * b`)
-/

/-- **Cross-Term Integrality Failure Beyond Critical Depth (`q < (M - 1) * b`):**
Constructs explicit `1 × 1` factors `Z_i = p^{-b} • I₁` and `G_0 = p^q • I₁` whose modular
cross-term `G_0 * ∏_{i > 0} Z_i` strictly fails integrality (`¬ ∃ k : ℤ, ...`). -/
theorem critical_depth_collapse_witness
    {p b q M : ℕ} (hp : Nat.Prime p) (hq : 1 ≤ q) (_hb : 1 ≤ b) (hM : 2 ≤ M)
    (hcrit : q < (M - 1) * b) :
    let G0 : ℂ := (p : ℂ) ^ (q : ℕ)
    let Z_tail : ℂ := ((p : ℂ) ^ (-(b : ℤ))) ^ (M - 1)
    ¬ ∃ k : ℤ, (k : ℂ) = G0 * Z_tail := by
  intro G0 Z_tail ⟨k, hk⟩
  let _ := hq
  let _ := hM
  have hp_gt1 : (1 : ℝ) < (p : ℝ) := by exact_mod_cast hp.one_lt
  have hpC_ne : (p : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr hp.ne_zero
  have hval : G0 * Z_tail = (p : ℂ) ^ ((q : ℤ) - (((M - 1) * b : ℕ) : ℤ)) := by
    dsimp [G0, Z_tail]
    rw [← zpow_natCast (p : ℂ) q, ← zpow_natCast ((p : ℂ) ^ (-(b : ℤ))) (M - 1), ← zpow_mul,
      ← zpow_add₀ hpC_ne]
    congr 1
    ring
  rw [hval] at hk
  have hk_norm : ‖(k : ℂ)‖ = (p : ℝ) ^ ((q : ℝ) - (((M - 1) * b : ℕ) : ℝ)) := by
    rw [hk, norm_zpow, Complex.norm_natCast, ← Real.rpow_intCast]
    congr 1
    simp
  have hexp_neg : (q : ℝ) - (((M - 1) * b : ℕ) : ℝ) < 0 := by
    have : (q : ℝ) < (((M - 1) * b : ℕ) : ℝ) := by exact_mod_cast hcrit
    linarith
  have hlt1 : ‖(k : ℂ)‖ < 1 := by
    rw [hk_norm]
    exact Real.rpow_lt_one_of_one_lt_of_neg hp_gt1 hexp_neg
  have hpos : 0 < ‖(k : ℂ)‖ := by
    rw [hk_norm]
    exact Real.rpow_pos_of_pos (lt_trans zero_lt_one hp_gt1) _
  have hk0 : k ≠ 0 := by
    intro h0; subst h0; simp at hpos
  have hk_ge1 : (1 : ℝ) ≤ ‖(k : ℂ)‖ := by
    have h1 : (1 : ℤ) ≤ |k| := Int.one_le_abs hk0
    have h1R : (1 : ℝ) ≤ |(k : ℝ)| := by exact_mod_cast h1
    simpa using h1R
  linarith

private lemma exists_bounded_sum_eq :
    ∀ (n q b : ℕ), q ≤ n * b → ∃ e : Fin n → ℕ, (∀ j, e j ≤ b) ∧ (∑ j : Fin n, e j = q)
  | 0, q, b, h => ⟨Fin.elim0, fun j => Fin.elim0 j, by simp; omega⟩
  | n + 1, q, b, h => by
    let e0 : ℕ := min q b
    have he0_le_q : e0 ≤ q := min_le_left q b
    have he0_le_b : e0 ≤ b := min_le_right q b
    have hrem : q - e0 ≤ n * b := by
      have : n * b + b = (n + 1) * b := by ring
      omega
    obtain ⟨er, her_le, her_sum⟩ := exists_bounded_sum_eq n (q - e0) b hrem
    refine ⟨Fin.cons e0 er, ?_, ?_⟩
    · intro j
      exact Fin.cases he0_le_b her_le j
    · rw [Fin.sum_univ_succ]
      simp only [Fin.cons_zero, Fin.cons_succ]
      rw [her_sum]
      omega

/-- **Exact Critical Depth Rank Collapse Witness (`q ≤ (M - 1) * b`):**
For ANY dimension `1 ≤ d`, prime `p`, `1 ≤ q`, `1 ≤ b`, and depth `M ≥ 2` at or beyond the
critical horizon `q ≤ (M - 1) * b`, there exist `M` layers with **zero continuous noise (`L = 0`)**
whose composed target product equals `I_d` (rank `d`) while `matProd M (fun i => (chk i).Z) = 0`
the quantized product `matProd M (fun i => (chk i).Z) = 0` (**exact rank `0`**). Demonstrates
that zero-rank composed products can occur for some noiseless sequences in this common-scale
prime-power model whenever `q ≤ (M - 1) * b`, limiting any uniform rank lower bound beyond `(M - 1) * b < q`. -/
theorem critical_depth_zero_rank_spoof
    {d p b q M : ℕ} (_hd : 1 ≤ d) (hp : Nat.Prime p) (hq : 1 ≤ q) (_hb : 1 ≤ b) (hM : 2 ≤ M)
    (hcrit : q ≤ (M - 1) * b) :
    ∃ (Y : Fin M → Matrix (Fin d) (Fin d) ℂ)
      (chk : ∀ i : Fin M, QuantizedModularCheck (Y i) p b q 0),
      matProd M Y = 1 ∧
      matProd M (fun i => (chk i).Z) = 0 := by
  obtain ⟨n, rfl⟩ := Nat.exists_eq_succ_of_ne_zero (by omega : M ≠ 0)
  have hcrit' : q ≤ n * b := by simpa using hcrit
  obtain ⟨e, he_le, he_sum⟩ := exists_bounded_sum_eq n q b hcrit'
  have hpC_ne : (p : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr hp.ne_zero
  let Y : Fin (n + 1) → Matrix (Fin d) (Fin d) ℂ :=
    Fin.cases ((p : ℂ) ^ (q : ℕ) • (1 : Matrix (Fin d) (Fin d) ℂ))
      (fun j => (p : ℂ) ^ (-((e j : ℕ) : ℤ)) • (1 : Matrix (Fin d) (Fin d) ℂ))
  let Z_int : Fin (n + 1) → Matrix (Fin d) (Fin d) ℤ :=
    Fin.cases 0 (fun j => (((p : ℤ) ^ (b - e j)) : ℤ) • (1 : Matrix (Fin d) (Fin d) ℤ))
  let G_int : Fin (n + 1) → Matrix (Fin d) (Fin d) ℤ :=
    Fin.cases 1 (fun _ => 0)
  have hdecomp : ∀ i : Fin (n + 1), Y i =
      ((p : ℂ) ^ (-(b : ℤ))) • ((Z_int i).map (Int.castRingHom ℂ)) +
      ((p : ℂ) ^ (q : ℕ)) • ((G_int i).map (Int.castRingHom ℂ)) + 0 := by
    intro i
    refine Fin.cases ?_ ?_ i
    · simp [Y, Z_int, G_int]
    · intro j
      have hmap_Z : ((Z_int j.succ).map (Int.castRingHom ℂ)) =
          ((p : ℂ) ^ (b - e j : ℕ)) • (1 : Matrix (Fin d) (Fin d) ℂ) := by
        ext r s
        simp only [Z_int, Fin.cases_succ, Matrix.map_apply, Matrix.smul_apply, smul_eq_mul,
          Int.coe_castRingHom, Int.cast_mul, Int.cast_pow, Int.cast_natCast]
        by_cases hrs : r = s
        · subst hrs; simp
        · simp [hrs]
      have hmap_G : ((G_int j.succ).map (Int.castRingHom ℂ)) = 0 := by
        simp [G_int]
      have hexp : -(b : ℤ) + ((b - e j : ℕ) : ℤ) = -((e j : ℕ) : ℤ) := by
        have hle := he_le j
        omega
      rw [hmap_Z, hmap_G, smul_zero, add_zero, add_zero, smul_smul, ← zpow_natCast,
        ← zpow_add₀ hpC_ne, hexp]
      simp [Y]
  let chk : ∀ i : Fin (n + 1), QuantizedModularCheck (Y i) p b q 0 := fun i =>
    { hp := hp
      hq := hq
      Z_int := Z_int i
      G_int := G_int i
      L := 0
      hL := by simp
      hdecomp := hdecomp i }
  have hmatProd_smul : ∀ (k : ℕ) (c : Fin k → ℂ),
      matProd k (fun i => c i • (1 : Matrix (Fin d) (Fin d) ℂ)) =
      (∏ i : Fin k, c i) • (1 : Matrix (Fin d) (Fin d) ℂ) := by
    intro k
    induction k with
    | zero => intro c; simp [matProd]
    | succ k ih =>
      intro c
      dsimp [matProd]
      rw [ih (fun i => c i.succ), Matrix.smul_mul, Matrix.mul_smul, Matrix.one_mul,
        smul_smul, Fin.prod_univ_succ]
  have hprod_zpow : ∀ (k : ℕ) (f : Fin k → ℕ),
      (∏ j : Fin k, (p : ℂ) ^ (-((f j : ℕ) : ℤ))) =
      (p : ℂ) ^ (-(((∑ j : Fin k, f j) : ℕ) : ℤ)) := by
    intro k
    induction k with
    | zero => intro f; simp
    | succ k ih =>
      intro f
      rw [Fin.prod_univ_succ, Fin.sum_univ_succ, ih (fun j => f j.succ), ← zpow_add₀ hpC_ne]
      congr 1
      push_cast
      ring
  have hY_prod : matProd (n + 1) Y = 1 := by
    dsimp [matProd]
    have htail : (fun j : Fin n => Y j.succ) =
        fun j : Fin n => (p : ℂ) ^ (-((e j : ℕ) : ℤ)) • (1 : Matrix (Fin d) (Fin d) ℂ) := rfl
    rw [htail, hmatProd_smul n (fun j => (p : ℂ) ^ (-((e j : ℕ) : ℤ))), hprod_zpow n e, he_sum]
    have hY0 : Y 0 = (p : ℂ) ^ (q : ℕ) • (1 : Matrix (Fin d) (Fin d) ℂ) := rfl
    rw [hY0, Matrix.smul_mul, Matrix.mul_smul, Matrix.one_mul, smul_smul, ← zpow_natCast,
      ← zpow_add₀ hpC_ne, add_neg_cancel, zpow_zero, one_smul]
  have hZ_prod : matProd (n + 1) (fun i => (chk i).Z) = 0 := by
    dsimp [matProd]
    have hZ0 : (chk 0).Z = 0 := by
      simp [chk, QuantizedModularCheck.Z, Z_int]
    rw [hZ0, Matrix.zero_mul]
  exact ⟨Y, chk, hY_prod, hZ_prod⟩

end RankGuard
end
