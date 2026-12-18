module

public import Mathlib.LinearAlgebra.Matrix.GeneralLinearGroup.Defs
public import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
public import Mathlib.LinearAlgebra.Matrix.Kronecker
public import Mathlib.LinearAlgebra.Matrix.Rank
public import Mathlib.LinearAlgebra.FreeModule.PID
public import Mathlib.Analysis.SpecialFunctions.Log.Base
public import Mathlib.Analysis.MeanInequalities
public import Mathlib.Analysis.InnerProductSpace.GramSchmidtOrtho
public import Mathlib.Analysis.InnerProductSpace.PiL2
public import Mathlib.Analysis.Matrix.Spectrum
public import Mathlib.Analysis.Matrix.PosDef
public import Mathlib.Data.Nat.Factorization.Basic
public import Mathlib.Algebra.BigOperators.Group.Finset.Basic

/-!
# SNF Valuations, Unimodular Row Annihilation, and Complex Frobenius Geometry

Standalone foundation for `RankGuard`:
1. Unimodular Smith Normal Form certificates over `ℤ`, prime-power valuation deficits
   `localDeficit`, and `adelic_matrix_product_inequality`.
2. Complex matrix Frobenius norm `frobNorm`, triangle/submultiplicativity/Kronecker laws,
   and spectral AM-GM determinant bounds `norm_det_le_frob_div_sqrt_pow`.
3. PID Smith Normal Form row annihilation `int_matrix_unimodular_annihilate_rows` and
   left-inverse perturbation invertibility `det_sub_ne_zero_of_inv_mul_frob_lt_one`.
-/

@[expose] public section
noncomputable section
open scoped BigOperators Classical Matrix RealInnerProductSpace
open InnerProductSpace

namespace RankGuard

/-!
## 1. Explicit Smith Normal Form Certificate & Adelic Valuation Inequality
-/

/-- Rectangular `m × n` integer matrix placing `d : Fin r → ℕ` on the top-left diagonal. -/
def snfDiag {m n r : ℕ} (_hm : r ≤ m) (_hn : r ≤ n) (d : Fin r → ℕ) :
    Matrix (Fin m) (Fin n) ℤ :=
  fun i j =>
    if h : (i : ℕ) = (j : ℕ) ∧ (i : ℕ) < r then
      (d ⟨i.val, h.2⟩ : ℤ)
    else 0

/-- Unimodular SNF certificate `P * M * Q = snfDiag d` over `ℤ`. -/
structure SNFCertificate {m n : ℕ} (M : Matrix (Fin m) (Fin n) ℤ) (r : ℕ) (d : Fin r → ℕ) where
  hr_pos : 0 < r
  hm     : r ≤ m
  hn     : r ≤ n
  hpos   : ∀ i : Fin r, 0 < d i
  hdvd   : ∀ i j : Fin r, i ≤ j → d i ∣ d j
  P      : Matrix.GeneralLinearGroup (Fin m) ℤ
  Q      : Matrix.GeneralLinearGroup (Fin n) ℤ
  heq    : P.1 * M * Q.1 = snfDiag hm hn d

/-- Squared Frobenius norm of an integer matrix over `ℝ`. -/
def frobeniusNormSq {m n : ℕ} (M : Matrix (Fin m) (Fin n) ℤ) : ℝ :=
  ∑ i : Fin m, ∑ j : Fin n, ((M i j : ℝ) ^ 2)

/-- Product of all invariant factors `∏ᵢ dᵢ`. -/
def snfProduct {r : ℕ} (d : Fin r → ℕ) : ℕ :=
  ∏ i : Fin r, d i

/-- `p`-adic valuation exponent `v_p(d_i)` of the `i`-th invariant factor. -/
def snfValuation {r : ℕ} (d : Fin r → ℕ) (p : ℕ) (i : Fin r) : ℕ :=
  (d i).factorization p

/-- Valuation spread between extremal Smith invariant factors at prime `p`. -/
def bruhatTitsSpan {r : ℕ} (hr : 0 < r) (d : Fin r → ℕ) (p : ℕ) : ℕ :=
  snfValuation d p ⟨r - 1, Nat.sub_lt hr Nat.one_pos⟩ -
  snfValuation d p ⟨0, hr⟩

/-- Local `p`-adic rank score `L_p(M) = log₂ (∑ i, p^{-v_p(d_i)})`. -/
def localScore {r : ℕ} (d : Fin r → ℕ) (p : ℕ) : ℝ :=
  Real.logb 2 (∑ i : Fin r, ((p : ℝ) ^ (-(snfValuation d p i : ℤ))))

/-- Local rank deficit at prime `p`: `δ_p(M) = log₂ r - L_p(M) ≥ 0`. -/
def localDeficit {r : ℕ} (d : Fin r → ℕ) (p : ℕ) : ℝ :=
  Real.logb 2 (r : ℝ) - localScore d p

/-- Finite support of prime divisors of `snfProduct d`. -/
def activePrimes {r : ℕ} (d : Fin r → ℕ) : Finset ℕ :=
  (snfProduct d).primeFactors

private lemma snfProduct_pos {r : ℕ} {d : Fin r → ℕ} (hpos : ∀ i, 0 < d i) :
    0 < snfProduct d :=
  Finset.prod_pos fun i _ => hpos i

private lemma prime_term_pos {p : ℕ} (hp : p.Prime) (k : ℕ) :
    (0 : ℝ) < (p : ℝ) ^ (-(k : ℤ)) :=
  zpow_pos (Nat.cast_pos.mpr hp.pos) _

private lemma prime_term_le_one {p : ℕ} (hp : p.Prime) (k : ℕ) :
    (p : ℝ) ^ (-(k : ℤ)) ≤ 1 := by
  rw [zpow_neg, zpow_natCast]
  exact inv_le_one_of_one_le₀ (one_le_pow₀ (by exact_mod_cast hp.one_lt.le))

private lemma localDeficit_nonneg {r : ℕ} {d : Fin r → ℕ}
    (hr : 0 < r) {p : ℕ} (hp : p.Prime) :
    0 ≤ localDeficit d p := by
  unfold localDeficit localScore
  have hsum_pos : 0 < ∑ i : Fin r, (p : ℝ) ^ (-(snfValuation d p i : ℤ)) :=
    Finset.sum_pos (fun i _ => prime_term_pos hp _) ⟨⟨0, hr⟩, Finset.mem_univ _⟩
  have hsum_le : ∑ i : Fin r, (p : ℝ) ^ (-(snfValuation d p i : ℤ)) ≤ (r : ℝ) := by
    calc
      ∑ i : Fin r, (p : ℝ) ^ (-(snfValuation d p i : ℤ))
          ≤ ∑ _i : Fin r, (1 : ℝ) := Finset.sum_le_sum fun i _ => prime_term_le_one hp _
      _ = (r : ℝ) := by simp
  exact sub_nonneg.mpr (Real.logb_le_logb_of_le (by norm_num) hsum_pos hsum_le)

/-- Outside `activePrimes d`, the local rank deficit vanishes identically. -/
theorem localDeficit_eq_zero_of_not_mem {r : ℕ} {d : Fin r → ℕ}
    (_hr : 0 < r) (hpos : ∀ i, 0 < d i) {p : ℕ} (hp : p.Prime)
    (hmem : p ∉ activePrimes d) :
    localDeficit d p = 0 := by
  have hprod_ne : snfProduct d ≠ 0 := (snfProduct_pos hpos).ne'
  have hndvd_prod : ¬ p ∣ snfProduct d := by
    intro hdvd
    exact hmem (Nat.mem_primeFactors.mpr ⟨hp, hdvd, hprod_ne⟩)
  have hval_zero : ∀ i : Fin r, snfValuation d p i = 0 := by
    intro i
    have hndvd_i : ¬ p ∣ d i := fun hi =>
      hndvd_prod (hi.trans (Finset.dvd_prod_of_mem _ (Finset.mem_univ i)))
    exact Nat.factorization_eq_zero_of_not_dvd hndvd_i
  unfold localDeficit localScore
  simp [hval_zero]

/-- Positive valuation spread implies strictly positive local rank deficit. -/
theorem localDeficit_pos_of_bruhatTitsSpan_pos {r : ℕ} {d : Fin r → ℕ}
    (hr : 0 < r) {p : ℕ} (hp : p.Prime) (hbt : 0 < bruhatTitsSpan hr d p) :
    0 < localDeficit d p := by
  unfold bruhatTitsSpan at hbt
  set i_top : Fin r := ⟨r - 1, Nat.sub_lt hr Nat.one_pos⟩
  have hval_pos : 0 < snfValuation d p i_top := by omega
  have htop_lt_one : (p : ℝ) ^ (-(snfValuation d p i_top : ℤ)) < 1 := by
    rw [zpow_neg, zpow_natCast]
    have hp1 : (1 : ℝ) < (p : ℝ) := by exact_mod_cast hp.one_lt
    have hpow : (1 : ℝ) < (p : ℝ) ^ snfValuation d p i_top :=
      one_lt_pow₀ hp1 hval_pos.ne'
    exact inv_lt_one_of_one_lt₀ hpow
  have hsum_pos : 0 < ∑ i : Fin r, (p : ℝ) ^ (-(snfValuation d p i : ℤ)) :=
    Finset.sum_pos (fun i _ => prime_term_pos hp _) ⟨⟨0, hr⟩, Finset.mem_univ _⟩
  have hsum_lt : ∑ i : Fin r, (p : ℝ) ^ (-(snfValuation d p i : ℤ)) < (r : ℝ) := by
    calc
      ∑ i : Fin r, (p : ℝ) ^ (-(snfValuation d p i : ℤ))
          < ∑ _i : Fin r, (1 : ℝ) :=
        Finset.sum_lt_sum (fun i _ => prime_term_le_one hp _)
          ⟨i_top, Finset.mem_univ i_top, htop_lt_one⟩
      _ = (r : ℝ) := by simp
  unfold localDeficit localScore
  exact sub_pos.mpr (Real.logb_lt_logb (by norm_num) hsum_pos hsum_lt)

private lemma localDeficit_le_sum_val_mul_logb_div {r : ℕ} {d : Fin r → ℕ}
    (hr : 0 < r) {p : ℕ} (hp : p.Prime) :
    localDeficit d p ≤
      ((∑ i : Fin r, (snfValuation d p i : ℝ)) * Real.logb 2 (p : ℝ)) / (r : ℝ) := by
  have hr_pos : (0 : ℝ) < (r : ℝ) := Nat.cast_pos.mpr hr
  have hr_ne : (r : ℝ) ≠ 0 := hr_pos.ne'
  let w : Fin r → ℝ := fun _ => (r : ℝ)⁻¹
  let z : Fin r → ℝ := fun i => (p : ℝ) ^ (-(snfValuation d p i : ℤ))
  have hw_nonneg : ∀ i ∈ (Finset.univ : Finset (Fin r)), 0 ≤ w i := fun _ _ => inv_nonneg.mpr hr_pos.le
  have hw_sum : ∑ i : Fin r, w i = 1 := by simp [w, hr_ne]
  have hz_nonneg : ∀ i ∈ (Finset.univ : Finset (Fin r)), 0 ≤ z i := fun i _ =>
    (prime_term_pos hp _).le
  have hamgm := Real.geom_mean_le_arith_mean_weighted Finset.univ w z hw_nonneg hw_sum hz_nonneg
  have hprod_pos : 0 < ∏ i : Fin r, z i ^ w i :=
    Finset.prod_pos fun i _ => Real.rpow_pos_of_pos (prime_term_pos hp _) _
  have hlog := Real.logb_le_logb_of_le (by norm_num : (1 : ℝ) < 2) hprod_pos hamgm
  have hsum_pos : 0 < ∑ i : Fin r, z i :=
    Finset.sum_pos (fun i _ => prime_term_pos hp _) ⟨⟨0, hr⟩, Finset.mem_univ _⟩
  have hrhs : Real.logb 2 (∑ i : Fin r, w i * z i) =
      Real.logb 2 (∑ i : Fin r, z i) - Real.logb 2 (r : ℝ) := by
    have hfactor : ∑ i : Fin r, w i * z i = (∑ i : Fin r, z i) / (r : ℝ) := by
      simp [w, Finset.mul_sum, div_eq_mul_inv, mul_comm]
    rw [hfactor, Real.logb_div hsum_pos.ne' hr_ne]
  have hlhs : Real.logb 2 (∏ i : Fin r, z i ^ w i) =
      -(((∑ i : Fin r, (snfValuation d p i : ℝ)) * Real.logb 2 (p : ℝ)) / (r : ℝ)) := by
    have hprod_rw : ∏ i : Fin r, z i ^ w i =
        (p : ℝ) ^ (-((∑ i : Fin r, (snfValuation d p i : ℝ)) / (r : ℝ))) := by
      have hp_pos : (0 : ℝ) < (p : ℝ) := Nat.cast_pos.mpr hp.pos
      have hz_rpow : ∀ i : Fin r, z i ^ w i =
          (p : ℝ) ^ (-((snfValuation d p i : ℝ) / (r : ℝ))) := by
        intro i
        dsimp [z, w]
        rw [← Real.rpow_intCast (p : ℝ), ← Real.rpow_mul hp_pos.le]
        congr 1
        simp [div_eq_mul_inv, mul_comm]
      simp_rw [hz_rpow, ← Real.rpow_sum_of_pos hp_pos]
      congr 1
      simp [Finset.sum_neg_distrib, Finset.sum_div]
    rw [hprod_rw, Real.logb_rpow_eq_mul_logb_of_pos (Nat.cast_pos.mpr hp.pos)]
    ring
  rw [hlhs, hrhs] at hlog
  unfold localDeficit localScore
  change Real.logb 2 (r : ℝ) - Real.logb 2 (∑ i : Fin r, z i) ≤ _
  linarith

private lemma sum_activePrimes_localDeficit_le {r : ℕ} {d : Fin r → ℕ}
    (hr : 0 < r) (hpos : ∀ i, 0 < d i) :
    (∑ p ∈ activePrimes d, localDeficit d p) ≤ Real.logb 2 (snfProduct d : ℝ) / (r : ℝ) := by
  calc
    ∑ p ∈ activePrimes d, localDeficit d p
        ≤ ∑ p ∈ activePrimes d,
            ((∑ i : Fin r, (snfValuation d p i : ℝ)) * Real.logb 2 (p : ℝ)) / (r : ℝ) :=
          Finset.sum_le_sum fun p hp =>
            localDeficit_le_sum_val_mul_logb_div hr (Nat.prime_of_mem_primeFactors hp)
    _ = (∑ p ∈ activePrimes d,
            (∑ i : Fin r, (snfValuation d p i : ℝ)) * Real.logb 2 (p : ℝ)) / (r : ℝ) := by
          rw [← Finset.sum_div]
    _ = Real.logb 2 (snfProduct d : ℝ) / (r : ℝ) := by
          congr 1
          have hprod_ne : snfProduct d ≠ 0 := (snfProduct_pos hpos).ne'
          have hfac_eq : ∀ p, (snfProduct d).factorization p = ∑ i : Fin r, snfValuation d p i := by
            intro p
            unfold snfProduct snfValuation
            rw [Nat.factorization_prod (fun i _ => (hpos i).ne')]
            simp
          have hlog_prod :
              Real.logb 2 (snfProduct d : ℝ) =
                Real.logb 2 ((∏ p ∈ (snfProduct d).primeFactors, p ^ (snfProduct d).factorization p : ℕ) : ℝ) := by
            congr 2
            exact (Nat.prod_factorization_pow_eq_self hprod_ne).symm
          rw [hlog_prod]
          push_cast
          rw [Real.logb_prod]
          · refine Finset.sum_congr rfl fun p hp => ?_
            rw [Real.logb_pow, hfac_eq p]
            push_cast
            ring
          · intro p hp
            exact pow_ne_zero _ (Nat.cast_ne_zero.mpr (Nat.prime_of_mem_primeFactors hp).ne_zero)

private lemma exists_submatrix_det_ne_zero_of_left_inv {r m : ℕ}
    (L : Matrix (Fin r) (Fin m) ℤ) (U : Matrix (Fin m) (Fin r) ℤ)
    (hLU : L * U = 1) :
    ∃ I : Fin r ↪ Fin m, (U.submatrix I id).det ≠ 0 := by
  let Lq : Matrix (Fin r) (Fin m) ℚ := L.map (Int.castRingHom ℚ)
  let Uq : Matrix (Fin m) (Fin r) ℚ := U.map (Int.castRingHom ℚ)
  have hLUq : Lq * Uq = 1 := by
    ext i j
    simpa [Lq, Uq, Matrix.mul_apply, Matrix.one_apply] using
      congrArg (Int.cast : ℤ → ℚ) (congrFun (congrFun hLU i) j)
  have hspan : Submodule.span ℚ (Set.range (fun i : Fin m => Uq i)) = ⊤ := by
    rw [eq_top_iff]
    intro x _
    have hx : x = ∑ i : Fin m, (∑ j : Fin r, x j * Lq j i) • Uq i := by
      ext k
      simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
      calc
        x k = ∑ j : Fin r, x j * (1 : Matrix (Fin r) (Fin r) ℚ) j k := by
          simp [Matrix.one_apply]
        _ = ∑ j : Fin r, x j * (Lq * Uq) j k := by rw [hLUq]
        _ = ∑ j : Fin r, x j * ∑ i : Fin m, Lq j i * Uq i k := by
          simp [Matrix.mul_apply]
        _ = ∑ j : Fin r, ∑ i : Fin m, (x j * Lq j i) * Uq i k := by
          refine Finset.sum_congr rfl fun j _ => ?_
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun i _ => ?_
          ring
        _ = ∑ i : Fin m, ∑ j : Fin r, (x j * Lq j i) * Uq i k := Finset.sum_comm
        _ = ∑ i : Fin m, (∑ j : Fin r, x j * Lq j i) * Uq i k := by
          refine Finset.sum_congr rfl fun i _ => ?_
          rw [← Finset.sum_mul]
    rw [hx]
    exact Submodule.sum_mem _ fun i _ =>
      Submodule.smul_mem _ _ (Submodule.subset_span ⟨i, rfl⟩)
  obtain ⟨κ, a, ha_inj, hsp, hli⟩ := exists_linearIndependent' (K := ℚ) (fun i : Fin m => Uq i)
  have : Finite κ := Finite.of_injective a ha_inj
  have : Fintype κ := Fintype.ofFinite κ
  have htop_s : Submodule.span ℚ (Set.range (fun k : κ => Uq (a k))) = ⊤ := hsp.trans hspan
  have hcard : Fintype.card κ = r := by
    let b := Module.Basis.span hli
    have hfr' : Module.finrank ℚ (Submodule.span ℚ (Set.range (fun k : κ => Uq (a k)))) = Fintype.card κ :=
      Module.finrank_eq_card_basis b
    rw [htop_s, finrank_top, Module.finrank_fin_fun] at hfr'
    exact hfr'.symm
  let e : Fin r ≃ κ := (Fintype.equivFinOfCardEq hcard).symm
  let f : Fin r → Fin m := fun k => a (e k)
  have hf_inj : Function.Injective f := ha_inj.comp e.injective
  refine ⟨⟨f, hf_inj⟩, ?_⟩
  intro hdet0
  have hdetq0 : (Uq.submatrix f id).det = 0 := by
    have hmap := ((Int.castRingHom ℚ).map_det (U.submatrix f id)).symm
    change ((Int.castRingHom ℚ).mapMatrix (U.submatrix f id)).det = 0
    have hdet0' : (U.submatrix f id).det = 0 := hdet0
    rw [hmap, hdet0', map_zero]
  have hli_sub : LinearIndependent ℚ (fun k : Fin r => Uq.submatrix f id k) := by
    change LinearIndependent ℚ (fun k : Fin r => Uq (a (e k)))
    exact hli.comp e e.injective
  have hsp_sub : ⊤ ≤ Submodule.span ℚ (Set.range (fun k : Fin r => Uq.submatrix f id k)) := by
    have hrange : Set.range (fun k : Fin r => Uq.submatrix f id k) =
        Set.range (fun k : κ => Uq (a k)) := by
      ext y
      simp only [Set.mem_range]
      constructor
      · rintro ⟨k, rfl⟩; exact ⟨e k, rfl⟩
      · rintro ⟨k, rfl⟩; exact ⟨e.symm k, by ext j; simp [Matrix.submatrix_apply, f]⟩
    change ⊤ ≤ Submodule.span ℚ (Set.range (fun k : Fin r => Uq.submatrix f id k))
    rw [hrange, htop_s]
  let bsub : Module.Basis (Fin r) ℚ (Fin r → ℚ) := Module.Basis.mk hli_sub hsp_sub
  have hunit : IsUnit ((Pi.basisFun ℚ (Fin r)).det bsub) :=
    (Pi.basisFun ℚ (Fin r)).isUnit_det bsub
  have hdet_bsub : (Pi.basisFun ℚ (Fin r)).det bsub = (Uq.submatrix f id).det := by
    rw [Module.Basis.coe_mk, Pi.basisFun_det_apply]
    rfl
  rw [hdet_bsub] at hunit
  exact hunit.ne_zero hdetq0

private lemma hadamard_ineq {r : ℕ} (A : Matrix (Fin r) (Fin r) ℝ) :
    A.det ^ 2 ≤ ∏ i : Fin r, ∑ j : Fin r, A i j ^ 2 := by
  by_cases hdet : A.det = 0
  · rw [hdet, zero_pow two_ne_zero]
    exact Finset.prod_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
  let v : Fin r → EuclideanSpace ℝ (Fin r) := fun i => WithLp.toLp 2 (A i)
  let e : OrthonormalBasis (Fin r) ℝ (EuclideanSpace ℝ (Fin r)) :=
    EuclideanSpace.basisFun (Fin r) ℝ
  have hdim : Module.finrank ℝ (EuclideanSpace ℝ (Fin r)) = Fintype.card (Fin r) := by simp
  let b : OrthonormalBasis (Fin r) ℝ (EuclideanSpace ℝ (Fin r)) :=
    gramSchmidtOrthonormalBasis hdim v
  have hdet_eq : e.toBasis.det v = A.det := by
    rw [e.toBasis.det_apply]
    have hm : e.toBasis.toMatrix v = Aᵀ := by ext i j; rfl
    rw [hm, Matrix.det_transpose]
  have hmul_det : b.toBasis.det v = b.toBasis.det e.toBasis * e.toBasis.det v := by
    rw [b.toBasis.det_apply, e.toBasis.det_apply, b.toBasis.det_apply, ← Matrix.det_mul]
    congr 1
    ext i j
    rw [Matrix.mul_apply]
    simp only [Module.Basis.toMatrix_apply]
    have hexp : v j = ∑ k : Fin r, e.toBasis.repr (v j) k • e.toBasis k :=
      (e.toBasis.sum_repr (v j)).symm
    have hsum_apply : ∀ (t : Finset (Fin r)) (f : Fin r → (Fin r →₀ ℝ)),
        (∑ k ∈ t, f k) i = ∑ k ∈ t, f k i := by
      intro t f
      induction t using Finset.induction_on with
      | empty => simp
      | insert a t ha ih => rw [Finset.sum_insert ha, Finset.sum_insert ha, add_apply, ih]
    conv_lhs => rw [hexp, map_sum, hsum_apply]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [map_smul, smul_apply, smul_eq_mul, mul_comm]
  have hgs : b.toBasis.det v = ∏ i : Fin r, ⟪b i, v i⟫ :=
    gramSchmidtOrthonormalBasis_det hdim v
  have hnorm_b_e : ‖b.toBasis.det e.toBasis‖ = 1 :=
    OrthonormalBasis.det_to_matrix_orthonormalBasis b e
  have hsq_det : A.det ^ 2 = (∏ i : Fin r, ⟪b i, v i⟫) ^ 2 := by
    have habs : |b.toBasis.det v| = |b.toBasis.det e.toBasis| * |e.toBasis.det v| := by
      rw [hmul_det, abs_mul]
    have h1 : |b.toBasis.det e.toBasis| = 1 := hnorm_b_e
    rw [h1, one_mul, hdet_eq, hgs] at habs
    have hsq := congrArg (· ^ 2) habs
    simpa [sq_abs] using hsq.symm
  rw [hsq_det, ← Finset.prod_pow]
  have hle_each : ∀ i : Fin r, ⟪b i, v i⟫ ^ 2 ≤ ∑ j : Fin r, A i j ^ 2 := by
    intro i
    have hcs := abs_real_inner_le_norm (b i) (v i)
    have hbi : ‖b i‖ = 1 := b.orthonormal.1 i
    rw [hbi, one_mul] at hcs
    have hcs_sq : ⟪b i, v i⟫ ^ 2 ≤ ‖v i‖ ^ 2 := by
      rw [← sq_abs (⟪b i, v i⟫)]
      exact pow_le_pow_left₀ (abs_nonneg _) hcs 2
    have hvi_sq : ‖v i‖ ^ 2 = ∑ j : Fin r, A i j ^ 2 := by
      rw [EuclideanSpace.norm_sq_eq]
      refine Finset.sum_congr rfl fun j _ => ?_
      simp [v, Real.norm_eq_abs, sq_abs]
    exact hcs_sq.trans_eq hvi_sq
  have hprod_ind : ∀ t : Finset (Fin r),
      ∏ i ∈ t, ⟪b i, v i⟫ ^ 2 ≤ ∏ i ∈ t, ∑ j : Fin r, A i j ^ 2 := by
    intro t
    induction t using Finset.induction_on with
    | empty => simp
    | insert a t ha ih =>
      rw [Finset.prod_insert ha, Finset.prod_insert ha]
      exact mul_le_mul (hle_each a) ih
        (Finset.prod_nonneg fun _ _ => sq_nonneg _)
        (Finset.sum_nonneg fun _ _ => sq_nonneg _)
  exact hprod_ind Finset.univ

/-- Global integer matrix product inequality across all active prime divisors. -/
theorem adelic_matrix_product_inequality {m n r : ℕ}
    (M : Matrix (Fin m) (Fin n) ℤ) (d : Fin r → ℕ) (cert : SNFCertificate M r d) :
    0 ≤ ∑ p ∈ activePrimes d, localDeficit d p ∧
    (∑ p ∈ activePrimes d, localDeficit d p) ≤
      Real.logb 2 (snfProduct d : ℝ) / (r : ℝ) ∧
    Real.logb 2 (snfProduct d : ℝ) / (r : ℝ) ≤
      Real.logb 2 (Real.sqrt (frobeniusNormSq M / (r : ℝ))) := by
  have hr := cert.hr_pos
  have hpos := cert.hpos
  refine ⟨?_, ?_, ?_⟩
  · exact Finset.sum_nonneg fun p hp => localDeficit_nonneg hr (Nat.prime_of_mem_primeFactors hp)
  · exact sum_activePrimes_localDeficit_le hr hpos
  · let Pinv : Matrix (Fin m) (Fin m) ℤ := (cert.P⁻¹).1
    let Qinv : Matrix (Fin n) (Fin n) ℤ := (cert.Q⁻¹).1
    let U : Matrix (Fin m) (Fin r) ℤ := fun i k => Pinv i ⟨k.val, lt_of_lt_of_le k.isLt cert.hm⟩
    let L : Matrix (Fin r) (Fin m) ℤ := fun k i => cert.P.1 ⟨k.val, lt_of_lt_of_le k.isLt cert.hm⟩ i
    let V : Matrix (Fin r) (Fin n) ℤ := fun k j => Qinv ⟨k.val, lt_of_lt_of_le k.isLt cert.hn⟩ j
    let R : Matrix (Fin n) (Fin r) ℤ := fun j k => cert.Q.1 j ⟨k.val, lt_of_lt_of_le k.isLt cert.hn⟩
    have hM_eq : M = Pinv * snfDiag cert.hm cert.hn d * Qinv := by
      have h1 : Pinv * (cert.P.1 * M * cert.Q.1) * Qinv =
          Pinv * snfDiag cert.hm cert.hn d * Qinv := by rw [cert.heq]
      have hPinv : Pinv * cert.P.1 = 1 := by
        change (cert.P⁻¹ * cert.P).1 = (1 : Matrix.GeneralLinearGroup (Fin m) ℤ).1
        rw [inv_mul_cancel]
      have hQinv : cert.Q.1 * Qinv = 1 := by
        change (cert.Q * cert.Q⁻¹).1 = (1 : Matrix.GeneralLinearGroup (Fin n) ℤ).1
        rw [mul_inv_cancel]
      calc
        M = (Pinv * cert.P.1) * M * (cert.Q.1 * Qinv) := by rw [hPinv, hQinv, Matrix.one_mul, Matrix.mul_one]
        _ = Pinv * (cert.P.1 * M * cert.Q.1) * Qinv := by simp only [Matrix.mul_assoc]
        _ = Pinv * snfDiag cert.hm cert.hn d * Qinv := h1
    have hM_fact : M = U * Matrix.diagonal (fun k => (d k : ℤ)) * V := by
      rw [hM_eq]
      ext i j
      simp only [Matrix.mul_apply, Matrix.diagonal_apply, snfDiag]
      have hleft : ∀ j' : Fin n,
          (∑ k : Fin m, Pinv i k *
            if h : (k : ℕ) = (j' : ℕ) ∧ (k : ℕ) < r then (d ⟨k.val, h.2⟩ : ℤ) else 0) =
          if hj' : (j' : ℕ) < r then Pinv i ⟨j'.val, lt_of_lt_of_le hj' cert.hm⟩ * (d ⟨j'.val, hj'⟩ : ℤ) else 0 := by
        intro j'
        by_cases hj' : (j' : ℕ) < r
        · rw [dite_eq_left hj']
          have hj'm : (j' : ℕ) < m := lt_of_lt_of_le hj' cert.hm
          rw [Finset.sum_eq_single ⟨j'.val, hj'm⟩]
          · simp [hj']
          · intro k _ hk
            have hk_ne : (k : ℕ) ≠ (j' : ℕ) := fun h => hk (Fin.ext h)
            simp [hk_ne]
          · intro hmem; exact absurd (Finset.mem_univ _) hmem
        · rw [dite_eq_right hj']
          refine Finset.sum_eq_zero fun k _ => ?_
          split_ifs with hk
          · exfalso; exact hj' (hk.1 ▸ hk.2)
          · simp
      simp_rw [hleft]
      trans (∑ k : Fin r, (U i k * (d k : ℤ)) * V k j)
      · rw [← Finset.sum_subset (Finset.subset_univ
            (Finset.image (fun k : Fin r => (⟨k.val, lt_of_lt_of_le k.isLt cert.hn⟩ : Fin n)) Finset.univ))]
        · rw [Finset.sum_image]
          · refine Finset.sum_congr rfl fun k _ => ?_
            simp [U, V, k.isLt]
          · intro a _ b _ hab
            exact Fin.ext (Fin.mk.inj hab)
        · intro j' _ hj'mem
          by_cases hj' : (j' : ℕ) < r
          · exfalso
            exact hj'mem (Finset.mem_image.mpr ⟨⟨j'.val, hj'⟩, Finset.mem_univ _, Fin.ext rfl⟩)
          · simp [hj']
      · refine Finset.sum_congr rfl fun k _ => ?_
        simp only [mul_ite, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
    have hLU : L * U = 1 := by
      have hP : cert.P.1 * Pinv = 1 := by
        change (cert.P * cert.P⁻¹).1 = (1 : Matrix.GeneralLinearGroup (Fin m) ℤ).1
        rw [mul_inv_cancel]
      ext a b
      have hab := congrFun (congrFun hP ⟨a.val, lt_of_lt_of_le a.isLt cert.hm⟩)
        ⟨b.val, lt_of_lt_of_le b.isLt cert.hm⟩
      rw [Matrix.mul_apply, Matrix.one_apply]
      simpa [L, U, Matrix.mul_apply, Matrix.one_apply, Fin.ext_iff] using hab
    have hVR : Rᵀ * Vᵀ = 1 := by
      have hQ : Qinv * cert.Q.1 = 1 := by
        change (cert.Q⁻¹ * cert.Q).1 = (1 : Matrix.GeneralLinearGroup (Fin n) ℤ).1
        rw [inv_mul_cancel]
      ext a b
      have hab := congrFun (congrFun hQ ⟨b.val, lt_of_lt_of_le b.isLt cert.hn⟩)
        ⟨a.val, lt_of_lt_of_le a.isLt cert.hn⟩
      have hab' : (∑ x : Fin n, cert.Q.1 x ⟨a.val, lt_of_lt_of_le a.isLt cert.hn⟩ *
          Qinv ⟨b.val, lt_of_lt_of_le b.isLt cert.hn⟩ x) =
          if (a : ℕ) = (b : ℕ) then (1 : ℤ) else 0 := by
        simpa [Matrix.mul_apply, Matrix.one_apply, Fin.ext_iff, eq_comm, mul_comm] using hab
      rw [Matrix.mul_apply, Matrix.one_apply]
      have hLHS :
          (∑ x : Fin n, Rᵀ a x * Vᵀ x b) =
            ∑ x : Fin n, cert.Q.1 x ⟨a.val, lt_of_lt_of_le a.isLt cert.hn⟩ *
              Qinv ⟨b.val, lt_of_lt_of_le b.isLt cert.hn⟩ x := rfl
      rw [hLHS]
      simpa [Fin.ext_iff] using hab'
    obtain ⟨I, hI_det⟩ := exists_submatrix_det_ne_zero_of_left_inv L U hLU
    obtain ⟨J, hJ_det⟩ := exists_submatrix_det_ne_zero_of_left_inv Rᵀ Vᵀ hVR
    have hVJ_det : (V.submatrix id J).det ≠ 0 := by
      rw [← Matrix.det_transpose (V.submatrix id J)]
      exact hJ_det
    have hMsub : M.submatrix I J =
        U.submatrix I id * Matrix.diagonal (fun k => (d k : ℤ)) * V.submatrix id J := by
      ext a b
      have := congrArg (fun X : Matrix (Fin m) (Fin n) ℤ => X (I a) (J b)) hM_fact
      simpa [Matrix.submatrix_apply, Matrix.mul_apply] using this
    have hdet_sub : (M.submatrix I J).det =
        (U.submatrix I id).det * (snfProduct d : ℤ) * (V.submatrix id J).det := by
      rw [hMsub, Matrix.det_mul, Matrix.det_mul, Matrix.det_diagonal]
      simp [snfProduct]
    have hdet_ne : (M.submatrix I J).det ≠ 0 := by
      rw [hdet_sub]
      refine mul_ne_zero (mul_ne_zero hI_det ?_) hVJ_det
      exact_mod_cast (snfProduct_pos hpos).ne'
    have hsnf_le_det_sq : (snfProduct d : ℝ) ^ 2 ≤ ((M.submatrix I J).det : ℝ) ^ 2 := by
      have habs_int : (snfProduct d : ℤ) ≤ |(M.submatrix I J).det| := by
        have hdvd : (snfProduct d : ℤ) ∣ (M.submatrix I J).det := by
          rw [hdet_sub]; exact dvd_mul_of_dvd_left (dvd_mul_left _ _) _
        have hdvd_abs : (snfProduct d : ℤ) ∣ |(M.submatrix I J).det| := by
          rcases abs_cases (M.submatrix I J).det with ⟨habs, _⟩ | ⟨habs, _⟩ <;> rw [habs]
          · exact hdvd
          · exact dvd_neg.mpr hdvd
        exact Int.le_of_dvd (abs_pos.mpr hdet_ne) hdvd_abs
      have habs_real : (snfProduct d : ℝ) ≤ |((M.submatrix I J).det : ℝ)| := by exact_mod_cast habs_int
      rw [← sq_abs ((M.submatrix I J).det : ℝ)]
      exact pow_le_pow_left₀ (Nat.cast_nonneg _) habs_real 2
    let A : Matrix (Fin r) (Fin r) ℝ := (M.submatrix I J).map (Int.castRingHom ℝ)
    have hA_det : A.det = ((M.submatrix I J).det : ℝ) := by
      change ((Int.castRingHom ℝ).mapMatrix (M.submatrix I J)).det = (Int.castRingHom ℝ) (M.submatrix I J).det
      rw [RingHom.map_det]
    have hhad := hadamard_ineq A
    rw [hA_det] at hhad
    let s : Fin r → ℝ := fun i => ∑ j : Fin r, A i j ^ 2
    have hs_nonneg : ∀ i ∈ (Finset.univ : Finset (Fin r)), 0 ≤ s i := fun i _ =>
      Finset.sum_nonneg fun j _ => sq_nonneg _
    have hr_pos : (0 : ℝ) < (r : ℝ) := Nat.cast_pos.mpr hr
    have hr_ne : (r : ℝ) ≠ 0 := hr_pos.ne'
    have hamgm := Real.geom_mean_le_arith_mean_weighted Finset.univ (fun _ => (r : ℝ)⁻¹) s
      (fun _ _ => inv_nonneg.mpr hr_pos.le) (by simp [hr_ne]) hs_nonneg
    have hprod_rpow : ∏ i : Fin r, s i = (∏ i : Fin r, s i ^ (r : ℝ)⁻¹) ^ (r : ℝ) := by
      have hpow_prod : ∀ (t : Finset (Fin r)),
          (∏ i ∈ t, s i ^ (r : ℝ)⁻¹) ^ (r : ℝ) = ∏ i ∈ t, (s i ^ (r : ℝ)⁻¹) ^ (r : ℝ) := by
        intro t
        induction t using Finset.induction_on with
        | empty => simp
        | insert a t ha ih =>
          rw [Finset.prod_insert ha, Finset.prod_insert ha, Real.mul_rpow
            (Real.rpow_nonneg (hs_nonneg a (Finset.mem_univ a)) _)
            (Finset.prod_nonneg fun i _ => Real.rpow_nonneg (hs_nonneg i (Finset.mem_univ i)) _), ih]
      rw [hpow_prod Finset.univ]
      refine Finset.prod_congr rfl fun i _ => ?_
      rw [← Real.rpow_mul (hs_nonneg i (Finset.mem_univ i)), inv_mul_cancel₀ hr_ne, Real.rpow_one]
    have hprod_le_sum : ∏ i : Fin r, s i ≤ ((∑ i : Fin r, s i) / (r : ℝ)) ^ (r : ℝ) := by
      rw [hprod_rpow]
      have hLHS_nonneg : 0 ≤ ∏ i : Fin r, s i ^ (r : ℝ)⁻¹ :=
        Finset.prod_nonneg fun i _ => Real.rpow_nonneg (hs_nonneg i (Finset.mem_univ i)) _
      have hRHS_eq : ∑ i : Fin r, (r : ℝ)⁻¹ * s i = (∑ i : Fin r, s i) / (r : ℝ) := by
        simp [Finset.mul_sum, div_eq_mul_inv, mul_comm]
      rw [hRHS_eq] at hamgm
      exact Real.rpow_le_rpow hLHS_nonneg hamgm hr_pos.le
    have hsum_le_frob : ∑ i : Fin r, s i ≤ frobeniusNormSq M := by
      have hA_eq : ∑ i : Fin r, s i = ∑ i : Fin r, ∑ j : Fin r, ((M (I i) (J j) : ℝ) ^ 2) := by
        simp [s, A]
      rw [hA_eq, frobeniusNormSq]
      have hsub_row : ∀ i : Fin r,
          ∑ j : Fin r, ((M (I i) (J j) : ℝ) ^ 2) ≤ ∑ j : Fin n, ((M (I i) j : ℝ) ^ 2) := by
        intro i
        calc
          ∑ j : Fin r, ((M (I i) (J j) : ℝ) ^ 2)
              = ∑ j ∈ Finset.image J Finset.univ, ((M (I i) j : ℝ) ^ 2) :=
            (Finset.sum_image (f := fun j : Fin n => ((M (I i) j : ℝ) ^ 2))
              (fun a _ b _ hab => J.injective hab)).symm
          _ ≤ ∑ j : Fin n, ((M (I i) j : ℝ) ^ 2) :=
            Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun _ _ _ => sq_nonneg _
      calc
        ∑ i : Fin r, ∑ j : Fin r, ((M (I i) (J j) : ℝ) ^ 2)
            ≤ ∑ i : Fin r, ∑ j : Fin n, ((M (I i) j : ℝ) ^ 2) :=
          Finset.sum_le_sum fun i _ => hsub_row i
        _ = ∑ i ∈ Finset.image I Finset.univ, ∑ j : Fin n, ((M i j : ℝ) ^ 2) := by
          rw [Finset.sum_image (fun a _ b _ hab => I.injective hab)]
        _ ≤ ∑ i : Fin m, ∑ j : Fin n, ((M i j : ℝ) ^ 2) :=
          Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun _ _ _ =>
            Finset.sum_nonneg fun _ _ => sq_nonneg _
    have hsum_nonneg : 0 ≤ ∑ i : Fin r, s i := Finset.sum_nonneg fun i hi => hs_nonneg i hi
    have hsnf_pos_r : (0 : ℝ) < (snfProduct d : ℝ) := Nat.cast_pos.mpr (snfProduct_pos hpos)
    have hchain : (snfProduct d : ℝ) ^ 2 ≤ (frobeniusNormSq M / (r : ℝ)) ^ (r : ℝ) := by
      calc
        (snfProduct d : ℝ) ^ 2 ≤ ((M.submatrix I J).det : ℝ) ^ 2 := hsnf_le_det_sq
        _ ≤ ∏ i : Fin r, s i := hhad
        _ ≤ ((∑ i : Fin r, s i) / (r : ℝ)) ^ (r : ℝ) := hprod_le_sum
        _ ≤ (frobeniusNormSq M / (r : ℝ)) ^ (r : ℝ) :=
          Real.rpow_le_rpow (div_nonneg hsum_nonneg hr_pos.le)
            (div_le_div_of_nonneg_right hsum_le_frob hr_pos.le) hr_pos.le
    have hsnf_sq_pos : 0 < (snfProduct d : ℝ) ^ 2 := sq_pos_of_pos hsnf_pos_r
    have hfrob_div_pos : 0 < frobeniusNormSq M / (r : ℝ) := by
      by_contra hle
      push Not at hle
      have hpow_le : (frobeniusNormSq M / (r : ℝ)) ^ (r : ℝ) ≤ 0 := by
        have heq0 : frobeniusNormSq M / (r : ℝ) = 0 :=
          le_antisymm hle (div_nonneg (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _) hr_pos.le)
        rw [heq0, Real.zero_rpow hr_ne]
      linarith
    have hlog_ineq := Real.logb_le_logb_of_le (by norm_num : (1 : ℝ) < 2) hsnf_sq_pos hchain
    rw [Real.logb_pow, Real.logb_rpow_eq_mul_logb_of_pos hfrob_div_pos] at hlog_ineq
    have hsqrt_log : Real.logb 2 (Real.sqrt (frobeniusNormSq M / (r : ℝ))) =
        (1 / 2 : ℝ) * Real.logb 2 (frobeniusNormSq M / (r : ℝ)) := by
      rw [Real.sqrt_eq_rpow, Real.logb_rpow_eq_mul_logb_of_pos hfrob_div_pos]
    rw [hsqrt_log]
    have hdiv : ((2 : ℕ) : ℝ) * Real.logb 2 (snfProduct d : ℝ) ≤
        (r : ℝ) * Real.logb 2 (frobeniusNormSq M / (r : ℝ)) := hlog_ineq
    have : Real.logb 2 (snfProduct d : ℝ) / (r : ℝ) ≤
        (1 / 2 : ℝ) * Real.logb 2 (frobeniusNormSq M / (r : ℝ)) := by
      rw [div_le_iff₀ hr_pos]
      push_cast at hdiv
      linarith
    exact this

/-!
## 2. Complex Frobenius Norm & Algebra
-/

/-- Complex Frobenius norm `√(∑ i j, ‖A i j‖^2)`. -/
def frobNorm {ι κ : Type*} [Fintype ι] [Fintype κ] (A : Matrix ι κ ℂ) : ℝ :=
  Real.sqrt (∑ i : ι, ∑ j : κ, ‖A i j‖ ^ 2)

lemma frobNorm_nonneg {ι κ : Type*} [Fintype ι] [Fintype κ] (A : Matrix ι κ ℂ) :
    0 ≤ frobNorm A :=
  Real.sqrt_nonneg _

lemma frobNorm_sq {ι κ : Type*} [Fintype ι] [Fintype κ] (A : Matrix ι κ ℂ) :
    frobNorm A ^ 2 = ∑ i : ι, ∑ j : κ, ‖A i j‖ ^ 2 :=
  Real.sq_sqrt (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _)

@[simp]
lemma frobNorm_zero {ι κ : Type*} [Fintype ι] [Fintype κ] :
    frobNorm (0 : Matrix ι κ ℂ) = 0 := by
  simp [frobNorm]

@[simp]
lemma frobNorm_neg {ι κ : Type*} [Fintype ι] [Fintype κ] (A : Matrix ι κ ℂ) :
    frobNorm (-A) = frobNorm A := by
  simp [frobNorm]

@[simp]
lemma frobNorm_one {d : ℕ} : frobNorm (1 : Matrix (Fin d) (Fin d) ℂ) = Real.sqrt (d : ℝ) := by
  dsimp [frobNorm]
  have hrow : ∀ i : Fin d, (∑ j : Fin d, ‖(1 : Matrix (Fin d) (Fin d) ℂ) i j‖ ^ 2) = 1 := by
    intro i
    rw [Finset.sum_eq_single i]
    · simp
    · intro j _ hj; simp [Matrix.one_apply_ne hj.symm]
    · intro hm; exact absurd (Finset.mem_univ i) hm
  simp [hrow]

lemma frobNorm_add_le {ι κ : Type*} [Fintype ι] [Fintype κ] (A B : Matrix ι κ ℂ) :
    frobNorm (A + B) ≤ frobNorm A + frobNorm B := by
  let S₁ : ℝ := ∑ i : ι, ∑ j : κ, ‖A i j‖ ^ 2
  let S₂ : ℝ := ∑ i : ι, ∑ j : κ, ‖B i j‖ ^ 2
  have hS₁_nn : 0 ≤ S₁ := Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hS₂_nn : 0 ≤ S₂ := Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hcs_pair : (∑ p : ι × κ, ‖A p.1 p.2‖ * ‖B p.1 p.2‖) ^ 2 ≤ S₁ * S₂ := by
    have h := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (ι × κ))
      (fun p => ‖A p.1 p.2‖) (fun p => ‖B p.1 p.2‖)
    simpa [S₁, S₂, Fintype.sum_prod_type] using h
  have hcs : (∑ i : ι, ∑ j : κ, ‖A i j‖ * ‖B i j‖) ≤ Real.sqrt S₁ * Real.sqrt S₂ := by
    rw [← Fintype.sum_prod_type (fun p : ι × κ => ‖A p.1 p.2‖ * ‖B p.1 p.2‖),
      ← Real.sqrt_mul hS₁_nn]
    exact Real.le_sqrt_of_sq_le hcs_pair
  have hpt : ∀ i j, ‖(A + B) i j‖ ^ 2 ≤ ‖A i j‖ ^ 2 + 2 * (‖A i j‖ * ‖B i j‖) + ‖B i j‖ ^ 2 := by
    intro i j
    have htri : ‖(A + B) i j‖ ≤ ‖A i j‖ + ‖B i j‖ := norm_add_le (A i j) (B i j)
    have hsq := pow_le_pow_left₀ (norm_nonneg _) htri 2
    linarith [hsq]
  have hsum_le : (∑ i : ι, ∑ j : κ, ‖(A + B) i j‖ ^ 2) ≤ (frobNorm A + frobNorm B) ^ 2 := by
    calc ∑ i : ι, ∑ j : κ, ‖(A + B) i j‖ ^ 2
        ≤ ∑ i : ι, ∑ j : κ, (‖A i j‖ ^ 2 + 2 * (‖A i j‖ * ‖B i j‖) + ‖B i j‖ ^ 2) :=
          Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => hpt i j
      _ = S₁ + 2 * (∑ i : ι, ∑ j : κ, ‖A i j‖ * ‖B i j‖) + S₂ := by
          simp only [Finset.sum_add_distrib, ← Finset.mul_sum, S₁, S₂]
      _ ≤ S₁ + 2 * (Real.sqrt S₁ * Real.sqrt S₂) + S₂ := by linarith
      _ = (Real.sqrt S₁ + Real.sqrt S₂) ^ 2 := by
          rw [add_sq, Real.sq_sqrt hS₁_nn, Real.sq_sqrt hS₂_nn]; ring
  exact Real.sqrt_le_iff.mpr ⟨add_nonneg (frobNorm_nonneg A) (frobNorm_nonneg B), hsum_le⟩

lemma frobNorm_sub_le {ι κ : Type*} [Fintype ι] [Fintype κ] (A B : Matrix ι κ ℂ) :
    frobNorm (A - B) ≤ frobNorm A + frobNorm B := by
  rw [sub_eq_add_neg]
  exact (frobNorm_add_le A (-B)).trans_eq (by rw [frobNorm_neg])

lemma frobNorm_mul_le {m k n : ℕ} (A : Matrix (Fin m) (Fin k) ℂ) (B : Matrix (Fin k) (Fin n) ℂ) :
    frobNorm (A * B) ≤ frobNorm A * frobNorm B := by
  have hpt : ∀ i : Fin m, ∀ j : Fin n, ‖(A * B) i j‖ ^ 2 ≤
      (∑ t : Fin k, ‖A i t‖ ^ 2) * (∑ t : Fin k, ‖B t j‖ ^ 2) := by
    intro i j
    have htri : ‖(A * B) i j‖ ≤ ∑ t : Fin k, ‖A i t‖ * ‖B t j‖ := by
      simpa [Matrix.mul_apply, norm_mul] using norm_sum_le Finset.univ (fun t => A i t * B t j)
    have hsq := pow_le_pow_left₀ (norm_nonneg _) htri 2
    exact hsq.trans (Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun t => ‖A i t‖) (fun t => ‖B t j‖))
  have hsum_le : ∑ i : Fin m, ∑ j : Fin n, ‖(A * B) i j‖ ^ 2 ≤
      (∑ i : Fin m, ∑ t : Fin k, ‖A i t‖ ^ 2) * (∑ t : Fin k, ∑ j : Fin n, ‖B t j‖ ^ 2) := by
    calc ∑ i : Fin m, ∑ j : Fin n, ‖(A * B) i j‖ ^ 2
        ≤ ∑ i : Fin m, ∑ j : Fin n, (∑ t : Fin k, ‖A i t‖ ^ 2) * (∑ t : Fin k, ‖B t j‖ ^ 2) :=
          Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => hpt i j
      _ = ∑ i : Fin m, (∑ t : Fin k, ‖A i t‖ ^ 2) * (∑ j : Fin n, ∑ t : Fin k, ‖B t j‖ ^ 2) := by
          refine Finset.sum_congr rfl fun i _ => ?_
          rw [← Finset.mul_sum]
      _ = (∑ i : Fin m, ∑ t : Fin k, ‖A i t‖ ^ 2) * (∑ t : Fin k, ∑ j : Fin n, ‖B t j‖ ^ 2) := by
          rw [← Finset.sum_mul]
          congr 1
          exact Finset.sum_comm
  dsimp only [frobNorm]
  rw [← Real.sqrt_mul (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _)]
  exact Real.sqrt_le_sqrt hsum_le

lemma frobNorm_kronecker_eq {m₁ n₁ m₂ n₂ : ℕ}
    (A : Matrix (Fin m₁) (Fin n₁) ℂ) (B : Matrix (Fin m₂) (Fin n₂) ℂ) :
    frobNorm (Matrix.kroneckerMap (· * ·) A B) = frobNorm A * frobNorm B := by
  dsimp only [frobNorm]
  rw [← Real.sqrt_mul (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _)]
  congr 1
  simp only [Fintype.sum_prod_type, Matrix.kroneckerMap_apply, norm_mul, mul_pow]
  calc ∑ i₁ : Fin m₁, ∑ i₂ : Fin m₂, ∑ j₁ : Fin n₁, ∑ j₂ : Fin n₂, ‖A i₁ j₁‖ ^ 2 * ‖B i₂ j₂‖ ^ 2
      = ∑ i₁ : Fin m₁, ∑ j₁ : Fin n₁, ∑ i₂ : Fin m₂, ∑ j₂ : Fin n₂, ‖A i₁ j₁‖ ^ 2 * ‖B i₂ j₂‖ ^ 2 := by
        refine Finset.sum_congr rfl fun i₁ _ => Finset.sum_comm
    _ = ∑ i₁ : Fin m₁, ∑ j₁ : Fin n₁, ‖A i₁ j₁‖ ^ 2 * ∑ i₂ : Fin m₂, ∑ j₂ : Fin n₂, ‖B i₂ j₂‖ ^ 2 := by
        refine Finset.sum_congr rfl fun i₁ _ => Finset.sum_congr rfl fun j₁ _ => ?_
        have hmul : ∀ c : ℝ,
            (∑ i₂ : Fin m₂, ∑ j₂ : Fin n₂, c * ‖B i₂ j₂‖ ^ 2) =
              c * ∑ i₂ : Fin m₂, ∑ j₂ : Fin n₂, ‖B i₂ j₂‖ ^ 2 := fun c => by
          simp_rw [← Finset.mul_sum]
        exact hmul (‖A i₁ j₁‖ ^ 2)
    _ = (∑ i₁ : Fin m₁, ∑ j₁ : Fin n₁, ‖A i₁ j₁‖ ^ 2) * ∑ i₂ : Fin m₂, ∑ j₂ : Fin n₂, ‖B i₂ j₂‖ ^ 2 := by
        have hsum : ∀ (S : ℝ) (f : Fin m₁ → Fin n₁ → ℝ),
            (∑ i₁ : Fin m₁, ∑ j₁ : Fin n₁, f i₁ j₁ * S) = (∑ i₁ : Fin m₁, ∑ j₁ : Fin n₁, f i₁ j₁) * S :=
          fun S f => by simp_rw [← Finset.sum_mul]
        exact hsum _ (fun i₁ j₁ => ‖A i₁ j₁‖ ^ 2)

lemma frobNorm_reindex_eq {ι₁ κ₁ ι₂ κ₂ : Type*} [Fintype ι₁] [Fintype κ₁] [Fintype ι₂] [Fintype κ₂]
    (e₁ : ι₁ ≃ ι₂) (e₂ : κ₁ ≃ κ₂) (A : Matrix ι₁ κ₁ ℂ) :
    frobNorm (Matrix.reindex e₁ e₂ A) = frobNorm A := by
  dsimp only [frobNorm]
  congr 1
  rw [← Equiv.sum_comp e₁ (fun i' => ∑ j' : κ₂, ‖(Matrix.reindex e₁ e₂ A) i' j'‖ ^ 2)]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [← Equiv.sum_comp e₂ (fun j' => ‖(Matrix.reindex e₁ e₂ A) (e₁ i) j'‖ ^ 2)]
  refine Finset.sum_congr rfl fun j _ => ?_
  simp [Matrix.reindex_apply, Matrix.submatrix_apply]

lemma frobNorm_submatrix_le {m n d₁ d₂ : ℕ}
    (rowEmb : Fin d₁ ↪ Fin m) (colEmb : Fin d₂ ↪ Fin n)
    (A : Matrix (Fin m) (Fin n) ℂ) :
    frobNorm (A.submatrix rowEmb colEmb) ≤ frobNorm A := by
  dsimp only [frobNorm]
  refine Real.sqrt_le_sqrt ?_
  calc ∑ i : Fin d₁, ∑ j : Fin d₂, ‖A (rowEmb i) (colEmb j)‖ ^ 2
      ≤ ∑ i : Fin d₁, ∑ j : Fin n, ‖A (rowEmb i) j‖ ^ 2 := by
        refine Finset.sum_le_sum fun i _ => ?_
        have himg : ∑ j : Fin d₂, ‖A (rowEmb i) (colEmb j)‖ ^ 2 =
            ∑ j ∈ Finset.image colEmb Finset.univ, ‖A (rowEmb i) j‖ ^ 2 := by
          rw [Finset.sum_image (fun a _ b _ h => colEmb.injective h)]
        rw [himg]
        exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun _ _ _ => sq_nonneg _
    _ = ∑ i ∈ Finset.image rowEmb Finset.univ, ∑ j : Fin n, ‖A i j‖ ^ 2 := by
        rw [Finset.sum_image (fun a _ b _ h => rowEmb.injective h)]
    _ ≤ ∑ i : Fin m, ∑ j : Fin n, ‖A i j‖ ^ 2 :=
        Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun _ _ _ =>
          Finset.sum_nonneg fun _ _ => sq_nonneg _

/-!
## 3. PID Unimodular Row Annihilation & Determinant Bounds
-/

/-- Given any integer matrix `A_int`, unimodular Smith Normal Form produces `P ∈ GL_d(ℤ)`
annihilating `d - rank(A_int)` rows. -/
lemma int_matrix_unimodular_annihilate_rows {d : ℕ}
    (A_int : Matrix (Fin d) (Fin d) ℤ) :
    let r : ℕ := (A_int.map (Int.castRingHom ℂ)).rank
    ∃ (P Pinv : Matrix (Fin d) (Fin d) ℤ) (Zrows : Finset (Fin d)),
      P * Pinv = 1 ∧
      Zrows.card = d - r ∧
      ∀ i ∈ Zrows, ∀ j : Fin d, (P * A_int) i j = 0 := by
  classical
  let A_C : Matrix (Fin d) (Fin d) ℂ := A_int.map (Int.castRingHom ℂ)
  let r : ℕ := A_C.rank
  let M_map : (Fin d → ℤ) →ₗ[ℤ] (Fin d → ℤ) := A_intᵀ.mulVecLin
  let N : Submodule ℤ (Fin d → ℤ) := LinearMap.ker M_map
  let b₀ : Module.Basis (Fin d) ℤ (Fin d → ℤ) := Pi.basisFun ℤ (Fin d)
  obtain ⟨m, snf⟩ := N.smithNormalForm b₀
  let P : Matrix (Fin d) (Fin d) ℤ := Matrix.of fun i j => snf.bM i j
  let Pinv : Matrix (Fin d) (Fin d) ℤ := (snf.bM.toMatrix b₀)ᵀ
  have hPPinv : P * Pinv = 1 := by
    have hmul : snf.bM.toMatrix b₀ * b₀.toMatrix snf.bM = 1 :=
      Module.Basis.toMatrix_mul_toMatrix_flip snf.bM b₀
    have hP_eq : P = (b₀.toMatrix snf.bM)ᵀ := by
      ext i j
      simp [P, Matrix.transpose_apply, b₀, Module.Basis.toMatrix_apply, Pi.basisFun_repr]
    rw [hP_eq]
    dsimp [Pinv]
    rw [← Matrix.transpose_mul, hmul, Matrix.transpose_one]
  have hrow_mul : ∀ (v : Fin d → ℤ) (j : Fin d), (A_intᵀ.mulVec v) j = ∑ k : Fin d, v k * A_int k j := by
    intro v j
    simp [Matrix.mulVec, dotProduct, mul_comm]
  have hzero_f : ∀ t : Fin m, ∀ j : Fin d, (P * A_int) (snf.f t) j = 0 := by
    intro t j
    have hbN_ker : (snf.bN t : Fin d → ℤ) ∈ N := (snf.bN t).2
    have hMv0 : A_intᵀ.mulVec (snf.bN t : Fin d → ℤ) = 0 := hbN_ker
    have hMvj : ∑ k : Fin d, (snf.bN t : Fin d → ℤ) k * A_int k j = 0 := by
      rw [← hrow_mul]; exact congrFun hMv0 j
    rw [snf.snf t] at hMvj
    have hsm : ∑ k : Fin d, (snf.a t • snf.bM (snf.f t)) k * A_int k j =
        snf.a t * ((P * A_int) (snf.f t) j) := by
      simp only [Pi.smul_apply, smul_eq_mul, mul_assoc, ← Finset.mul_sum, Matrix.mul_apply, P,
        Matrix.of_apply]
    rw [hsm] at hMvj
    have ha_ne : snf.a t ≠ 0 := by
      intro ha0
      apply snf.bN.ne_zero t
      apply Subtype.ext
      rw [snf.snf t, ha0, zero_smul]
      rfl
    exact (mul_eq_zero.mp hMvj).resolve_left ha_ne
  let Fset : Finset (Fin d) := Finset.univ.map snf.f
  let Uset : Finset (Fin d) := Finset.univ \ Fset
  let PA_int : Matrix (Fin d) (Fin d) ℤ := P * A_int
  let B_Q : Matrix {i : Fin d // i ∈ Uset} (Fin d) ℚ := fun i j => (PA_int i.1 j : ℚ)
  have hB_inj : LinearMap.ker B_Qᵀ.mulVecLin = ⊥ := by
    rw [LinearMap.ker_eq_bot']
    intro c hc
    by_contra hc_ne
    let denProd : ℕ := ∏ i : {i : Fin d // i ∈ Uset}, (c i).den
    have hden_pos : 0 < denProd := Finset.prod_pos fun i _ => (c i).den_pos
    have hden_ne : (denProd : ℚ) ≠ 0 := Nat.cast_ne_zero.mpr hden_pos.ne'
    let c_int : {i : Fin d // i ∈ Uset} → ℤ := fun i =>
      (c i).num * ((denProd / (c i).den : ℕ) : ℤ)
    have hc_int_cast : ∀ i : {i : Fin d // i ∈ Uset}, (c_int i : ℚ) = (denProd : ℚ) * c i := by
      intro i
      have hdvd : (c i).den ∣ denProd :=
        Finset.dvd_prod_of_mem (fun x => (c x).den) (Finset.mem_univ i)
      have hdiv : ((denProd / (c i).den : ℕ) : ℚ) * ((c i).den : ℚ) = (denProd : ℚ) := by
        exact_mod_cast Nat.div_mul_cancel hdvd
      have hci_den_ne : ((c i).den : ℚ) ≠ 0 := Nat.cast_ne_zero.mpr (c i).den_pos.ne'
      have hmul : (c_int i : ℚ) * ((c i).den : ℚ) = ((denProd : ℚ) * c i) * ((c i).den : ℚ) := by
        dsimp [c_int]
        push_cast
        calc ((c i).num : ℚ) * ((denProd / (c i).den : ℕ) : ℚ) * ((c i).den : ℚ)
            = ((c i).num : ℚ) * (((denProd / (c i).den : ℕ) : ℚ) * ((c i).den : ℚ)) := by ring
          _ = ((c i).num : ℚ) * (denProd : ℚ) := by rw [hdiv]
          _ = (denProd : ℚ) * ((c i).num : ℚ) := by ring
          _ = (denProd : ℚ) * (c i * ((c i).den : ℚ)) := by rw [Rat.mul_den_eq_num]
          _ = ((denProd : ℚ) * c i) * ((c i).den : ℚ) := by ring
      exact mul_right_cancel₀ hci_den_ne hmul
    let v : Fin d → ℤ := ∑ i : {i : Fin d // i ∈ Uset}, c_int i • snf.bM i.1
    have hv_ker : v ∈ N := by
      change A_intᵀ.mulVec v = 0
      ext j
      rw [hrow_mul]
      have hv_sum : (∑ k : Fin d, v k * A_int k j) =
          ∑ i : {i : Fin d // i ∈ Uset}, c_int i * (PA_int i.1 j) := by
        dsimp [v, PA_int, P]
        simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul, Finset.sum_mul]
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun i _ => ?_
        simp only [mul_assoc, ← Finset.mul_sum, Matrix.mul_apply, Matrix.of_apply]
      have hv_Q : ((∑ i : {i : Fin d // i ∈ Uset}, c_int i * PA_int i.1 j : ℤ) : ℚ) = 0 := by
        push_cast
        have hcj : (B_Qᵀ *ᵥ c) j = 0 := congrFun hc j
        have hsum_Q : (∑ i : {i : Fin d // i ∈ Uset}, (c_int i : ℚ) * (PA_int i.1 j : ℚ)) =
            (denProd : ℚ) * (B_Qᵀ *ᵥ c) j := by
          dsimp [Matrix.mulVec, dotProduct]
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun i _ => ?_
          rw [hc_int_cast i]
          dsimp [B_Q]
          ring
        rw [hsum_Q, hcj, mul_zero]
      rw [hv_sum]
      exact Int.cast_injective hv_Q
    have hcoeff0 : ∀ i : {i : Fin d // i ∈ Uset}, c_int i = 0 := by
      intro i
      have hi_not_range : i.1 ∉ Set.range snf.f := by
        rintro ⟨t, ht⟩
        exact (Finset.mem_sdiff.mp i.2).2 (Finset.mem_map.mpr ⟨t, Finset.mem_univ t, ht⟩)
      have hrepr0 := snf.repr_eq_zero_of_notMem_range ⟨v, hv_ker⟩ hi_not_range
      have hrepr_val : snf.bM.repr v i.1 = c_int i := by
        dsimp [v]
        rw [map_sum]
        have hsum_eval : ∀ s : Finset {x : Fin d // x ∈ Uset},
            (∑ x ∈ s, snf.bM.repr (c_int x • snf.bM x.1)) i.1 =
              ∑ x ∈ s, (snf.bM.repr (c_int x • snf.bM x.1)) i.1 := by
          intro s
          induction s using Finset.induction_on with
          | empty => simp
          | @insert x s hx ih => rw [Finset.sum_insert hx, Finset.sum_insert hx, add_apply, ih]
        rw [hsum_eval Uset.attach, Finset.sum_eq_single i]
        · rw [map_smul, Module.Basis.repr_self]; simp
        · intro x _ hx
          have hxne : x.1 ≠ i.1 := fun h => hx (Subtype.ext h)
          rw [map_smul, Module.Basis.repr_self]; simp [hxne]
        · intro hm; exact absurd (Finset.mem_univ i) hm
      rw [← hrepr_val]
      exact hrepr0
    apply hc_ne
    ext i
    have h0 : (denProd : ℚ) * c i = 0 := by
      rw [← hc_int_cast i, hcoeff0 i, Int.cast_zero]
    exact (mul_eq_zero.mp h0).resolve_left hden_ne
  have hBQ_rank : B_Q.rank = Uset.card := by
    rw [← Matrix.rank_transpose, ← Matrix.finrank_range_mulVecLin]
    have hrn := LinearMap.finrank_range_add_finrank_ker B_Qᵀ.mulVecLin
    rw [hB_inj, finrank_bot, add_zero, Module.finrank_pi ℚ, Fintype.card_coe] at hrn
    exact hrn
  have hBQ_surj : Function.Surjective B_Q.mulVecLin := by
    have hr_top : LinearMap.range B_Q.mulVecLin = ⊤ := by
      apply Submodule.eq_top_of_finrank_eq
      rw [Matrix.finrank_range_mulVecLin, hBQ_rank, Module.finrank_pi ℚ, Fintype.card_coe]
    intro y
    have hy : y ∈ LinearMap.range B_Q.mulVecLin := by
      rw [hr_top]; exact Submodule.mem_top
    exact hy
  have hR_ex : ∃ R_Q : Matrix (Fin d) {i : Fin d // i ∈ Uset} ℚ, B_Q * R_Q = 1 := by
    have hsol : ∀ u : {i : Fin d // i ∈ Uset}, ∃ x : Fin d → ℚ, B_Q.mulVec x = Pi.single u 1 :=
      fun u => hBQ_surj (Pi.single u 1)
    choose x hx using hsol
    refine ⟨Matrix.of fun j u => x u j, ?_⟩
    ext i₁ i₂
    rw [Matrix.mul_apply, Matrix.one_apply]
    simpa [Matrix.mulVec, dotProduct, Pi.single_apply, eq_comm] using congrFun (hx i₂) i₁
  obtain ⟨R_Q, hBR⟩ := hR_ex
  let Qsel : Matrix {i : Fin d // i ∈ Uset} (Fin d) ℂ := fun r c => if r.1 = c then 1 else 0
  let PA_C : Matrix (Fin d) (Fin d) ℂ := PA_int.map (Int.castRingHom ℂ)
  let B_C : Matrix {i : Fin d // i ∈ Uset} (Fin d) ℂ := B_Q.map (Rat.castHom ℂ)
  let R_C : Matrix (Fin d) {i : Fin d // i ∈ Uset} ℂ := R_Q.map (Rat.castHom ℂ)
  have hBC_eq : Qsel * PA_C = B_C := by
    ext r c
    rw [Matrix.mul_apply, Finset.sum_eq_single r.1]
    · have h1 : Qsel r r.1 = 1 := ite_eq_left rfl
      have h2 : PA_C r.1 c = ((PA_int r.1 c : ℤ) : ℂ) := Matrix.map_apply
      have h3 : B_C r c = ((B_Q r c : ℚ) : ℂ) := Matrix.map_apply
      rw [h1, one_mul, h2, h3]
      simp [B_Q]
    · intro k _ hk; simp [Qsel, hk.symm]
    · intro hm; exact absurd (Finset.mem_univ r.1) hm
  have hU_le_PAC : Uset.card ≤ PA_C.rank := by
    have h1 : B_C * R_C = 1 := by
      have hm := congrArg (Matrix.map · (Rat.castHom ℂ)) hBR
      change Matrix.map B_Q (Rat.castHom ℂ) * Matrix.map R_Q (Rat.castHom ℂ) = 1
      rw [← Matrix.map_mul, hm, Matrix.map_one _ (map_zero _) (map_one _)]
    calc Uset.card
        = (1 : Matrix {i : Fin d // i ∈ Uset} {i : Fin d // i ∈ Uset} ℂ).rank := by
            rw [Matrix.rank_one, Fintype.card_coe]
      _ = (Qsel * PA_C * R_C).rank := by rw [hBC_eq, h1]
      _ ≤ (Qsel * PA_C).rank := Matrix.rank_mul_le_left _ _
      _ ≤ PA_C.rank := Matrix.rank_mul_le_right _ _
  have hPAC_le_r : PA_C.rank ≤ r := by
    have hmap : PA_C = (P.map (Int.castRingHom ℂ)) * A_C := by
      simp [PA_C, PA_int, A_C, Matrix.map_mul]
    rw [hmap]
    exact Matrix.rank_mul_le_right _ _
  have hF_card : Fset.card = m := by rw [Finset.card_map, Finset.card_fin]
  have hU_card : Uset.card = d - m := by
    rw [Finset.card_sdiff_of_subset (Finset.subset_univ Fset), Finset.card_univ, Fintype.card_fin,
      hF_card]
  have h_le_m : d - r ≤ m := by omega
  obtain ⟨Zrows, hZ_sub, hZ_card⟩ :=
    Finset.exists_subset_card_eq (by rw [hF_card]; exact h_le_m : d - r ≤ Fset.card)
  refine ⟨P, Pinv, Zrows, hPPinv, hZ_card, fun i hi j => ?_⟩
  obtain ⟨t, _, rfl⟩ := Finset.mem_map.mp (hZ_sub hi)
  exact hzero_f t j

lemma one_sub_det_ne_zero_of_frob_lt_one {d : ℕ}
    (M : Matrix (Fin d) (Fin d) ℂ) (hM : frobNorm M < 1) :
    (1 - M).det ≠ 0 := by
  have hM_sq : ∑ i : Fin d, ∑ j : Fin d, ‖M i j‖ ^ 2 < 1 := by
    have hsq := pow_lt_pow_left₀ hM (frobNorm_nonneg M) (by norm_num : 2 ≠ 0)
    rw [frobNorm_sq, one_pow] at hsq
    exact hsq
  intro hdet0
  obtain ⟨v, hv_ne, hv_eq⟩ := Matrix.exists_mulVec_eq_zero_iff.mpr hdet0
  have hv_fix : M.mulVec v = v := by
    have h1 : (1 - M).mulVec v = v - M.mulVec v := by
      simp [Matrix.sub_mulVec, Matrix.one_mulVec]
    rw [h1, sub_eq_zero] at hv_eq
    exact hv_eq.symm
  have hv_norm_pos : 0 < ∑ j : Fin d, ‖v j‖ ^ 2 := by
    have hex : ∃ j₀ : Fin d, v j₀ ≠ 0 := by
      by_contra h; push Not at h; exact hv_ne (funext h)
    obtain ⟨j₀, hj₀⟩ := hex
    have hpos_j : 0 < ‖v j₀‖ ^ 2 := sq_pos_of_pos (norm_pos_iff.mpr hj₀)
    have hle : ‖v j₀‖ ^ 2 ≤ ∑ j : Fin d, ‖v j‖ ^ 2 :=
      Finset.single_le_sum (fun j _ => sq_nonneg ‖v j‖) (Finset.mem_univ j₀)
    linarith
  have hrow_cs : ∀ i : Fin d, ‖(M.mulVec v) i‖ ^ 2 ≤
      (∑ j : Fin d, ‖M i j‖ ^ 2) * (∑ j : Fin d, ‖v j‖ ^ 2) := by
    intro i
    have htri : ‖(M.mulVec v) i‖ ≤ ∑ j : Fin d, ‖M i j‖ * ‖v j‖ := by
      simpa [Matrix.mulVec, dotProduct, norm_mul] using norm_sum_le Finset.univ (fun j => M i j * v j)
    have hsq := pow_le_pow_left₀ (norm_nonneg _) htri 2
    exact hsq.trans (Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun j => ‖M i j‖) (fun j => ‖v j‖))
  have hsum_le : ∑ i : Fin d, ‖(M.mulVec v) i‖ ^ 2 ≤
      (∑ i : Fin d, ∑ j : Fin d, ‖M i j‖ ^ 2) * (∑ j : Fin d, ‖v j‖ ^ 2) := by
    calc ∑ i : Fin d, ‖(M.mulVec v) i‖ ^ 2
        ≤ ∑ i : Fin d, (∑ j : Fin d, ‖M i j‖ ^ 2) * (∑ j : Fin d, ‖v j‖ ^ 2) :=
          Finset.sum_le_sum fun i _ => hrow_cs i
      _ = (∑ i : Fin d, ∑ j : Fin d, ‖M i j‖ ^ 2) * (∑ j : Fin d, ‖v j‖ ^ 2) := by
          rw [← Finset.sum_mul]
  rw [hv_fix] at hsum_le
  have hstrict : (∑ i : Fin d, ∑ j : Fin d, ‖M i j‖ ^ 2) * (∑ j : Fin d, ‖v j‖ ^ 2) <
      1 * (∑ j : Fin d, ‖v j‖ ^ 2) := mul_lt_mul_of_pos_right hM_sq hv_norm_pos
  linarith

lemma det_sub_ne_zero_of_inv_mul_frob_lt_one {d : ℕ}
    (Y Yinv L : Matrix (Fin d) (Fin d) ℂ) (hinv : Yinv * Y = 1) (hYL : frobNorm (Yinv * L) < 1) :
    (Y - L).det ≠ 0 := by
  intro hdet0
  have hmul : Yinv * (Y - L) = 1 - Yinv * L := by
    rw [Matrix.mul_sub, hinv]
  have hdet_mul : (Yinv * (Y - L)).det = 0 := by
    rw [Matrix.det_mul, hdet0, mul_zero]
  rw [hmul] at hdet_mul
  exact one_sub_det_ne_zero_of_frob_lt_one (Yinv * L) hYL hdet_mul

lemma norm_det_le_frob_div_sqrt_pow {d : ℕ} (hd : 0 < d)
    (B : Matrix (Fin d) (Fin d) ℂ) :
    ‖B.det‖ ≤ (frobNorm B / Real.sqrt (d : ℝ)) ^ d := by
  let H : Matrix (Fin d) (Fin d) ℂ := Bᴴ * B
  have hH : H.IsHermitian := Matrix.isHermitian_conjTranspose_mul_self B
  have h_eigs_nn : ∀ i : Fin d, 0 ≤ hH.eigenvalues i :=
    fun i => Matrix.eigenvalues_conjTranspose_mul_self_nonneg B i
  have h_det_sq : ‖B.det‖ ^ 2 = ∏ i : Fin d, hH.eigenvalues i := by
    have hHdet : H.det = ((‖B.det‖ ^ 2 : ℝ) : ℂ) := by
      dsimp [H]
      rw [Matrix.det_mul, Matrix.det_conjTranspose]
      rw [← Complex.normSq_eq_norm_sq]
      apply Complex.ext
      · simp [Complex.mul_re, Complex.normSq_apply]
      · simp [Complex.mul_im]; ring
    rw [hH.det_eq_prod_eigenvalues] at hHdet
    simp only [Complex.coe_algebraMap] at hHdet
    rw [← Complex.ofReal_prod] at hHdet
    exact (Complex.ofReal_injective hHdet).symm
  have h_tr_eq : ∑ i : Fin d, hH.eigenvalues i = ∑ i : Fin d, ∑ j : Fin d, ‖B i j‖ ^ 2 := by
    have htr := hH.trace_eq_sum_eigenvalues
    simp only [Complex.coe_algebraMap] at htr
    rw [← Complex.ofReal_sum] at htr
    have hre := congrArg Complex.re htr
    have hlhs : H.trace.re = ∑ j : Fin d, ∑ i : Fin d, ‖B i j‖ ^ 2 := by
      dsimp [H, Matrix.trace, Matrix.diag]
      simp only [Matrix.mul_apply, Matrix.conjTranspose_apply, Complex.re_sum]
      refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => ?_
      rw [← Complex.normSq_eq_norm_sq]
      simp [Complex.mul_re, Complex.normSq_apply]
    rw [hlhs, Complex.ofReal_re, Finset.sum_comm] at hre
    exact hre.symm
  have hd_pos : (0 : ℝ) < (d : ℝ) := Nat.cast_pos.mpr hd
  have h_amgm := Real.geom_mean_le_arith_mean_weighted (Finset.univ : Finset (Fin d))
    (fun _ => (1 : ℝ) / (d : ℝ)) hH.eigenvalues
    (fun _ _ => by positivity)
    (by simp [Finset.sum_const, hd_pos.ne'])
    (fun i _ => h_eigs_nn i)
  have hprod_rpow_gen : ∀ s : Finset (Fin d),
      (∏ i ∈ s, hH.eigenvalues i ^ ((1 : ℝ) / (d : ℝ))) =
        (∏ i ∈ s, hH.eigenvalues i) ^ ((1 : ℝ) / (d : ℝ)) := by
    intro s
    induction s using Finset.induction_on with
    | empty => simp
    | insert a s ha ih =>
      rw [Finset.prod_insert ha, Finset.prod_insert ha, ih,
        Real.mul_rpow (h_eigs_nn a) (Finset.prod_nonneg fun i _ => h_eigs_nn i)]
  have hprod_rpow := hprod_rpow_gen Finset.univ
  have harith_eq : (∑ i : Fin d, ((1 : ℝ) / (d : ℝ)) * hH.eigenvalues i) =
      (∑ i : Fin d, ∑ j : Fin d, ‖B i j‖ ^ 2) / (d : ℝ) := by
    rw [← Finset.mul_sum, h_tr_eq]
    ring
  rw [hprod_rpow, harith_eq, ← h_det_sq] at h_amgm
  have hpow_d : ((‖B.det‖ ^ 2) ^ ((1 : ℝ) / (d : ℝ))) ^ (d : ℝ) ≤
      ((∑ i : Fin d, ∑ j : Fin d, ‖B i j‖ ^ 2) / (d : ℝ)) ^ (d : ℝ) :=
    Real.rpow_le_rpow (Real.rpow_nonneg (sq_nonneg _) _) h_amgm (by positivity)
  have hleft : ((‖B.det‖ ^ 2) ^ ((1 : ℝ) / (d : ℝ))) ^ (d : ℝ) = ‖B.det‖ ^ 2 := by
    rw [← Real.rpow_mul (sq_nonneg _), one_div, inv_mul_cancel₀ hd_pos.ne', Real.rpow_one]
  rw [hleft, Real.rpow_natCast] at hpow_d
  have h_rhs_sq : ((∑ i : Fin d, ∑ j : Fin d, ‖B i j‖ ^ 2) / (d : ℝ)) ^ d =
      ((frobNorm B / Real.sqrt (d : ℝ)) ^ d) ^ 2 := by
    symm
    rw [← pow_mul, mul_comm d 2, pow_mul, div_pow, frobNorm_sq, Real.sq_sqrt hd_pos.le]
  rw [h_rhs_sq] at hpow_d
  exact (abs_le_of_sq_le_sq' hpow_d (pow_nonneg (div_nonneg (frobNorm_nonneg B) (Real.sqrt_nonneg _)) d)).2

end RankGuard
end
end
