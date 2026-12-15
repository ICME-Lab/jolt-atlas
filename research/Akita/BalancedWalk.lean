import Akita.OrbitProjection
import Mathlib.NumberTheory.LegendreSymbol.AddCharacter
import Mathlib.Analysis.MeanInequalities

/-! I0314. Anti-concentration for arbitrary error coefficients in a
finite field, using a symmetric discrete alphabet and a support bound. -/
namespace Akita.BalancedWalk
open Finset Function
noncomputable section
variable {K I J : Type*} [Field K] [Fintype K]

/--
id: F2222
from: [I0314, E02504]
keywords: [arithmetic mean, geometric mean, product, even moment]

A useful form of the arithmetic–geometric mean bound for the
specified set of nonzero multipliers.
-/
theorem mean (s : Finset I) (h : 0 < s.card) (x : I → ℝ) (pos : ∀ i, 0 ≤ x i) :
    (∏ i ∈ s, x i) ≤ (s.card:ℝ)⁻¹ * ∑ i ∈ s, x i^s.card := by
  have hs : (s.card:ℝ) ≠ 0 := by positivity
  have b := Real.geom_mean_le_arith_mean_weighted s (fun _ => (s.card:ℝ)⁻¹)
    (fun i => x i^s.card) (fun _ _ => by positivity)
    (by rw [sum_const,nsmul_eq_mul,mul_inv_cancel₀ hs])
    (fun i _ => pow_nonneg (pos i) _)
  have e (i) : (x i ^ s.card) ^ (s.card:ℝ)⁻¹ = x i := by
    rw [← Real.rpow_natCast_mul (pos i),mul_inv_cancel₀ hs,Real.rpow_one]
  simp_rw [e] at b
  rwa [mul_sum]

variable [Fintype J]

def wave (χ : AddChar K ℂ) (v : J → K) (t : K) : ℂ := ∑ j, χ (t*v j)

private theorem charPos (K : Type*) [Field K] [Fintype K] : 0 < ringChar K :=
  (CharP.char_is_prime K (ringChar K)).pos

/--
id: F2223
from: [I0314, E02504]
keywords: [additive character, transform magnitude, finite field]

The magnitude of one factor is bounded by the number of step labels.
The step map may repeat values.
-/
theorem cap (χ : AddChar K ℂ) (v : J → K) (t : K) :
    ‖wave χ v t‖ ≤ (Fintype.card J : ℝ) := by
  have un (x : K) : ‖χ x‖ = 1 :=
    Complex.norm_eq_one_of_mem_rootsOfUnity (χ.val_mem_rootsOfUnity x (charPos K))
  calc
    _ ≤ ∑ j, ‖χ (t*v j)‖ := norm_sum_le _ _
    _ = _ := by simp [un]

/--
id: F2224
from: [I0314, E02504]
keywords: [symmetric distribution, even moment, additive character]

Negation symmetry makes every even power of the character sum
equal to the same power of its magnitude.
-/
theorem symmetric (χ : AddChar K ℂ) (v : J → K) (neg : Equiv.Perm J)
    (swap : ∀ j, v (neg j) = -v j) (t : K) {d : ℕ} (even : Even d) :
    wave χ v t ^ d = (↑(‖wave χ v t‖^d) : ℂ) := by
  have real : starRingEnd ℂ (wave χ v t) = wave χ v t := by
    unfold wave
    rw [map_sum]
    exact Fintype.sum_equiv neg _ _ fun j => by
      rw [swap,mul_neg,AddChar.starComp_apply (charPos K),AddChar.inv_apply]
  have sq : wave χ v t ^ 2 = (↑(‖wave χ v t‖^2) : ℂ) := by
    rw [← Complex.normSq_eq_norm_sq, ← Complex.mul_conj,real,sq]
  obtain ⟨n,rfl⟩ := even
  rw [← two_mul,pow_mul,sq,pow_mul]
  simp only [Complex.ofReal_pow]

omit [Fintype K] in
private theorem mapTotal (χ : AddChar K ℂ) (s : Finset I) (x : I → K) :
    χ (∑ i ∈ s, x i) = ∏ i ∈ s, χ (x i) := by
  classical
  induction s using Finset.induction_on with
  | empty => simp
  | @insert i s hi ih =>
    rw [sum_insert hi,prod_insert hi,AddChar.map_add_eq_mul,ih]

variable [DecidableEq K]

def zeros [Fintype I] [DecidableEq I] (v : J → K) (a : I → K) : ℕ :=
  #{x : I → J | ∑ i, a i * v (x i) = 0}

/--
id: F2225
from: [I0314, E02500, E02504]
keywords: [finite Fourier inversion, arbitrary multipliers, zero sum count]

The product of scaled character sums counts zero-producing tuples
with a factor of the field order.
-/
theorem fourier [Fintype I] [DecidableEq I] (χ : AddChar K ℂ) (prim : χ.IsPrimitive)
    (v : J → K) (a : I → K) :
    (∑ t, ∏ i, wave χ v (t*a i)) = (Fintype.card K : ℂ) * (zeros v a : ℂ) := by
  have e (t : K) : (∏ i, wave χ v (t*a i)) =
      ∑ x : I → J, χ (t * ∑ i, a i * v (x i)) := by
    unfold wave
    rw [Fintype.prod_sum (fun i j => χ (t*a i*v j))]
    exact sum_congr rfl fun x _ => by rw [mul_sum,mapTotal]; simp [mul_assoc]
  simp_rw [e]
  rw [sum_comm]
  simp_rw [fun x : I → J => AddChar.sum_mulShift (∑ i, a i*v (x i)) prim]
  unfold zeros
  rw [← sum_boole, mul_sum]
  exact sum_congr rfl fun _ _ => by split <;> simp

/--
id: F2226
from: [I0314, F2224, F2225, E02502]
keywords: [return count, symmetric walk, even moment]

The equal-weight return count is the required moment even when the
step values lie in a proper subgroup of the additive group.
-/
theorem moment (χ : AddChar K ℂ) (prim : χ.IsPrimitive) (v : J → K)
    (neg : Equiv.Perm J) (swap : ∀ j, v (neg j) = -v j) {d : ℕ} (even : Even d) :
    (∑ t, ‖wave χ v t‖^d) =
      (Fintype.card K : ℝ) * (zeros v (fun _ : Fin d => 1) : ℝ) := by
  have h := fourier χ prim v (fun _ : Fin d => 1)
  simp only [mul_one, prod_const,card_univ,Fintype.card_fin] at h
  simp_rw [fun t => symmetric χ v neg swap t even] at h
  exact_mod_cast h

omit [DecidableEq K] in
/--
id: F2227
from: [I0314, F2222, E02504]
keywords: [averaging, field rescaling, support distance, moment bound]

Each nonzero multiplier permutes all frequencies. A product over any
nonempty surviving subset is bounded in total by one common moment.
-/
theorem permute (f : K → ℝ) (nonneg : ∀ t, 0 ≤ f t) (a : I → K) (s : Finset I)
    (nz : ∀ i ∈ s, a i ≠ 0) (pos : 0 < s.card) :
    (∑ t, ∏ i ∈ s, f (t*a i)) ≤ ∑ t, f t^s.card := by
  have b := sum_le_sum (s := univ) (fun t (_ : t ∈ (univ : Finset K)) =>
    mean s pos (fun i => f (t*a i)) (fun i => nonneg _))
  refine b.trans_eq ?_
  rw [← mul_sum,sum_comm]
  have e : (∑ i ∈ s, ∑ t, f (t*a i)^s.card) = ∑ _i ∈ s, ∑ t, f t^s.card :=
    sum_congr rfl fun i hi => Fintype.sum_equiv (Equiv.mulRight₀ (a i) (nz i hi))
      _ _ fun _ => rfl
  rw [e,sum_const,nsmul_eq_mul,← mul_assoc,inv_mul_cancel₀ (by positivity),one_mul]

variable [Fintype I] [DecidableEq I]

omit [DecidableEq K] in
/--
id: F2228
from: [I0314, F2223, F2227, E02504]
keywords: [active subset, zero coordinates, coefficient count, moment bound]

Other terms cost at most the size of their alphabet. Only the d
selected positions need nonzero coefficients.
-/
theorem remainder (χ : AddChar K ℂ) (v : J → K) (a : I → K) (s : Finset I)
    (nz : ∀ i ∈ s, a i ≠ 0) (pos : 0 < s.card) :
    (∑ t, ∏ i, ‖wave χ v (t*a i)‖) ≤
      (Fintype.card J : ℝ)^(Fintype.card I-s.card) * ∑ t, ‖wave χ v t‖^s.card := by
  let m := (Fintype.card J : ℝ)^(Fintype.card I-s.card)
  have b := permute (fun t => ‖wave χ v t‖) (fun t => norm_nonneg _) a s nz pos
  refine le_trans ?_ (mul_le_mul_of_nonneg_left b (show 0 ≤ m by unfold m; positivity))
  rw [mul_sum]
  apply sum_le_sum
  intro t _
  rw [← prod_sdiff (f := fun i => ‖wave χ v (t*a i)‖) (subset_univ s)]
  apply mul_le_mul_of_nonneg_right _ (prod_nonneg fun _ _ => norm_nonneg _)
  have h := prod_le_prod (s := univ \ s) (f := fun i => ‖wave χ v (t*a i)‖)
    (fun _ _ => norm_nonneg _) (fun i _ => cap χ v (t*a i))
  simpa only [prod_const,card_sdiff_of_subset (subset_univ s),card_univ,m] using h

/--
id: F2229
from: [I0314, F2225, F2226, F2228, E02500, E02501]
keywords: [finite field, balancing inequality, coded projection, signed monomial, return probability]

For any error with at least d nonzero positions, the mass of its
zero projections is bounded by the d-step return probability.
Selections in different positions are independent uniform labels.
-/
theorem balanced (v : J → K) (neg : Equiv.Perm J) (swap : ∀ j, v (neg j) = -v j)
    (a : I → K) {d : ℕ} (even : Even d) (pos : 0 < d)
    (many : d ≤ #{i | a i ≠ 0}) :
    zeros v a ≤ Fintype.card J ^ (Fintype.card I-d) * zeros v (fun _ : Fin d => 1) := by
  obtain ⟨s,hs,hd⟩ := exists_subset_card_eq many
  have nz : ∀ i ∈ s, a i ≠ 0 := fun i hi => (mem_filter.mp (hs hi)).2
  let χ := AddChar.FiniteField.primitiveChar_to_Complex K
  have prim : χ.IsPrimitive := AddChar.FiniteField.primitiveChar_to_Complex_isPrimitive K
  have h1 := norm_sum_le (univ : Finset K) (fun t => ∏ i, wave χ v (t*a i))
  rw [fourier χ prim v a,norm_mul,Complex.norm_natCast,Complex.norm_natCast] at h1
  simp only [norm_prod] at h1
  have h2 := remainder χ v a s nz (by omega)
  rw [hd,moment χ prim v neg swap even] at h2
  have h3 := h1.trans h2
  rw [mul_left_comm (↑(Fintype.card J) ^ _ : ℝ)] at h3
  have h4 := le_of_mul_le_mul_left h3 (by exact_mod_cast Fintype.card_pos (α := K))
  exact_mod_cast h4

/--
id: F2230
from: [I0314, F2229, F2193, E02500]
keywords: [coded contraction, good tapes, finite field projection, minimum distance]

Any acceptance set forcing the component test has at most the stated
fraction of the full tape space. The distance and return-count
certificates are separate inputs.
-/
theorem detection (v : J → K) (neg : Equiv.Perm J) (swap : ∀ j, v (neg j) = -v j)
    (a : I → K) {d B : ℕ} (even : Even d) (pos : 0 < d)
    (many : d ≤ #{i | a i ≠ 0})
    (walk : zeros v (fun _ : Fin d => 1) * B ≤ Fintype.card J ^ d)
    (ok : Finset (I → J)) (forces : ∀ x ∈ ok, ∑ i, a i * v (x i) = 0) :
    ok.card * B ≤ Fintype.card (I → J) := by
  have sub : ok.card ≤ zeros v a :=
    card_le_card fun x h => mem_filter.mpr ⟨mem_univ x, forces x h⟩
  have size : d ≤ Fintype.card I := many.trans (card_le_univ _)
  calc
    _ ≤ _ := Nat.mul_le_mul_right _ (sub.trans (balanced v neg swap a even pos many))
    _ ≤ Fintype.card J ^ (Fintype.card I-d) * Fintype.card J ^ d := by
      rw [mul_assoc]
      exact Nat.mul_le_mul_left _ walk
    _ = _ := by rw [← pow_add,Nat.sub_add_cancel size,Fintype.card_fun]

end
end Akita.BalancedWalk
