import Akita.FilterCount

/-! I0462. Complete the integer test and count the extra roots
due to a single independent evaluation after each response. -/
namespace Akita.FilterEval
open Finset Polynomial RowDivisibility FilterCount
noncomputable section
variable {I J E : Type} [Fintype I] [Fintype J] {p b : ℕ}

def honest (Z : I → J → ℤ) (f : I → Bits b) (g : J → Bits b) :=
  ∑ i, word (f i) * polyRow (Z i) g

/--
id: F3164
from: [I0462, F3154, F3155, E03269, E03280]
keywords: [honest convolution, integer answer, one norm, binary coefficients]

The ℓ1 mass of each exact quotient row controls every convolution
coefficient, including the middle one. -/
theorem short (Z : I → J → ℤ) (f : I → Bits b) (g : J → Bits b) (k : ℕ) :
    |(honest Z f g).coeff k| ≤ (b:ℤ)*∑ i, mass (Z i) := by
  unfold honest
  rw [finset_sum_coeff,mul_sum]
  refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i _ => ?_)
  have zz : word (fun _ : Fin b => false) = 0 := by simp [word,bit]
  simpa only [zz,sub_zero] using rowBound (Z i) g (f i) (fun _ => false) k

/--
id: F3165
from: [I0462, F1804, F1805, E03270, E03280]
keywords: [unreduced convolution, length, polynomial degree, honest response]

A pair of b-bit words needs at most 2b−1 coefficients for b positive. -/
theorem length (Z : I → J → ℤ) (f : I → Bits b) (g : J → Bits b) :
    (honest Z f g).natDegree ≤ (b-1)+(b-1) := by
  have deg (w : Bits b) : (word w).natDegree ≤ b-1 :=
    natDegree_sum_le_of_forall_le _ _ fun i _ => (natDegree_monomial_le _).trans (by omega)
  unfold honest
  refine natDegree_sum_le_of_forall_le _ _ fun i _ => natDegree_mul_le.trans
    (Nat.add_le_add (deg _) ?_)
  unfold polyRow
  refine natDegree_sum_le_of_forall_le _ _ fun j _ => natDegree_mul_le.trans ?_
  simpa only [natDegree_C,zero_add] using deg (g j)

/--
id: F3166
from: [I0462, F3159, F3164, F3165, E03280]
keywords: [integer quotient, binary challenge, completeness, matrix projection]

The integer answer maps to the full field projection. -/
theorem image (Z : I → J → ℤ) (f : I → Bits b) (g : J → Bits b) :
    red p (honest Z f g) = mix (fun i j => (Z i j:ZMod p)) f g := by
  unfold honest mix polyRow
  simp only [_root_.map_sum,_root_.map_mul]
  have hc (z : ℤ) : red p (C z)=C (z:ZMod p) := by
    change Polynomial.map _ _ = _
    rw [Polynomial.map_C]
    rfl
  simp only [hc]

/--
id: F3167
from: [I0462, F3165, F3166, E03280]
keywords: [field projection, degree cap, residue representative, polynomial filter]

The same degree bound holds even if a row is not integral. -/
theorem degreeMix [NeZero p] (R : I → J → ZMod p) (f : I → Bits b) (g : J → Bits b) :
    (mix R f g).natDegree ≤ (b-1)+(b-1) := by
  let Z : I → J → ℤ := fun i j => (R i j).val
  have e : (fun i j => (Z i j:ZMod p))=R := by
    funext i j
    simp only [Z,Int.cast_natCast,ZMod.natCast_zmod_val]
  have h := image (p:=p) Z f g
  rw [e] at h
  rw [←h]
  exact natDegree_map_le.trans (length Z f g)

variable [Field E] [Fact p.Prime]

/--
id: F3168
from: [I0462, F3159, F3166, E03270, E03280]
keywords: [evaluation, extension field, separable projection, product weights]

The verified matrix read at one point factors into a row direction
and a column direction, without interpolating their product. -/
theorem separate (φ : ZMod p →+* E) (R : I → J → ZMod p)
    (f : I → Bits b) (g : J → Bits b) (z : E) :
    ((mix R f g).map φ).eval z =
      ∑ i, ((red p (word (f i))).map φ).eval z *
        ∑ j, φ (R i j) * ((red p (word (g j))).map φ).eval z := by
  simp only [mix,Polynomial.map_sum,Polynomial.map_mul,Polynomial.map_C,
    eval_finset_sum,eval_mul,eval_C]

/--
id: F3169
from: [I0462, F0108, F3167, E03279, E03280]
keywords: [polynomial evaluation, interpolation, challenge fiber, adaptive response]

More than 2b−2 distinct passing points for a fixed answer force
exact coefficient agreement in the original proof field. -/
theorem many (φ : ZMod p →+* E) (R : I → J → ZMod p)
    (f : I → Bits b) (g : J → Bits b) (a : ℤ[X])
    (ha : a.natDegree ≤ (b-1)+(b-1)) (s : Finset E)
    (ok : ∀ z ∈ s, ((red p a).map φ).eval z = ((mix R f g).map φ).eval z)
    (large : (b-1)+(b-1) < s.card) :
    red p a = mix R f g := by
  apply Polynomial.map_injective φ φ.injective
  refine eq_of_natDegree_lt_card_of_eval_eq' _ _ s ok (lt_of_le_of_lt (max_le ?_ ?_) large)
  · exact natDegree_map_le.trans (natDegree_map_le.trans ha)
  · exact natDegree_map_le.trans (degreeMix R f g)

variable [Fintype E] [DecidableEq I] [DecidableEq J]

/--
id: F3170
from: [I0462, F3163, F3169, E03279, E03280]
keywords: [fresh point, soundness, adaptive list, extension size, divisibility]

Given a pre-bound matrix with one bad row, each pair of filter
families gets its own short answer before the evaluation point.
The joint error fraction is at most 2^-128 + 256/card E. -/
theorem joint (φ : ZMod p →+* E) (R : I → J → ZMod p) (i : I) (t : ℕ)
    (W : J → ℤ) (K : ℤ) (hK : 0 ≤ K) (ht : 0<t) (nz : (t:ZMod p) ≠ 0)
    (row : ∀ k, (t:ZMod p)*R i k=W k) (bad : ∃ k, ¬(t:ℤ) ∣ W k)
    (small : 2*K*t + 129*mass W < p)
    (a : Pair I J (Bits 129) → ℤ[X]) (s : Pair I J (Bits 129) → Finset E)
    (cap : ∀ x k, |(a x).coeff k| ≤ K) (deg : ∀ x, (a x).natDegree ≤ 256)
    (ok : ∀ x z, z ∈ s x →
      ((red p (a x)).map φ).eval z = ((mix R x.1 x.2).map φ).eval z) :
    (∑ x, (s x).card) * 2^128 ≤
      Fintype.card (Pair I J (Bits 129)) * (Fintype.card E + 256 * 2^128) := by
  classical
  let T := univ.filter (fun x => 256 < (s x).card)
  have bound := binary R i t W K hK ht nz row bad small T (by
    intro x hx
    exact ⟨a x,cap x,many φ R x.1 x.2 (a x) (deg x) (s x) (ok x) (mem_filter.mp hx).2⟩)
  have each (x) : (s x).card ≤ (if 256 < (s x).card then Fintype.card E else 0) + 256 := by
    split
    · exact (card_le_univ _).trans (Nat.le_add_right _ _)
    · omega
  have h := sum_le_sum (s:=univ) (fun x _ => each x)
  rw [sum_add_distrib,←sum_filter,sum_const,sum_const,card_univ,smul_eq_mul,smul_eq_mul] at h
  refine (Nat.mul_le_mul_right (2^128) h).trans ?_
  change (T.card * Fintype.card E + _)*_ ≤ _
  rw [add_mul,mul_add (Fintype.card _),mul_assoc (Fintype.card _),mul_right_comm T.card]
  exact Nat.add_le_add_right (Nat.mul_le_mul_right _ bound) _

end
end Akita.FilterEval
