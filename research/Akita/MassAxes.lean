import Akita.CommonColumns
import Akita.DerivedCommitment

/-! I0410. Rearranging a common read and charging the actual midpoint of its digits. -/
namespace Akita.MassAxes
open Akita.CommonColumns Finset

variable {I J K F : Type*} [Fintype I] [Fintype J] [Fintype K] [Field F]

def join (e : I ⊕ J ≃ K) : ((I → Bool) × (J → Bool)) ≃ (K → Bool) :=
  (Equiv.sumArrowEquivProdArrow I J Bool).symm.trans (e.arrowCongr (Equiv.refl Bool))

/--
id: F2731
from: [I0410, F2180, F2183, E02825, E02828]
keywords: [arbitrary bit partition, common point, equality polynomial, reindexing]

Reorder the bits of one multilinear evaluation by any fixed equivalence.
Each high assignment uses the same low mask. -/
theorem splitRead [DecidableEq I] [DecidableEq J] [DecidableEq K]
    (e : I ⊕ J ≃ K) (r : K → F) (w : (K → Bool) → F) :
    ∑ u, w u * weight r u =
      ∑ a, weight (fun i => r (e (.inl i))) a *
        ∑ b, w (join e (a,b)) * weight (fun j => r (e (.inr j))) b := by
  rw [← (join e).sum_comp (fun u => w u * weight r u),Fintype.sum_prod_type]
  refine sum_congr rfl fun a _ => ?_
  rw [mul_sum]
  refine sum_congr rfl fun b _ => ?_
  unfold weight
  rw [← e.prod_comp (fun k => if join e (a,b) k then r k else 1-r k),
    Fintype.prod_sum_type]
  have joined (k : I ⊕ J) : join e (a,b) (e k) = Sum.elim a b k := by
    change Sum.elim a b (e.symm (e k)) = _
    rw [Equiv.symm_apply_apply]
  simp only [joined,Sum.elim_inl,Sum.elim_inr]
  ring

/--
id: F2732
from: [I0410, F2128, F2170, E02827]
keywords: [asymmetric interval, even radix, signed mass, midpoint, box bound]

The independent digit interval from −c through c−1 admits an exact
test using both the absolute mass and the signed sum. -/
theorem interval (w : J → ℤ) (c M : ℤ) (hc : 1 ≤ c) :
    (∀ u : J → ℤ, (∀ j, -c ≤ u j ∧ u j < c) → |∑ j, w j * u j| ≤ M) ↔
      (∑ j, |w j|)*(2*c-1) + |∑ j, w j| ≤ 2*M := by
  have center (u : J → ℤ) :
      (∑ j, w j * (2*u j+1)) = 2*(∑ j, w j * u j) + ∑ j, w j := by
    rw [mul_sum,← sum_add_distrib]
    exact sum_congr rfl fun j _ => by ring
  constructor
  · intro all
    let u := fun j => if w j < 0 then -c else c-1
    let v := fun j => -u j - 1
    have hu (j) : -c ≤ u j ∧ u j < c := by unfold u; split <;> omega
    have hv (j) : -c ≤ v j ∧ v j < c := by unfold v; specialize hu j; omega
    have p := abs_le.mp (all u hu)
    have q := abs_le.mp (all v hv)
    have a : ∑ j, w j * (2*u j+1) = (∑ j, |w j|)*(2*c-1) := by
      rw [sum_mul]
      refine sum_congr rfl fun j _ => ?_
      unfold u
      split
      · next h => rw [abs_of_neg h]; ring
      · next h => rw [abs_of_nonneg (le_of_not_gt h)]; ring
    have b : ∑ j, w j * (2*v j+1) = -∑ j, w j * (2*u j+1) := by
      rw [← sum_neg_distrib]
      exact sum_congr rfl fun j _ => by unfold v; ring
    rw [a,center] at b
    rw [center] at a
    rw [abs_eq_max_neg]
    omega
  · intro lim u ok
    have bound := (DerivedCommitment.box w (2*c-1) ((∑ j, |w j|)*(2*c-1))
      (by omega)).mpr le_rfl (fun j => 2*u j+1) (fun j => by
        specialize ok j
        change |2*u j+1| ≤ 2*c-1
        rw [abs_le]
        omega)
    rw [center,abs_le] at bound
    rw [abs_eq_max_neg] at lim
    rw [abs_le]
    omega

def span (b : ℤ) : ℕ → ℤ
  | 0 => 0
  | n+1 => 1+b*span b n

/--
id: F2733
from: [I0410, F2727, E02821, E02827]
keywords: [even radix, finite digit expansion, signed interval, public multiplier]

Exactly n signed places cover the translated interval, including both
endpoints. The top digit needs no special convention. -/
theorem cover (c : ℤ) (hc : 1 ≤ c) (n : ℕ) (x : ℤ)
    (lo : -c*span (2*c) n ≤ x) (hi : x ≤ (c-1)*span (2*c) n) :
    ∃ u : Fin n → ℤ, (∀ i, -c ≤ u i ∧ u i < c) ∧ ∑ i, (2*c)^i.val * u i = x := by
  induction n generalizing x with
  | zero =>
    simp only [span,mul_zero] at lo hi
    exact ⟨fun _ => 0,fun j => Fin.elim0 j,by simp [le_antisymm hi lo]⟩
  | succ n ih =>
    let q := (x+c)/(2*c)
    have p : 0 < 2*c := by omega
    rw [span] at lo hi
    have l : -c*span (2*c) n ≤ q := (Int.le_ediv_iff_mul_le p).mpr (by linarith)
    have h : q < (c-1)*span (2*c) n + 1 := (Int.ediv_lt_iff_lt_mul p).mpr (by linarith)
    obtain ⟨u,ok,r⟩ := ih q l (by omega)
    have low : q*(2*c) ≤ x+c := (Int.le_ediv_iff_mul_le p).mp le_rfl
    have high : x+c < (q+1)*(2*c) := (Int.ediv_lt_iff_lt_mul p).mp (by change q < q+1; omega)
    refine ⟨Fin.cons (x-q*(2*c)) u,?_,?_⟩
    · intro i
      cases i using Fin.cases
      · simp only [Fin.cons_zero]; constructor <;> linarith
      · simpa using ok _
    simp only [Fin.sum_univ_succ,Fin.val_zero,pow_zero,one_mul,Fin.cons_zero,
      Fin.val_succ,Fin.cons_succ,pow_succ',mul_assoc,← mul_sum,r]
    ring

/--
id: F2734
from: [I0410, F2733, F2727, E02821, E02827]
keywords: [radix 24, radix 20, modulus, centered field, digit capacity]

Two choices cover every centered representative modulo 2^64−59. -/
theorem centered (x : ℤ) (h : |x| ≤ (2^64-60)/2) :
    (∃ u : Fin 14 → ℤ, (∀ i, -12 ≤ u i ∧ u i < 12) ∧ ∑ i, 24^i.val * u i = x) ∧
    (∃ u : Fin 15 → ℤ, (∀ i, -10 ≤ u i ∧ u i < 10) ∧ ∑ i, 20^i.val * u i = x) := by
  rw [abs_le] at h
  constructor
  · exact cover 12 (by decide) 14 x (by norm_num [span] at *; omega)
      (by norm_num [span] at *; omega)
  · exact cover 10 (by decide) 15 x (by norm_num [span] at *; omega)
      (by norm_num [span] at *; omega)

end Akita.MassAxes
