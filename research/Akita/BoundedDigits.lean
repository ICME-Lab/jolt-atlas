import Akita.IntervalStride

/-! I0690. A finite form of the completeness criterion with variable
multiplicities and a prescribed maximum absolute residual. -/
namespace Akita.BoundedDigits
open Finset
variable {I : Type*}

def value (s : Finset I) (w u : I → ℤ) := ∑ i ∈ s, w i*u i
def small (s : Finset I) (w : I → ℤ) (i : I) := s.filter fun j => w j < w i
def close (s : Finset I) (w u : I → ℤ) (D : ℤ) :=
  ∀ t : ℤ, 0 ≤ t → t ≤ value s w u →
    ∃ z : I → ℤ, (∀ i ∈ s, 0 ≤ z i ∧ z i ≤ u i) ∧ |t-value s w z| ≤ D
def gaps (s : Finset I) (w u : I → ℤ) (D : ℤ) :=
  ∀ i ∈ s, 0 < u i → w i ≤ value (small s w i) w u+2*D+1

/--
id: F4824
from: [I0268, I0690, F1737, F1749, E04881]
keywords: [interval stride, covering radius, translated sums, bounded digit]

A new nonnegative digit extends an interval with the same tolerance
provided that successive translates of its thickening touch or overlap.
-/
theorem shift (T D w u t : ℤ)
    (nw : 0 ≤ w) (nu : 0 ≤ u) (gap : 0 < u → w ≤ T+2*D+1)
    (lo : -D ≤ t) (hi : t ≤ T+w*u+D) :
    ∃ j : ℤ, 0 ≤ j ∧ j ≤ u ∧ -D ≤ t-w*j ∧ t-w*j ≤ T+D := by
  rcases nw.eq_or_lt with z|p
  · rw [← z,zero_mul] at hi
    exact ⟨0,le_rfl,nu,by omega,by omega⟩
  rcases nu.eq_or_lt with z|p'
  · rw [← z,mul_zero] at hi
    exact ⟨0,le_rfl,nu,by omega,by omega⟩
  obtain ⟨j,a,b,l,h⟩ := (IntervalStride.image (T+2*D+1) u w (t+D)
    nu ⟨p,gap p'⟩).mpr ⟨by omega,by omega⟩
  exact ⟨j,a,b,by omega,by omega⟩

/--
id: F4825
from: [I0690, F4824, E04881]
keywords: [finite completeness, repeated digits, induction by maximum, integer cover]

All smaller live digits together bridge each step. The conclusion
also covers the external D positions at either end.
-/
theorem cover (s : Finset I) (w u : I → ℤ) (D : ℤ)
    (nw : ∀ i, 0 ≤ w i) (nu : ∀ i, 0 ≤ u i) (ok : gaps s w u D)
    (t : ℤ) (lo : -D ≤ t) (hi : t ≤ value s w u + D) :
    ∃ z : I → ℤ, (∀ i ∈ s, 0 ≤ z i ∧ z i ≤ u i) ∧ |t-value s w z| ≤ D := by
  classical
  induction s using induction_on_max_value w generalizing t with
  | empty =>
    simp [value] at hi
    exact ⟨fun _ => 0,by simp,by simpa [value,abs_le] using And.intro lo hi⟩
  | insert a s fresh top ih =>
    have prev : gaps s w u D := by
      intro i ins h
      have b := ok i (mem_insert_of_mem ins) h
      simpa [small,filter_insert,not_lt.mpr (top i ins)] using b
    have step : 0 < u a → w a ≤ value s w u+2*D+1 := by
      intro h
      have b := ok a (mem_insert_self _ _) h
      have sub : small (insert a s) w a ⊆ s := by
        intro i hi
        obtain ⟨m,v⟩ := mem_filter.mp hi
        exact (mem_insert.mp m).resolve_left (by rintro rfl; exact lt_irrefl _ v)
      have paid : value (small (insert a s) w a) w u ≤ value s w u :=
        sum_le_sum_of_subset_of_nonneg sub (fun i _ _ => mul_nonneg (nw i) (nu i))
      omega
    have dec (f : I → ℤ) : value (insert a s) w f=value s w f+w a*f a := by
      rw [value,sum_insert fresh,add_comm]
      rfl
    rw [dec] at hi
    obtain ⟨j,jn,ju,l,h⟩ := shift _ _ _ _ _ (nw a) (nu a) step lo hi
    obtain ⟨z,range,near⟩ := ih prev _ l h
    let y (i : I) := if i=a then j else z i
    have ys : value s w y=value s w z := sum_congr rfl fun i m => by
      rw [show y i=z i from if_neg (by rintro rfl; exact fresh m)]
    refine ⟨y,?_,?_⟩
    · intro i hi
      rcases mem_insert.mp hi with rfl|m
      · simpa [y] using And.intro jn ju
      · rw [show y i=z i from if_neg (by rintro rfl; exact fresh m)]
        exact range i m
    · rw [dec,ys,show y a=j from if_pos rfl,add_comm,← sub_sub]
      exact near

/--
id: F4826
from: [I0690, F4825, E04881]
keywords: [gap witness, finite Brown criterion, necessary and sufficient, bounded multiplicity]

If a live weight exceeds the available span by more than 2D+1,
a target immediately above the smaller digits has no representation.
-/
theorem criterion (s : Finset I) (w u : I → ℤ) (D : ℤ) (nd : 0 ≤ D)
    (nw : ∀ i, 0 ≤ w i) (nu : ∀ i, 0 ≤ u i) :
    close s w u D ↔ gaps s w u D := by
  refine ⟨?_,fun ok t lo hi => cover s w u D nw nu ok t (by omega) (by omega)⟩
  intro ok i inside active
  let a := small s w i
  let t := value a w u+D+1
  have pos : 0 ≤ value a w u := sum_nonneg fun j _ => mul_nonneg (nw j) (nu j)
  have top : w i ≤ value s w u :=
    le_trans (by simpa using mul_le_mul_of_nonneg_left (show 1 ≤ u i by omega) (nw i))
      (single_le_sum (f:=fun j => w j*u j) (fun j _ => mul_nonneg (nw j) (nu j)) inside)
  by_contra! bad
  change value a w u+2*D+1 < w i at bad
  obtain ⟨z,range,near⟩ := ok t (by unfold t; omega) (by unfold t; omega)
  rw [abs_le] at near
  have zero (j : I) (m : j ∈ s) (outside : j ∉ a) : z j=0 := by
    have ge : w i ≤ w j := le_of_not_gt fun l => outside (mem_filter.mpr ⟨m,l⟩)
    have pay : w j*z j ≤ value s w z :=
      single_le_sum (f:=fun r => w r*z r) (fun r hr =>
        mul_nonneg (nw r) (range r hr).1) m
    have nn := (range j m).1
    by_contra! b
    have used := mul_le_mul_of_nonneg_left (show 1 ≤ z j by omega) (nw j)
    unfold t at near
    omega
  have rest : value s w z ≤ value a w u := by
    unfold value
    rw [← sum_subset (show a ⊆ s from filter_subset _ _)
      (fun j m no => by rw [zero j m no,mul_zero])]
    exact sum_le_sum fun j m => mul_le_mul_of_nonneg_left
      (range j (mem_filter.mp m).1).2 (nw j)
  unfold t at near
  omega

end Akita.BoundedDigits
