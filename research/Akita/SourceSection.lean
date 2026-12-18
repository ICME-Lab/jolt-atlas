import Akita.ScoreFill

/-! I0719. Exact projection of rows onto any proper set of coordinates. -/
namespace Akita.SourceSection
open Finset ScoreFill RatioDirection RatioBracket
variable {I J : Type} [Fintype I] [Fintype J]

def bill (x : I → ℤ) (d : ℤ) := ∑ i, peak d (x i)
def hold (x : I → ℤ) (R d : ℤ) := test x (code x d 1) (code x d 1) R (d-1) d

/--
id: F5441
from: [I0712, I0719, F5276, F5435, E05161]
keywords: [peak sum, additive score, zero reference, separability]

The bill differs from the current comparison by the fixed radius term.
-/
theorem split (x : I → ℤ) (R d : ℤ) :
    score x (code x d 1) R d=bill x d-d*R^2 := by
  have t := KeepPrice.diff x (code x d 1) 0 R d
  have e : score x 0 R d= -(d*R^2) := by simp [score,num,den,RatioDirection.norm]
  rw [e,sub_neg_eq_add] at t
  apply eq_sub_iff_add_eq.mpr
  simpa only [KeepPrice.cost,KeepPrice.value,Pi.zero_apply,code,one_mul,mul_zero,zero_mul,
    sub_zero,bill,peak] using t

/--
id: F5442
from: [I0719, F5125, F5436, F5441, E05159]
keywords: [prefix necessity, nonnegative contributions, partial input, optimal ceiling]

Every tested row pays the entire partial bill on any injected family.
-/
theorem necessary (e : J ↪ I) (x h k : I → ℤ) (R d : ℤ) (hd : 0<d)
    (t : test x h k R (d-1) d) : bill (x ∘ e) d≤d*R^2 := by
  classical
  have u := t.2.1
  rw [← t.1,split] at u
  apply le_trans _ (sub_nonpos.mp u)
  simp only [bill,Function.comp_apply]
  rw [← sum_image (f:=fun i => peak d (x i)) (s:=univ) e.injective.injOn]
  exact sum_le_sum_of_subset_of_nonneg (subset_univ _) fun i _ _ => (sandwich d (x i) hd).1

/--
id: F5443
from: [I0719, F5437, F5441, E05159]
keywords: [spare coordinate, arbitrary embedding, padding, additive bill]

Extend the prescribed coordinates by one arbitrary input and zeros elsewhere.
-/
theorem append (e : J ↪ I) (i : I) (spare : ∀ j, e j≠i)
    (u : J → ℤ) (d z : ℤ) (hd : 0<d) :
    ∃ x : I → ℤ, x ∘ e=u ∧ bill x d=bill u d+peak d z := by
  classical
  let other := fun t : I => if t=i then z else (0:ℤ)
  let x := Function.extend e u other
  have m (j : J) : x (e j)=u j := e.injective.extend_apply _ _ _
  have no : ¬∃ j, e j=i := fun ⟨j,h⟩ => spare j h
  have atI : x i=z := (Function.extend_apply' u other i no).trans (if_pos rfl)
  let s := univ.image e
  have miss : i ∉ s := fun h => by
    obtain ⟨j,_,hi⟩ := mem_image.mp h
    exact spare j hi
  refine ⟨x,funext m,?_⟩
  have small : (∑ t ∈ insert i s, peak d (x t))=bill x d := by
    apply sum_subset (subset_univ _)
    intro t _ ht
    have ne : t≠i := fun h => ht (mem_insert.mpr (Or.inl h))
    have out : ¬∃ j, e j=t := by
      rintro ⟨j,rfl⟩
      exact ht (mem_insert.mpr (Or.inr (mem_image_of_mem e (mem_univ j))))
    have zero : x t=0 := (Function.extend_apply' u other t out).trans (if_neg ne)
    rw [zero]
    simpa using endpoint d 0 hd
  rw [← small,sum_insert miss,atI,add_comm]
  unfold s
  rw [sum_image e.injective.injOn]
  simp only [m,bill]

/--
id: F5444
from: [I0712, I0719, F5441, E05159, E05161]
keywords: [full retention, one-step gain, radius gap, fixed previous direction]

A deficit below R² permits reusing the entire current direction.
-/
theorem close (x : I → ℤ) (R d : ℤ) (lo : d*R^2<bill x d+R^2)
    (hi : bill x d≤d*R^2) : hold x R d := by
  have s := split x R d
  have nn : 0≤RatioDirection.norm (code x d 1) :=
    sum_nonneg fun _ _ => sq_nonneg _
  refine ⟨rfl,s.trans_le (sub_nonpos.mpr hi),?_⟩
  unfold score den at s ⊢
  linarith only [s,lo,nn]

/--
id: F5445
from: [I0719, F5436, F5440, F5443, F5444, E05159, E05161]
keywords: [one spare coordinate, exact projection, maximum retention, integer input]

Every feasible partial bill can be completed to both comparisons
without a single direction change. The empty prefix is allowed.
-/
theorem complete (e : J ↪ I) (i : I) (spare : ∀ j, e j≠i)
    (u : J → ℤ) (R d : ℤ) (hr : 2≤R) (hd : 1<d) (cap : bill u d≤d*R^2) :
    ∃ x : I → ℤ, x ∘ e=u ∧ hold x R d := by
  have pos : 0<d := by omega
  have a : 0≤bill u d := sum_nonneg fun j _ => (sandwich d (u j) pos).1
  obtain ⟨z,_,_,hz,near⟩ := fill d R (d*R^2-bill u d) pos (by omega)
    (by omega) (by omega)
  obtain ⟨x,eq,s⟩ := append e i spare u d z pos
  have gap : 2*R≤R^2 := by nlinarith
  exact ⟨x,eq,close _ _ _ (by omega) (by omega)⟩

end Akita.SourceSection
