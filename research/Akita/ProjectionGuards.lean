import Akita.DeviceAuthor

/-! I0652. Precomputed extrema for exact products over a group of outputs. -/
namespace Akita.ProjectionGuards
open Finset
variable {I : Type*} [Fintype I]

def upper (x p n : ℤ) := max x 0 * p + max (-x) 0 * n
def value (x p n : ℤ) := if 0 ≤ x then p else -n
def envelope (x p n : I → ℤ) := ∑ i, upper (x i) (p i) (n i)
def box (w p n : I → ℤ) := ∀ i, -n i ≤ w i ∧ w i ≤ p i

/--
id: F4470
from: [I0652, E04657]
keywords: [signed product, coordinate extremum, grouped bounds]

Zero belongs to every coordinate interval. The upper bound is attained
at a sign-dependent endpoint and never exceeds the absolute estimate.
-/
theorem one (x p n w : ℤ) (hp : 0 ≤ p) (hn : 0 ≤ n) (hw : -n ≤ w ∧ w ≤ p) :
    x*w ≤ upper x p n ∧ upper x p n=x*value x p n ∧
    -n ≤ value x p n ∧ value x p n ≤ p ∧ upper x p n ≤ |x| * max p n := by
  unfold upper value
  by_cases h : 0 ≤ x
  · rw [if_pos h,max_eq_left h,max_eq_right (by omega : -x ≤ 0),zero_mul,add_zero,abs_of_nonneg h]
    exact ⟨mul_le_mul_of_nonneg_left hw.2 h,rfl,by omega,le_rfl,
      mul_le_mul_of_nonneg_left (le_max_left _ _) h⟩
  · have k : 0 ≤ -x := by omega
    rw [if_neg h,max_eq_right (by omega : x≤0),max_eq_left k,zero_mul,zero_add,
        abs_of_nonpos (by omega : x ≤ 0)]
    exact ⟨by nlinarith [hw.1],by ring,le_rfl,by omega,
      mul_le_mul_of_nonneg_left (le_max_right _ _) k⟩

/--
id: F4471
from: [I0652, F4470]
keywords: [signed row envelope, independent column extrema, sharpness]

The endpoint row is feasible in the independent box, even when it
combines entries from distinct output coordinates of the real matrix.
-/
theorem extremum (x p n : I → ℤ) (hp : ∀ i, 0 ≤ p i) (hn : ∀ i, 0 ≤ n i) :
    (∀ w, box w p n → (∑ i, x i*w i) ≤ envelope x p n) ∧
    (∃ w, box w p n ∧ envelope x p n=∑ i, x i*w i) ∧
    envelope x p n ≤ ∑ i, |x i| * max (p i) (n i) := by
  have a (i) := one (x i) (p i) (n i) 0 (hp i) (hn i) ⟨neg_nonpos.mpr (hn i),hp i⟩
  refine ⟨fun w h => sum_le_sum fun i _ => (one _ _ _ _ (hp i) (hn i) (h i)).1,
    ⟨fun i => value (x i) (p i) (n i),fun i => ⟨(a i).2.2.1,(a i).2.2.2.1⟩,?_⟩,?_⟩
  · exact sum_congr rfl fun i _ => (a i).2.1
  · exact sum_le_sum fun i _ => (a i).2.2.2.2

/--
id: F4472
from: [I0652, F4471]
keywords: [binary64, signed certificate, row group, worst case]

Two terms characterize exact range coverage of the entire box.
-/
theorem exactBox (x p n : I → ℤ) (B : ℤ) (hp : ∀ i, 0 ≤ p i) (hn : ∀ i, 0 ≤ n i) :
    (∀ w, box w p n → |∑ i, x i*w i| ≤ B) ↔
      envelope x p n ≤ B ∧ envelope x n p ≤ B := by
  have neg (w p n : I → ℤ) (h : box w p n) : box (fun i => -w i) n p :=
    fun i => by have := h i; dsimp only; omega
  obtain ⟨a,⟨u,hu,eu⟩,_⟩ := extremum x p n hp hn
  obtain ⟨b,⟨v,hv,ev⟩,_⟩ := extremum x n p hn hp
  constructor
  · intro h
    rw [eu,ev]
    have f := h _ (neg _ _ _ hv)
    simp only [mul_neg,sum_neg_distrib,abs_neg] at f
    exact ⟨(le_abs_self _).trans (h u hu),(le_abs_self _).trans f⟩
  · rintro ⟨c,d⟩ w h
    have t := (b _ (neg _ _ _ h)).trans d
    simp only [mul_neg,sum_neg_distrib] at t
    exact abs_le.mpr ⟨by omega,(a _ h).trans c⟩

/--
id: F4473
from: [I0652, F4472, F3914, F3915]
keywords: [arbitrary reduction, GEMM, binary64, signed interval guard]

Every disjoint binary reduction of every covered output is exact under
the same rounding contract as the earlier full product test.
-/
theorem tree [DecidableEq I] (x w p n : I → ℤ) (hp : ∀ i, 0 ≤ p i) (hn : ∀ i, 0 ≤ n i)
    (hw : box w p n) (test : envelope x p n ≤ 2^53 ∧ envelope x n p ≤ 2^53)
    (round : ℤ → ℤ) (stable : ∀ y, |y| ≤ 2^53 → round y=y)
    (s : Finset I) (z : ℤ) (t : DeviceAuthor.Tree (fun i => x i*w i) round s z) :
    z=∑ i ∈ s, x i*w i := by
  refine DeviceAuthor.tree stable ((DeviceAuthor.sharp _ _).mp ?_) t
  intro r
  have ok : box (fun i => if i ∈ r then w i else 0) p n := by
    intro i
    dsimp only
    split
    · exact hw i
    · exact ⟨neg_nonpos.mpr (hn i),hp i⟩
  have y := (exactBox x p n _ hp hn).mpr test _ ok
  simpa only [mul_ite,mul_zero,← sum_filter,filter_mem_eq_inter,univ_inter] using y

/--
id: F4474
from: [I0652, F4471]
keywords: [most conservative test, maximum coefficient, group bound]

The precomputed absolute column coefficients are enough for both
signed bounds. This test needs only one contraction per group.
-/
theorem absolute (x p n : I → ℤ) (B : ℤ) (hp : ∀ i, 0 ≤ p i) (hn : ∀ i, 0 ≤ n i)
    (test : (∑ i, |x i| * max (p i) (n i)) ≤ B) :
    envelope x p n ≤ B ∧ envelope x n p ≤ B := by
  refine ⟨(extremum x p n hp hn).2.2.trans test,(extremum x n p hn hp).2.2.trans ?_⟩
  simpa only [max_comm] using test

end Akita.ProjectionGuards
