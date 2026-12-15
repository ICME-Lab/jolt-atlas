import Akita.LastDecision
import Akita.Causal
import Mathlib.Algebra.Module.Pi
import Mathlib.Algebra.Module.BigOperators

/-! I0302. A registered image of an integer matrix. All statements
return algebraic witnesses, without assuming a hardness bound. -/

namespace Akita.IntegerImage
open Finset
noncomputable section
variable {I J G : Type*} [AddCommGroup G] {M L U B D : ℤ}

def Short (A : (I → ℤ) →+ G) (B : ℤ) (z : I → ℤ) : Prop :=
  z ≠ 0 ∧ (∀ i, |z i| ≤ B) ∧ A z = 0

def residue (I : Type*) (p : ℕ) : (I → ℤ) →+ (I → ZMod p) where
  toFun z i := z i
  map_zero' := by ext; simp
  map_add' _ _ := by ext; simp

/--
id: F2113
from: [I0302, F0058]
keywords: [integer lift, coefficient norm, bounded kernel, public matrix]

With twice the bound below the modulus, the residue of the exhibited
integer vector is nonzero. Each coordinate has a unique bounded lift.
-/
theorem lift {p : ℕ} (A : (I → ZMod p) →+ G) (z : I → ℤ)
    (small : 2 * B < p) (s : Short (A.comp (residue I p)) B z) :
    residue I p z ≠ 0 ∧ A (residue I p z) = 0 ∧
    ∀ i, ∃! a : ℤ, |a| ≤ B ∧ (a : ZMod p) = residue I p z i := by
  obtain ⟨ne, bd, zero⟩ := s
  refine ⟨?_, zero, fun i => ⟨z i, ⟨bd i, rfl⟩, fun a ha => ?_⟩⟩
  · intro h
    apply ne
    ext i
    apply Parity.no_wrap (p:=p) (bd i) (by simpa using ((abs_nonneg _).trans (bd i) : (0:ℤ) ≤ B)) small
    simpa [residue] using congrFun h i
  · exact Parity.no_wrap ha.1 (bd i) small ha.2

section Matrix
variable [Fintype J]

def product (W : I → J → ℤ) (x : J → ℤ) (i : I) : ℤ := ∑ j, W i j * x j

def online (A : (I → ℤ) →+ G) (W : I → J → ℤ) (x : J → ℤ) : G :=
  ∑ j, x j • A (fun i => W i j)

/--
id: F2114
from: [I0302, I0119, I0235]
keywords: [linear image, matrix product, model registration, preprocessing]

The online matrix for the image consists of the images of the signed
weight columns. The public map only has to preserve integer addition.
-/
theorem push (A : (I → ℤ) →+ G) (W : I → J → ℤ) (x : J → ℤ) :
    A (product W x) = online A W x := by
  have h : product W x = ∑ j, x j • (fun i => W i j) := by
    ext i
    simp [product, sum_apply, mul_comm]
  rw [h, map_sum]
  exact sum_congr rfl fun _ _ => map_zsmul ..

/--
id: F2115
from: [I0302, F2114]
keywords: [preprocessed product, bounded residual, kernel witness]

A false integer product satisfying the image equation gives the
explicit short kernel vector. No field-valued mask enters the bound.
-/
theorem failed (A : (I → ℤ) →+ G) (W : I → J → ℤ) (x : J → ℤ) (y : I → ℤ)
    (bad : y ≠ product W x) (bd : ∀ i, |y i - product W x i| ≤ B)
    (test : A y = online A W x) : Short A B (y - product W x) := by
  exact ⟨sub_ne_zero.mpr bad, bd, by rw [map_sub, push, test, sub_self]⟩

/--
id: F2116
from: [I0302, F0057, F1666]
keywords: [low-bit inputs, certified weight mass, coefficient bound, heterogeneous rows]

The product envelope can use a different input bound per column
and the true absolute weights in each registered row.
-/
theorem envelope (W : I → J → ℤ) (x r : J → ℤ) (y : I → ℤ)
    (hx : ∀ j, |x j| ≤ r j) (hy : ∀ i, |y i| + ∑ j, |W i j| * r j ≤ B) (i : I) :
    |y i - product W x i| ≤ B := by
  refine (abs_sub _ _).trans (le_trans ?_ (hy i))
  refine add_le_add le_rfl ((abs_sum_le_sum_abs _ _).trans (sum_le_sum fun j _ => ?_))
  rw [abs_mul]
  exact mul_le_mul_of_nonneg_left (hx j) (abs_nonneg _)
end Matrix

def diff (o : I) : (I → ℤ) →+ (I → ℤ) where
  toFun z i := z i - z o
  map_zero' := by ext; simp
  map_add' _ _ := by ext; simp; ring

/--
id: F2117
from: [I0302, I0278]
keywords: [fixed reference row, translation invariance, score differences]

One fixed difference map removes exactly a common additive shift.
-/
theorem constant (o : I) (z : I → ℤ) : diff o z = 0 ↔ ∀ i, z i = z o := by
  simp [diff, funext_iff, sub_eq_zero]

/--
id: F2118
from: [I0302, F2114, F2117]
keywords: [vocabulary differences, reference row, gap equation, registered columns]

The reference is independent of the returned token. The online test
uses only the registered column images and an image of the gaps.
-/
theorem relative [Fintype J] (A : (I → ℤ) →+ G) (o : I) (W : I → J → ℤ)
    (x : J → ℤ) (d : I → ℤ) :
    A (diff o (product W x + d)) = online (A.comp (diff o)) W x + A (diff o d) := by
  rw [map_add, map_add, ← push]
  rfl

/--
id: F2119
from: [I0302, F2117]
keywords: [bounded kernel, gap width, difference range, common shift]

Two actual scores in the interval and two nonnegative gaps pay for
one interval width and one gap cap, irrespective of the reference.
-/
theorem diameter (o : I) (a d : I → ℤ) (ha : ∀ i, L ≤ a i ∧ a i ≤ U)
    (hd : ∀ i, 0 ≤ d i ∧ d i ≤ B) (i : I) :
    |diff o (a+d) i| ≤ U-L+B := by
  change |(a i+d i)-(a o+d o)| ≤ _
  rw [abs_le]
  have := ha i
  have := ha o
  have := hd i
  have := hd o
  omega

variable [LinearOrder I]

def First (a : I → ℤ) (w : I) (D h : ℤ) : Prop :=
  (∀ i, (a i+h)/D ≤ (a w+h)/D) ∧ ∀ i, i < w → (a i+h)/D < (a w+h)/D

def Gaps (d : I → ℤ) (w : I) (D : ℤ) : Prop :=
  (∀ i, 0 ≤ d i) ∧ (∀ i, i < w → D ≤ d i) ∧ d w < D

def Anchor (D h a d : ℤ) : Prop := ∃ t : ℤ, a+d+h+1 = (t+1)*D

/--
id: F2120
from: [I0302, F0189, F0190, F1668, F2117]
keywords: [rounded argmax, first maximum, congruence, reference row, integer division]

The congruence of one absolute score puts the common translated
endpoint on the correct boundary for every rounded comparison.
-/
theorem decideFirst {a d : I → ℤ} {w o : I} {h : ℤ} (pos : 0 < D)
    (ok : Gaps d w D) (same : diff o (a+d) = 0) (ref : Anchor D h (a o) (d o)) :
    First a w D h := by
  obtain ⟨t,ht⟩ := ref
  have level (i : I) : a i + d i + h + 1 = (t+1)*D := by
    rw [← ht]
    exact congrArg (fun z : ℤ => z+h+1) ((constant o _).mp same i)
  have le (i : I) : (a i+h)/D ≤ t := by
    have : (a i+h)/D < t+1 := (Int.ediv_lt_iff_lt_mul pos).mpr (by
      have := ok.1 i
      have := level i
      omega)
    omega
  have win : t ≤ (a w+h)/D := (Int.le_ediv_iff_mul_le pos).mpr (by
    have := ok.2.2
    linarith [level w])
  refine ⟨fun i => (le i).trans win, fun i hi => lt_of_lt_of_le ?_ win⟩
  exact (Int.ediv_lt_iff_lt_mul pos).mpr (by linarith [level i, ok.2.1 i hi])

/--
id: F2121
from: [I0302, F0189, F0190, F2117, F2120]
keywords: [completeness, vocabulary gap, rounded threshold, first maximum]

Every genuine first maximum has one common certificate, including
the anchor and a gap cap derived from the score interval.
-/
theorem honest {a : I → ℤ} {w : I} {h : ℤ} (o : I) (pos : 0 < D)
    (ha : ∀ i, L ≤ a i ∧ a i ≤ U) (first : First a w D h) :
    ∃ d : I → ℤ, Gaps d w D ∧ (∀ i, d i ≤ U-L+D-1) ∧
      diff o (a+d) = 0 ∧ Anchor D h (a o) (d o) := by
  let t := (a w+h)/D
  let d := fun i => (t+1)*D-1-h-a i
  have lo : t*D ≤ a w+h := (Int.le_ediv_iff_mul_le pos).mp le_rfl
  have hi (i : I) : a i+h < (t+1)*D :=
    (Int.ediv_lt_iff_lt_mul pos).mp (Int.lt_add_one_of_le (first.1 i))
  refine ⟨d, ⟨fun i => ?_, fun i lt => ?_, ?_⟩, fun i => ?_, (constant o _).mpr ?_, t, ?_⟩
  · unfold d
    have := hi i
    omega
  · have := (Int.ediv_lt_iff_lt_mul pos).mp (first.2 i lt)
    change a i+h < t*D at this
    unfold d
    linarith
  · unfold d
    linarith
  · unfold d
    linarith [(ha i).1, (ha w).2]
  · intro i
    simp only [Pi.add_apply, d]
    ring
  · unfold d
    ring

/--
id: F2122
from: [I0302, F2119, F2120]
keywords: [false prediction, vocabulary gap, short kernel, extraction]

All witnesses are integer vectors here. An accepted image for a
wrong index produces the displayed nonzero bounded kernel vector.
-/
theorem wrong {a d : I → ℤ} {w o : I} {h : ℤ} (A : (I → ℤ) →+ G)
    (pos : 0 < D) (ha : ∀ i, L ≤ a i ∧ a i ≤ U)
    (ok : Gaps d w D) (bd : ∀ i, d i ≤ B) (ref : Anchor D h (a o) (d o))
    (bad : ¬ First a w D h) (test : A (diff o (a+d)) = 0) :
    Short A (U-L+B) (diff o (a+d)) :=
  ⟨fun same => bad (decideFirst pos ok same ref),
   diameter o a d ha (fun i => ⟨ok.1 i,bd i⟩), test⟩

/--
id: F2123
from: [I0302, F2120, F1668]
keywords: [unrounded argmax, winning value, integer anchor]

Without rounding no anchor needs to be sent or proved.
-/
theorem raw (a d h : ℤ) : Anchor 1 h a d := by
  exact ⟨a+d+h, by ring⟩

/--
id: F2124
from: [I0302, F0191, F2117, F2120]
keywords: [rounded tie, common shift, anchor counterexample]

The same relative scores can yield different rounded first choices.
-/
theorem shift :
    let a := fun i : Fin 2 => (i.val : ℤ)
    let b := fun i => a i + 1
    let d := fun i => 1 - a i
    Gaps d 0 2 ∧ diff 0 (b+d) = 0 ∧ First a 0 2 0 ∧ ¬ First b 0 2 0 := by
  dsimp
  refine ⟨?_, (constant _ _).mpr ?_, ?_, ?_⟩
  · unfold Gaps
    decide
  · intro i
    simp
    ring
  · unfold First
    decide
  · unfold First
    decide

/--
id: F2125
from: [I0302, F1664, F1666, F2119, F2122]
keywords: [Maverick, signed weight, decision bit planes, coefficient norm]

This width includes the earlier-ID adjustment as well as a maximal
37-bit value on an arbitrary losing row.
-/
theorem maverickWidth :
    2*LastDecision.cap + 2^37 = 223296356352 ∧
    2*LastDecision.cap < (2:ℤ)^37 ∧
    2*(223296356352:ℤ) < RoundTie.P := by decide

end
end Akita.IntegerImage
