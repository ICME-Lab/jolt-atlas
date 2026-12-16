import Akita.CutForest
import Akita.WeightedRound
import Akita.FrequencyClasses

/-! I0370. Repeated rows and units inside one ordinary product tree.
All coordinate orders here use the low address bit first. -/
namespace Akita.RepeatBlocks
open Finset LowProjection QuotientReads
variable {A B F : Type*} [Field F]

def cut (k : ℕ) (a b c : A) (i : ℕ) := if i<k then a else if i=k then b else c
def liftPair (g : A → A → B) (x : ℕ → A) (i : ℕ) := g (x (2*i)) (x (2*i+1))

/--
id: F2551
from: [I0370, F1137, F1138, F2535, E02693]
keywords: [virtual copies, bucket root, product padding, multiplicity]

The complete rectangular product gives the desired power,
even for zero factors or zero copies.
-/
theorem power (x : ℕ → F) (n k p : ℕ) :
    (∏ j ∈ range (k+p), ∏ i ∈ range n, if j<k then x i else 1) =
      (∏ i ∈ range n, x i)^k := by
  rw [prod_range_add]
  have z : (∏ j ∈ range p, ∏ i ∈ range n, if k+j<k then x i else 1) = 1 :=
    prod_eq_one fun _ _ => prod_eq_one fun _ _ => if_neg (by omega)
  rw [z,mul_one]
  calc
    _ = ∏ _j ∈ range k, (∏ i ∈ range n, x i) :=
      prod_congr rfl fun _ hj => prod_congr rfl fun _ _ => if_pos (mem_range.mp hj)
    _ = _ := by simp

/--
id: F2552
from: [I0370, F0784, F1140, E02693, E02694]
keywords: [repeated rows, low coordinates, affine fold, unit pad, virtual table]

A whole low-bit contraction is identical for all active copies.
An inactive copy stays constant.
-/
theorem low (r : List F) (v : ℕ → F) (u : F) (k i : ℕ) :
    (∑ j ∈ range (2^r.length), weight r j * (if i<k then v j else u)) =
      if i<k then QuotientReads.bind r v 0 else u := by
  by_cases h : i<k
  · simp [h,dense]
  · simp only [if_neg h,← sum_mul,CutForest.mass,one_mul]

/--
id: F2553
from: [I0370, E02694]
keywords: [step function, binary tree, dyadic boundary, sibling transition]

Replacing adjacent pairs by any function leaves at most
one exceptional address between the two constant pieces.
-/
theorem collapse (g : A → A → B) (k : ℕ) (a b c : A) :
    liftPair g (cut k a b c) =
      cut (k/2) (g a a) (if k%2=0 then g b c else g a b) (g c c) := by
  funext i
  unfold liftPair cut
  rcases lt_trichotomy i (k/2) with h|h|h
  · rw [if_pos (by omega : 2*i < k),if_pos (by omega : 2*i+1 < k),if_pos h]
  · by_cases e : k%2=0
    · rw [if_neg (by omega : ¬2*i < k),if_pos (by omega : 2*i=k),
        if_neg (by omega : ¬2*i+1 < k),if_neg (by omega : 2*i+1≠k),
        if_neg (by omega : ¬i < k/2),if_pos h,if_pos e]
    · rw [if_pos (by omega : 2*i < k),if_neg (by omega : ¬2*i+1 < k),
        if_pos (by omega : 2*i+1=k),if_neg (by omega : ¬i < k/2),if_pos h,if_neg e]
  · rw [if_neg (by omega : ¬2*i < k),if_neg (by omega : 2*i≠k),
      if_neg (by omega : ¬2*i+1 < k),if_neg (by omega : 2*i+1≠k),
      if_neg (by omega : ¬i < k/2),if_neg (by omega : i≠k/2)]

def masses : List F → ℕ → F × F × F
  | [], k => if k=0 then (0,1,0) else (1,0,0)
  | r::rs, k =>
    let (l,m,n) := masses rs (k/2)
    if k%2=0 then (l,(1-r)*m,n+r*m) else (l+(1-r)*m,r*m,n)

/--
id: F2554
from: [I0370, F0784, F1140, F2553, E02694]
keywords: [equality weights, step function, three masses, low bit, cached suffix]

Compute all required masses in one sweep from the high bit.
No division or exception at a Boolean challenge is needed.
-/
theorem eval (r : List F) (k : ℕ) (a b c : F) :
    QuotientReads.bind r (cut k a b c) 0 =
      let (l,m,n) := masses r k
      l*a+m*b+n*c := by
  induction r generalizing k a b c with
  | nil =>
    by_cases h : k=0
    · simp [h,cut,masses,QuotientReads.bind]
    · simp [cut,masses,QuotientReads.bind,h,Nat.pos_of_ne_zero h]
  | cons t r ih =>
    change QuotientReads.bind r (liftPair (mix t) (cut k a b c)) 0 = _
    rw [collapse,ih]
    obtain ⟨l,m,n,e⟩ : ∃ l m n, masses r (k/2) = (l,m,n) :=
      ⟨_,_,_,rfl⟩
    by_cases h : k%2=0 <;> simp [masses,h,e,mix] <;> ring

def mid (k : ℕ) (t a b c : F) := if k%2=0 then mix t b c else mix t a b

/--
id: F2555
from: [I0370, F0732, F2553, F2554, E02694]
keywords: [sumcheck, sibling product, quadratic evaluation, constant pieces, repeat axis]

For any trial point the weighted gate sum uses just three
products of interpolated values. Both inputs share the cut.
-/
theorem gate (r : List F) (k : ℕ) (t a b c d e f : F) :
    QuotientReads.bind r (fun i => liftPair (mix t) (cut k a b c) i *
      liftPair (mix t) (cut k d e f) i) 0 =
      let (l,m,n) := masses r (k/2)
      l*(a*d)+m*(mid k t a b c*mid k t d e f)+n*(c*f) := by
  rw [show (fun i => liftPair (mix t) (cut k a b c) i *
      liftPair (mix t) (cut k d e f) i) = cut (k/2) (a*d)
        (mid k t a b c*mid k t d e f) (c*f) by
          simp_rw [collapse]
          funext i
          unfold cut mid
          split_ifs <;> simp [mix]]
  exact eval ..

end Akita.RepeatBlocks
