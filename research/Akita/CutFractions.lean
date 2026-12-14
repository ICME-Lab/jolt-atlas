import Akita.CutForest
import Akita.ChunkedResidues

/-! I0187. Cut the tree of raw numerator and denominator pairs
before materializing the large low levels of seven lookup groups. -/
namespace Akita.CutFractions
open Finset LowProjection TreeEndpoints RowCheck
open PairedTrees (reduce)
variable {I J F : Type*} [Field F]

def graft (f : I → PairedTrees.Tree J) : PairedTrees.Tree I → PairedTrees.Tree J
  | .leaf i => f i
  | .node l r => .node (graft f l) (graft f r)

/--
id: F1152
from: [I0187]
keywords: [fraction tree, cut, grafting]

Reducing the grafted tree of raw pairs is identical to reducing each cell and then the upper tree.
-/
theorem cells (f : I → PairedTrees.Tree J) (t : PairedTrees.Tree I) (a : J → F × F) :
    reduce a (graft f t) = reduce (fun i => reduce a (f i)) t := by
  induction t with
  | leaf i => rfl
  | node l r il ir => simp only [graft,reduce,il,ir]

/--
id: F1153
from: [I0187]
keywords: [fraction tree, padding, identity element]

The pair with numerator zero and denominator one is a two-sided identity for raw fraction joins.
-/
theorem identityPair (a : F × F) :
    join (0,1) a = a ∧ join a (0,1) = a := by simp [join]

/--
id: F1154
from: [I0187, F1153]
keywords: [fraction tree, padding, identity element]

An entirely empty subtree reduces to exactly the identity pair.
-/
theorem empty (t : PairedTrees.Tree I) :
    reduce (fun _ => ((0:F),1)) t = (0,1) := by
  induction t with
  | leaf i => rfl
  | node l r il ir =>
    rw [reduce,il,ir]
    exact (identityPair _).1

/--
id: F1155
from: [I0187, F0754, F1153, F1154]
keywords: [fraction tree, padding, raw pair]

Joining a parallel empty subtree at the leaves preserves the original raw root.
-/
theorem realAndEmpty (a : I → F × F) (t : PairedTrees.Tree I) :
    reduce (fun i => join (a i) (0,1)) t = reduce a t := by
  rw [PairedTrees.fractionRoot,empty]
  exact (identityPair _).2

/--
id: F1156
from: [I0187]
keywords: [denominator, pole, fraction tree]

Nonzero leaf denominators imply a nonzero denominator at the root.
-/
theorem offPole (t : PairedTrees.Tree I) (a : I → F × F) (off : ∀ i, (a i).2 ≠ 0) :
    (reduce a t).2 ≠ 0 := by
  induction t with
  | leaf i => exact off i
  | node l r il ir => exact mul_ne_zero il ir

def project (s : Finset I) (w : I → F) (x : I → F × F) :=
  (∑ i ∈ s, w i*(x i).1, ∑ i ∈ s, w i*(x i).2)

/--
id: F1157
from: [I0187, F0756]
keywords: [fraction tree, affine interpolation, sumcheck]

Projecting raw numerator and denominator coordinates commutes with an affine endpoint fold.
-/
theorem boundary (s : Finset I) (w : I → F) (a b : I → F × F) (t : F) :
    project s w (fun i => line t (a i) (b i)) =
      line t (project s w a) (project s w b) :=
  PairedTrees.terminal s w a b t

/--
id: F1158
from: [I0187]
keywords: [fraction tree, implicit padding, denominator]

The empty group's projected weight affects only the denominator.
-/
theorem padded (s : Finset I) (w : I → F) (a : I → F × F) (p : F) :
    let q := project s w a
    (q.1+p*(0:F), q.2+p*1) = (q.1,q.2+p) := by simp

/--
id: F1159
from: [I0187]
keywords: [counterexample, fraction tree, interpolation]

Two equal fractions can have different interpolated ratios against the same empty endpoint.
-/
theorem raw :
    let a : ℚ × ℚ := (1,1)
    let b : ℚ × ℚ := (2,2)
    let c : ℚ × ℚ := (0,1)
    a.1/a.2 = b.1/b.2 ∧
      (line (1/2) a c).1/(line (1/2) a c).2 ≠ (line (1/2) b c).1/(line (1/2) b c).2 := by
  norm_num [line,mix]

/--
id: F1160
from: [I0187, F1146]
keywords: [sumcheck, shared challenge, affine error]

Any incorrect local pair endpoint costs at most one root when all interpolated pairs are checked after a fresh draw.
-/
theorem pairRisk [Fintype F] [DecidableEq F] (a b x y : I → F × F) (s : Finset I)
    (bad : ∃ i ∈ s, a i ≠ x i ∨ b i ≠ y i)
    (accepted : Finset F)
    (ok : ∀ t ∈ accepted, ∀ i ∈ s, line t (a i) (b i) = line t (x i) (y i)) :
    Suffix.bound (Suffix.Q F) 1 accepted := by
  obtain ⟨i,hi,h⟩ := bad
  by_cases fst : (a i).1 ≠ (x i).1 ∨ (b i).1 ≠ (y i).1
  · exact CutForest.localRisk (fun j => (a j).1) (fun j => (b j).1)
      (fun j => (x j).1) (fun j => (y j).1) s ⟨i,hi,fst⟩ accepted
      (fun t ht j hj => congrArg Prod.fst (ok t ht j hj))
  have snd : (a i).2 ≠ (x i).2 ∨ (b i).2 ≠ (y i).2 := by
    by_contra ne
    push Not at fst ne
    exact h.elim (fun e => e (Prod.ext fst.1 ne.1)) (fun e => e (Prod.ext fst.2 ne.2))
  exact CutForest.localRisk (fun j => (a j).2) (fun j => (b j).2)
    (fun j => (x j).2) (fun j => (y j).2) s ⟨i,hi,snd⟩ accepted
    (fun t ht j hj => congrArg Prod.snd (ok t ht j hj))

open Fintype
/--
id: F1161
from: [I0187, F0976]
keywords: [fraction tree, multilinear evaluation, conditional soundness]

One incorrect pair component suffices to bound simultaneous cancellation by the dimension divided by the sampling set size.
-/
theorem rootRisk [DecidableEq F] {n : ℕ} (a : Row n → F × F)
    (i : Row n) (bad : a i ≠ (0,0)) (S : Finset F) :
    #{r ∈ piFinset (fun _ : Fin n => S) |
        (∑ j, (a j).1 * eqWeight r j) = 0 ∧ (∑ j, (a j).2 * eqWeight r j) = 0} /
      (#S ^ n : ℚ≥0) ≤ (n : ℚ≥0) / #S := by
  by_cases h : (a i).1 = 0
  · have ne : (a i).2 ≠ 0 := fun z => bad (Prod.ext h z)
    refine le_trans ?_ (MultipleRoots.rootRisk (fun j => (a j).2) i ne S)
    exact div_le_div_of_nonneg_right (Nat.cast_le.mpr (card_le_card
      (fun _ hx => mem_filter.mpr ⟨(mem_filter.mp hx).1,(mem_filter.mp hx).2.2⟩))) (by positivity)
  refine le_trans ?_ (MultipleRoots.rootRisk (fun j => (a j).1) i h S)
  exact div_le_div_of_nonneg_right (Nat.cast_le.mpr (card_le_card
    (fun _ hx => mem_filter.mpr ⟨(mem_filter.mp hx).1,(mem_filter.mp hx).2.1⟩))) (by positivity)

def rounds (k n : ℕ) := ∑ d ∈ Ico k n, (2*d + 3)

/--
id: F1162
from: [I0187, F0989]
keywords: [fraction tree, sumcheck, proof size]

The cost of a consecutive run of fraction rounds is the difference of the squared depths plus twice the depth difference.
-/
theorem depth (k n : ℕ) (h : 1 ≤ k) (hi : k ≤ n) :
    rounds k n + k^2 + 2*k = n^2 + 2*n := by
  have a := (MultipleRoots.length k n h hi).1
  unfold MultipleRoots.joined at a
  have c : rounds k n = (∑ j ∈ Ico k n, (2*j+1)) + 2*(n-k) := by
    unfold rounds
    simp_rw [show ∀ j : ℕ, 2*j+3 = (2*j+1)+2 from fun _ => rfl]
    rw [sum_add_distrib,sum_const,Nat.card_Ico,smul_eq_mul,mul_comm (n-k)]
  omega

/--
id: F1163
from: [I0187, F0760, F1023, F1150, F1162]
keywords: [fraction tree, communication, peak memory, Qwen3-0.6B]

For seven groups the fraction cut saves 44,016 bytes and the combined cuts save 103,584 application bytes at 16 bytes per field element. The stored upper payload omits the levels of lengths 2, 4 and 8, with eight roots computed separately.
-/
theorem size :
    let after := 14 + rounds 3 24 + 28 + 7*rounds 21 25
    7*PairedTrees.wire 2 25 = 4746 ∧ after = 1995 ∧
    16*(4746-after) = 44016 ∧ 16*(4746-after + (CutForest.original-CutForest.cut 5)) = 103584 ∧
    32*(Checkpoint.slots 24 - 14) = 1073741312 ∧
    32*(Checkpoint.slots 24 - 14 + 8) = 1073741568 := by
  have d := depth 3 24 (by decide) (by decide)
  have h := depth 21 25 (by decide) (by decide)
  have w : PairedTrees.wire 2 25 = 678 := PairedTrees.fields 2 24
  have s := Checkpoint.layers 24
  have r := CutForest.costs
  dsimp only
  omega

end Akita.CutFractions
