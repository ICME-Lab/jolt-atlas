import Akita.ConstantSuffix
import Akita.EndpointRisk
import Akita.WeightedDevice

/-! I0765. Preserve the actual two child claims through the seam.
Only the last interpolation needs a shared low address. -/
namespace Akita.PairedForest
open Finset QuotientReads TreeEndpoints Polynomial WeightedDevice EndpointRisk Suffix
variable {F I : Type*} [Field F] {n : ℕ}

/--
id: F5680
from: [I0765, F0784, F0920, F2559, F3078, E05406]
keywords: [scalar seam, constant padding, column, upper product, equality weight]

The upper evaluation of either sibling is the weighted sum of
the local evaluations with a single correction for missing groups.
No restriction on equality weights or on the low point is required.
-/
theorem seam (lo hi : List F) (k : ℕ) (v : ℕ → ℕ → F) (fit : k ≤ 2^hi.length) :
    (∑ j ∈ range (2^hi.length), ∑ i ∈ range (2^lo.length),
      weight (lo++hi) (2^lo.length*j+i) * (if j<k then v j i else 1)) =
    CutForest.joined (range k) (weight hi) (fun j => QuotientReads.bind lo (v j) 0) := by
  rw [ConstantSuffix.dense lo hi k 1 v fit,AlignedRuns.leftMass _ _ fit,mul_one]
  have h (j : ℕ) :
      (∑ i ∈ range (2^lo.length), weight (lo++hi) (2^lo.length*j+i)*v j i) =
      weight hi j * QuotientReads.bind lo (v j) 0 := by
    rw [QuotientReads.dense,mul_sum]
    refine sum_congr rfl fun i hi' => ?_
    rw [PackedForest.factorWeight _ _ _ _ (mem_range.mp hi'),mul_zero,zero_add]
    ring
  simp only [h,CutForest.joined,mul_sub,mul_one,sum_sub_distrib]
  ring

/--
id: F5681
from: [I0765, F5680, F1145, E05405]
keywords: [joint discrepancy, scalar seam, inherited endpoints, missing group]

A false upper sibling surviving both component checks forces a
specific group to have a false pair before local descent.
-/
theorem localPair (s : Finset I) (w a b x y : I → F) (l r : F)
    (hl : l = CutForest.joined s w x) (hr : r = CutForest.joined s w y)
    (bad : l ≠ CutForest.joined s w a ∨ r ≠ CutForest.joined s w b) :
    ∃ i ∈ s, x i ≠ a i ∨ y i ≠ b i := by
  by_contra! all
  apply bad.elim
  · intro h
    apply h
    rw [hl]
    exact congrArg (fun t : F => 1+t) (sum_congr rfl fun i hi => by rw [(all i hi).1])
  · intro h
    apply h
    rw [hr]
    exact congrArg (fun t : F => 1+t) (sum_congr rfl fun i hi => by rw [(all i hi).2])

/--
id: F5682
from: [I0765, F4369, F5681, E05405]
keywords: [common challenge, inherited endpoints, simultaneous repair, quadratic]

A fixed false component suffices for all the separately checked
curvatures sharing the first fresh draw.
-/
theorem sharedFirst [DecidableEq F] (s : Finset I) (l r z : I → F) (p : I → F[X])
    (hp : ∀ i ∈ s, (p i).natDegree ≤ 2)
    (bad : ∃ i ∈ s, l i ≠ (p i).eval 0 ∨ r i ≠ (p i).eval 1)
    (accept : Finset F)
    (ok : ∀ t ∈ accept, ∀ i ∈ s, quad t (l i) (r i) (z i) = (p i).eval t) :
    accept.card ≤ 2 := by
  obtain ⟨i,hi,h | h⟩ := bad
  · exact falseFirst 0 (l i) (r i) (z i) (p i) (hp i hi) (by simpa using h)
      accept fun t ht => ok t ht i hi
  · exact falseFirst 1 (l i) (r i) (z i) (p i) (hp i hi) (by simpa using h)
      accept fun t ht => ok t ht i hi

/--
id: F5683
from: [I0765, F4365, F4368, E05405]
keywords: [projective scale, simultaneous repair, common challenge, weighted sumcheck]

At any later simultaneous round the two weights and the two
nonzero scales may differ. The charge still uses one false update.
-/
theorem sharedStep [DecidableEq F] (s : Finset I) (x b a u z : I → F) (p : I → F[X])
    (hb : ∀ i ∈ s, b i ≠ 0) (hp : ∀ i ∈ s, (p i).natDegree ≤ 2)
    (bad : ∃ i ∈ s, a i ≠ (1-x i)*(p i).eval 0+x i*(p i).eval 1)
    (accept : Finset F)
    (ok : ∀ t ∈ accept, ∀ i ∈ s,
      top (x i) (b i*a i) (b i) (u i) (z i) t = step (x i)*b i*(p i).eval t) :
    accept.card ≤ 2 := by
  obtain ⟨i,hi,h⟩ := bad
  exact falseStep (x i) (b i) (a i) (u i) (z i) (hb i hi) (p i) (hp i hi) h
    accept fun t ht => ok t ht i hi

def idle (F : Type*) [Field F] : (d : ℕ) → Tail F d
  | 0 => .done
  | j+1 => .step 0 0 0 (fun _ => idle F j)

/--
id: F5684
from: [I0765, F1220, F1224, E05406]
keywords: [idle rounds, unequal depths, shared tape, inherited discrepancy]

A finished branch can carry its discrepancy unchanged while
the other branch consumes more coins.
-/
theorem wait (z : F) (r : V F n) : run (idle F n) z r = z := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [idle,run,WeightedRound.update,mul_zero,add_zero]
    exact ih _

/--
id: F5685
from: [I0765, F1226, F5681, F5684, E05406]
keywords: [shared tape, inherited pair, unequal depths, adaptive updates, local error]

With a jointly fixed bad pair before the first common coin,
all branches reaching zero on one tape of n+1 draws costs at
most 2(n+1) field units. Each tail can depend on the observed
prefix of this tape. Idle updates can fill the shorter branch.
-/
theorem tape [Fintype F] [DecidableEq F] (s : Finset I) (a b k : I → F)
    (next : I → F → Tail F n) (wrong : ∃ i ∈ s, a i ≠ 0 ∨ b i ≠ 0)
    (accept : Finset (V F (n+1)))
    (ok : ∀ t ∈ accept, ∀ i ∈ s, follow (a i) (b i) (k i) (next i) t = 0) :
    bound (Q F) ((n+1)*2) accept := by
  obtain ⟨i,hi,h⟩ := wrong
  exact EndpointRisk.scalar _ _ (k i) (next i) h accept fun t ht => ok t ht i hi

/--
id: F5686
from: [I0765, F1149, E05400, E05401]
keywords: [local fields, shared upper tree, scalar product, communication]

Count two group roots, both seam pairs and the two lower walks.
The square retains k transitions and the column retains one.
-/
theorem localSize (d c k : ℕ) (hd : k < d) (hc : 2 ≤ c) :
    2 + CutForest.suffixFields (d-k) d + CutForest.suffixFields (c-1) c =
    5 + k*(2*d-k) + 2*c := by
  have a := CutForest.tailSize d (d-k) (by omega) (by omega)
  have b := CutForest.tailSize c (c-1) (by omega) (by omega)
  have u : (d-k)^2 + k*(2*d-k) = d^2 := by
    obtain ⟨i,rfl⟩ := Nat.exists_eq_add_of_le hd.le
    rw [Nat.add_sub_cancel_left,show 2*(k+i)-k=k+2*i by omega]
    ring
  have v : (c-1)^2 + 2*c = c^2+1 := by
    obtain ⟨i,rfl⟩ := Nat.exists_eq_add_of_le (show 1 ≤ c by omega)
    rw [Nat.add_sub_cancel_left]
    ring
  omega

/--
id: F5687
from: [I0765, F1149, F5686, E05401]
keywords: [upper cost, paired forest, independent cut, column parent]

The upper walk starts with k address bits in each tree. This
formula excludes the actual roots charged in localSize.
-/
theorem upperSize (d c k : ℕ) (hk : 0 < k) (hd : k < d) :
    (∑ j ∈ Ico k d, (2*j+1)) + (∑ j ∈ Ico k (c-1+k), (2*j+1)) + 2*k^2 =
      d^2 + (c-1+k)^2 := by
  have a := CutForest.tailSize d k hk hd.le
  have b := CutForest.tailSize (c-1+k) k hk (by omega)
  unfold CutForest.suffixFields at a b
  omega

end Akita.PairedForest
