import Akita.Q4NewLeaf

/-! I0799. Deterministic equations on the 132 transmitted scalars
at the tops of the word and count trees. -/
namespace Akita.Q4Receipt
open Q4Field Q4Words Q4Bags Q4Overflow Q4NewLeaf Q4OneDraw
  TaggedProducts Finset
open scoped Q4Field
noncomputable section

variable (u : Tensor)
def joined (b : Bool) (j : Col) := price u false b j*price u true b j
def tally :=
  (∏ j ∈ below, (joined u false j)^power j)*(price u false false 25)^chunk

variable (s : Source) (x : E × E)
def checked (p : WordPair) :=
  (∀ j ∈ below, joined u true j=x.2^(1114112-s.ones j)*(x.2-1)^(s.ones j)) ∧
  (∀ q (j : Col), Q4Checksums.bound q≤j.val →
    price u q false j*price u q true j=(x.2*(x.2-1))^(2^Q4Ranges.width q)) ∧
  both (p false)*both (p true)=tally u

/--
id: F6323
from: [I0799, F6314, F6319, F6322]
keywords: [upper power, low gates, full word product, root expression]

The reader expression on the 25 ordinary products and the
exceptional list is the exact second word polynomial.
-/
theorem value (h : ∀ q, genuine s x u q) :
    tally u=low s x.1*high s x.1^chunk := by
  unfold tally low
  rw [(last s x u (h false)).1]
  refine congrArg (· * high s x.1^chunk) (prod_congr rfl fun j hj => ?_)
  rw [joined,Q4NewLeaf.ordinary _ _ _ false j hj h]
  rfl

/--
id: F6324
from: [I0799, F5999, F6316, F6320, F6323]
keywords: [conditional receipt, count roots, joint draw, word consistency]

Derive the implication needed for the one-guard proof. No
correctness of the word roots on a bad count table is needed.
-/
theorem restore (d : Layout) (p : WordPair) (c : checked u s x p)
    (a : ∀ q, genuine s x u q)
    (b : Q4Checksums.good s → ∀ i, wordOK d s x p i) :
    receipt s x := by
  refine ⟨⟨fun j hj => ?_,fun q j hj =>
    (reflected s x u q j hj (a q)).mp (c.2.1 q j hj)⟩,fun g => ?_⟩
  · have t := c.1 j hj
    rw [joined,Q4NewLeaf.ordinary s x u true j hj a] at t
    rw [product,Multiset.map_map]
    exact t
  obtain ⟨_,_,q⟩ := c
  have l := b g false
  have r := b g true
  unfold wordOK at l r
  rw [l,r,← Multiset.prod_add,← Multiset.map_add,d.words,value _ _ _ a] at q
  rw [Q4OneDraw.compare,product,bag,Multiset.map_map]
  exact q

/--
id: F6325
from: [I0799, F6311, F6315, F6319, F6320, F6323]
keywords: [honest roots, arbitrary pair, exact counters, wire comparisons]

On good formal data the 132 correctly evaluated roots satisfy
the new reader equations even at exceptional values of either pole.
-/
theorem honest (d : Layout) (p : WordPair) (e : exactCounts s)
    (a : ∀ q, genuine s x u q)
    (b : ∀ i, wordOK d s x p i) : checked u s x p := by
  have h := Q4OneDraw.honest _ e x
  refine ⟨fun j hj => ?_,fun q j hj =>
    (reflected s x u q j hj (a q)).mpr (h.1.2 q j hj),?_⟩
  · have t := h.1.1 j hj
    rw [product,Multiset.map_map] at t
    rw [joined,Q4NewLeaf.ordinary s x u true j hj a]
    exact t
  have l := b false
  have r := b true
  unfold wordOK at l r
  rw [l,r,← Multiset.prod_add,← Multiset.map_add,d.words,value _ _ _ a]
  have q := h.2 e.1
  rw [Q4OneDraw.compare,product,bag,Multiset.map_map] at q
  exact q

end
end Akita.Q4Receipt
