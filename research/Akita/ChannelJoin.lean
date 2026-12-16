import Akita.BlockFilter
import Akita.EntryPrices

/-! I0507. Join an arbitrary short response after common channel rounds. -/
namespace Akita.ChannelJoin
open Finset RowCheck Suffix BlockFilter
noncomputable section
variable {F I U A : Type} [Field F] {p d : ℕ}

/--
id: F3421
from: [I0507, F0431, F1487, F3407, E03572, E03573]
keywords: [low point, channel folding, disjoint projection, transposed weight]

The application needs only one new weight on each remaining row.
-/
theorem channel [Fintype I] [Fintype U]
    (φ : ZMod p →+* F) (R : I → Row d → ZMod p) (C : I → A → U → ℤ)
    (f : I → A) (r : Fin d → F) (w : U → F) :
    (∑ u, w u * EntryPrices.project (fun j => φ (block R C f u j)) r) =
      ∑ i, (∑ u, w u * φ (C i (f i) u)) *
        EntryPrices.project (fun j => φ (R i j)) r := by
  simpa only [EntryPrices.project,BlockFilter.read,mul_comm] using
    BlockFilter.transpose φ R C f (eqWeight r) w

/--
id: F3422
from: [I0507, F0630, F0803, F3421, E03573]
keywords: [known correction, folded row, time direction, signed source]

Subtract a public correction from the folded wire or from its target.
-/
theorem high [Fintype I] (u : I → F) (x h : I → Row d → F) (r : Fin d → F) :
    (∑ i, u i * EntryPrices.project (x i-h i) r) =
      (∑ i, u i * EntryPrices.project (x i) r) -
      ∑ i, u i * EntryPrices.project (h i) r := by
  simp only [EntryPrices.project,Pi.sub_apply,sub_mul,mul_sub,sum_sub_distrib]

variable [Fintype U] [DecidableEq U] [Fintype F] [DecidableEq F]

/--
id: F3423
from: [I0507, F0534, F0945, F1487, F2662, E03572, E03573, E03581]
keywords: [conditional soundness, adaptive offset, common channel challenge, affine merge]

An existing discrepancy may depend arbitrarily on the channel point.
It must be fixed before the new slot mask.
-/
theorem collision (E : U → Row d → F) (u : U) (j : Row d) (nz : E u j ≠ 0)
    (old : (Fin d → F) → F) (s : Finset ((Fin d → F) × (U → F)))
    (pass : ∀ z ∈ s, old z.1 + (∑ t, z.2 t * EntryPrices.project (E t) z.1) = 0) :
    bound (Q F) (d+1) s := by
  let lost := univ.filter fun r : Fin d → F => EntryPrices.project (E u) r=0
  apply Suffix.join s lost
  · exact EntryPrices.oneBlock (E u) j nz (Equiv.refl _) lost
      (fun _ h => (mem_filter.mp h).2)
  intro r h
  have ok : EntryPrices.project (E u) r ≠ 0 := fun e =>
    h (mem_filter.mpr ⟨mem_univ _,e⟩)
  apply Reciprocals.affine (old r) (fun t => EntryPrices.project (E t) r) u ok
  intro w hw
  exact pass (r,w) (mem_filter.mp hw).2

/--
id: F3424
from: [I0507, F0534, F3406, F3408, F3423, E03572, E03573, E03581]
keywords: [arbitrary source, conditional projection, affine offset, Akita, adaptive support]

One bad base entry costs at most 1/M+(d+1)/Q for the delayed channel
check. The response depends on the entire support family, before r.
-/
theorem risk [Fintype I] [DecidableEq I] [Fintype A] [DecidableEq A]
    (φ : ZMod p →+* F) (inj : Function.Injective φ)
    (R : I → Row d → ZMod p) (C : I → A → U → ℤ) (K : ℤ) (dc : distinct C)
    (i : I) (j : Row d) (bad : ¬ShortRectangle.near (2*K) (R i j))
    (ans : (I → A) → U → Row d → ℤ) (short : ∀ f u t, |ans f u t| ≤ K)
    (old : (I → A) → (Fin d → F) → F)
    (s : Finset ((I → A) × ((Fin d → F) × (U → F))))
    (pass : ∀ z ∈ s, old z.1 z.2.1 + (∑ u, z.2.2 u * EntryPrices.project
      (fun t => φ (ans z.1 u t) - φ (block R C z.1 u t)) z.2.1) = 0) :
    bound (Fintype.card A * Q F) (Q F + (d+1)*Fintype.card A) s := by
  classical
  let B := univ.filter (fits R C K)
  apply Suffix.join s B
  · have h := BlockFilter.count R C K dc i j bad B (fun _ hf => (mem_filter.mp hf).2)
    unfold bound
    rw [← mul_assoc, mul_comm (Q F)]
    exact Nat.mul_le_mul_right _ h
  intro f hf
  let D := fun u t => φ (ans f u t) - φ (block R C f u t)
  have ne : ∃ u t, D u t ≠ 0 := by
    by_contra! e
    apply hf
    exact mem_filter.mpr ⟨mem_univ _,ans f,short f,
      fun u t => inj (sub_eq_zero.mp (e u t))⟩
  obtain ⟨u,t,h⟩ := ne
  have low := collision D u t h (old f) (sectionAt s f)
    (fun w hw => pass (f,w) (mem_filter.mp hw).2)
  unfold bound at low ⊢
  calc
    _ = (sectionAt s f).card * Q F * Fintype.card A := by ring
    _ ≤ _ := Nat.mul_le_mul_right _ low
    _ = _ := by ring

omit [DecidableEq U] [Fintype F] [DecidableEq F] in
/--
id: F3425
from: [I0507, F1487, F3423, E03572, E03573]
keywords: [late claim, unchanged discrepancy, true response, sumcheck join]

An exact response never cancels any prior error, even at a degenerate point.
-/
theorem same (E : U → Row d → F) (e : ∀ t j, E t j = 0) (old : F)
    (r : Fin d → F) (w : U → F) :
    old + (∑ t, w t * EntryPrices.project (E t) r) = old := by
  simp [EntryPrices.project,e]

end
end Akita.ChannelJoin
