import Akita.TagQuery

/-! I0717. Count accepted word-sized answers on a common key set. -/
namespace Akita.TagPrice
open Finset TagQuery TagDifference EdgePair MaskSource EdgeTrial ShortRectangle
open RoundTie (P)
noncomputable section
variable {B I U : Type} [Fintype B] [DecidableEq B] [Fintype I] [DecidableEq I]

/--
id: F5409
from: [I0717, F5397, F5399, F5408, E05141, E05145]
keywords: [short extraction, shared seed, site cost, signed integer combination]

One coordinate lacking a representative forces at least one failure
per target cube, independently of all other output values.
-/
theorem single (r : I → Sheet) (s : Site I → ℤ) (hs : unit s) (t : Site I → Finset B)
    (d : ℕ) (ht : tags t d) (o : ZMod P) (K : ℤ) (lim : (↑(2^d : ℕ) : ℤ)*K≤134217726)
    (p : Site I) (bad : ¬near 134217726 (out (r p.1) p.2))
    (z : Finset (Seed B)) (ok : ∀ x ∈ z, near K (query r s t o x)) :
    Suffix.bound (2^d) (2^d-1) z := by
  have len : (t p).powerset.card=2^d := by rw [card_powerset,ht.2.1]
  have nb : ¬near ((t p).powerset.card*K) (out (r p.1) p.2) := by
    rw [len]
    rintro ⟨a,b,e⟩
    exact bad ⟨a,b.trans lim,e⟩
  rw [← len]
  apply LocalExtraction.recover (t p).powerset TagDifference.flip (query r s t o)
    weight _ K (fun w _ => TagDifference.one w) _ nb z ok
  intro x
  exact ⟨_,by rw [abs_mul,TagDifference.one,hs,one_mul],isolate r s t d ht o x p⟩

/--
id: F5410
from: [I0714, I0716, I0717, F5391, F5398, F5407, F5409, E05141, E05142]
keywords: [tag products, arbitrary offsets, support price, independent keys]

For d-element tags the exceptional fraction is at most
((2^d-1)/2^d)^b for b independent slots.
-/
theorem cost [Fintype U] [DecidableEq U] (r : I → Sheet) (s : Site I → ℤ) (hs : unit s)
    (t : Site I → Finset B) (d : ℕ) (ht : tags t d) (o : U → ZMod P)
    (K : ℤ) (lim : (↑(2^d : ℕ) : ℤ)*K≤134217726) :
    price r (MaskSource.signed s (response t)) o K
      ((2^d)^Fintype.card U) ((2^d-1)^Fintype.card U) := by
  classical
  intro i j bad z pass
  let b := fun u => univ.filter fun x => near K (query r s t (o u) x)
  apply LocalExtraction.amplify b
  · intro u
    exact single r s hs t d ht (o u) K lim (i,j) bad (b u) (fun _ h => (mem_filter.mp h).2)
  · intro f hf u
    exact mem_filter.mpr ⟨mem_univ _,by rw [same]; exact pass f hf u⟩

end
end Akita.TagPrice
