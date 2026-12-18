import Akita.AnswerPair

/-! I0717, I0718. Put compressed and adaptively balanced masks in the same product. -/
namespace Akita.TagTrial
open Finset EdgeTrial EdgePair MaskSource JointCount TagQuery TagDifference
open RoundTie (P)
open DirectTrial (words)
noncomputable section
variable {F B I A U : Type} [Field F] [Fintype I] (φ : ZMod P →+* F)

def chosen (s : A → Site I → ℤ) (m : Bits A U I) : Masks A U I :=
  fun f => MaskSource.signed (s f) m f

/--
id: F5415
from: [I0714, I0717, I0718, F5385, F5386, F5392, E05132, E05147]
keywords: [absolute mass, fixed signs, short projection, honest radius]

The absolute-mass bound applies to every signed bit pattern.
-/
theorem mass (r : I → Sheet) (tr : ∀ i, real (r i)) (s : Site I → ℤ)
    (hs : unit s) (b : Site I → Bool) :
    |total r s b|≤(Fintype.card I : ℤ)*262656 := by
  unfold total
  apply (abs_sum_le_sum_abs _ _).trans
  unfold MaskSource.unit at hs
  simp only [abs_mul,hs,(MaskSource.signs _).1,one_mul]
  exact (size r tr).1

variable [Fintype U]

/--
id: F5416
from: [I0716, I0717, I0718, F5377, F5388, F5393, F5411, F5412, F5414, E05147]
keywords: [one-product completeness, support-dependent signs, honest encoding, offset]

Any honest signing that bounds all totals gives a pair of raw
addresses for each slot. These words can ignore the row weights.
-/
theorem perfect (inj : Function.Injective φ) (r : I → Sheet) (tr : ∀ i, real (r i))
    (s : A → Site I → ℤ) (hs : ∀ f, unit (s f)) (m : Bits A U I)
    (g : ℤ → ℤ → ℤ) (L : ℤ) (onto : AnswerPair.onto g L)
    (cap : ∀ f u, |total r (s f) (m f u)|≤2*L) :
    ∃ a b : A → U → ℤ, words a b ∧
      ∀ z : Draw F I A U, accept φ r (chosen s m) (fun _ => shift r)
        (fun x => AffineBatch.form (JointBlend.bend (pair φ r)) x.1)
        (fun x u => g (a x.2 u) (b x.2 u)) z := by
  have fit : ∀ f, fits r (chosen s m) (fun _ => shift r) L f :=
    fun f u => witness r tr (s f) (hs f) m L f u (cap f u)
  obtain ⟨y,bnd,ok⟩ := EdgeTrial.perfect φ inj r _ _ L (fun i => (tr i).2.2) fit
  choose a b h using fun f u => onto (y f u) (bnd f u)
  refine ⟨a,b,fun f u => ⟨(h f u).1,(h f u).2.1⟩,?_⟩
  have ident : (fun (x : Early F I A) u => g (a x.2 u) (b x.2 u))=fun x => y x.2 := by
    funext x u
    exact (h x.2 u).2.2
  rw [ident]
  exact ok

/--
id: F5417
from: [I0716, I0717, F5378, F5394, F5410, F5411, F5412, F5413, E05146]
keywords: [fixed signs, key count, one product, compressed masks, two addresses]

For a fixed choice of signs this is the complete conditional
count on the shifted comparison and retention test.
-/
theorem count [Fintype B] [DecidableEq B] [Fintype F] [DecidableEq F]
    [DecidableEq I] [DecidableEq U]
    (inj : Function.Injective φ) (r : I → Sheet) (s : Site I → ℤ) (hs : unit s)
    (t : Site I → Finset B) (d : ℕ) (ht : tags t d) (o : U → ZMod P)
    (g : ℤ → ℤ → ℤ) (K : ℤ) (safe : AnswerPair.safe g K) (lim : (↑(2^d : ℕ) : ℤ)*K≤134217726)
    (cfg : ∀ i, fixed (r i)) (bad : ∃ i, ¬good (r i))
    (k : Early F I (U → Seed B) → F)
    (a b : Early F I (U → Seed B) → U → ℤ) (rangeOk : words a b)
    (z : Finset (Draw F I (U → Seed B) U))
    (ok : ∀ x ∈ z, accept φ r (MaskSource.signed s (response t)) o k
      (fun y u => g (a y u) (b y u)) x) :
    Suffix.bound ((2^d)^Fintype.card U*Suffix.Q F)
      (max (3*(2^d)^Fintype.card U) ((2^d-1)^Fintype.card U*Suffix.Q F+(2^d)^Fintype.card U)) z :=
  EdgeTrial.count φ inj r _ o K _ _ (TagPrice.cost r s hs t d ht o K lim) cfg bad k _
    (fun y u => safe _ _ (rangeOk y u).1 (rangeOk y u).2) z ok

end
end Akita.TagTrial
