import Akita.BinaryCost

/-! I0714, I0716. Two local residuals and a fixed batch of bit tests. -/
namespace Akita.DirectTrial
open Finset EdgeTrial EdgePair MaskSource BinaryCost JointCount ReplyAddress
open SharedDivisor (low)
open RoundTie (P)
noncomputable section
variable {F I U : Type} [Field F] [Fintype I] [Fintype U] (φ : ZMod P →+* F)

def words {T : Type} (a b : T → U → ℤ) :=
  ∀ x u, low 16384 (a x u) ∧ low 16384 (b x u)
def mask (s : Site I → ℤ) : Masks (Support U I) U I := MaskSource.signed s pattern

/--
id: F5393
from: [I0714, I0715, I0716, F5371, F5372, F5375, F5384, F5392, E05139]
keywords: [complete binary trial, one set of words, fixed shift, no retry]

The honest two-address response depends only on the bits. The
curvature depends only on the row weights. No retry is required.
-/
theorem perfect (inj : Function.Injective φ) (r : I → Sheet) (tr : ∀ i, real (r i))
    (n : Fintype.card I≤511) (s : Site I → ℤ) (hs : unit s) :
    ∃ a b : Support U I → U → ℤ, words a b ∧
      ∀ z : Draw F I (Support U I) U, accept φ r (mask s) (fun _ => shift r)
        (fun x => AffineBatch.form (JointBlend.bend (pair φ r)) x.1)
        (fun x u => direct (a x.2 u) (b x.2 u)) z := by
  choose a b p using fun (f : Support U I) u => BinaryCost.complete r tr n s hs pattern f u
  refine ⟨a,b,fun f u => ⟨(p f u).1,(p f u).2.1⟩,fun z => ?_⟩
  have t (i : I) := (EdgePair.zero φ inj r i).mpr (tr i).2.2
  have e : JointBlend.read (pair φ r).h (liftMask φ (mask s z.1.2))=
      packet φ (fun _ => shift r) (fun u => direct (a z.1.2 u) (b z.1.2 u)) :=
    funext fun u => sub_eq_zero.mp ((reply φ inj r (mask s z.1.2) (fun _ => shift r)
      (fun t => direct (a z.1.2 t) (b z.1.2 t)) u).mpr (p z.1.2 u).2.2)
  unfold accept
  rw [← e]
  exact JointBlend.honest (pair φ r) (liftMask φ (mask s z.1.2)) z.1.1 z.2.1 z.2.2
    (funext fun i => (t i).1) (funext fun i => (t i).2)

/--
id: F5394
from: [I0714, I0715, I0716, F5378, F5380, F5391, E05129, E05139]
keywords: [binary count, actual response ranges, implicit current, adaptive first message]

A single bad normalized row or retention condition suffices.
The supplied offsets may be arbitrary fixed base-field elements.
-/
theorem count [Fintype F] [DecidableEq F] [DecidableEq I] [DecidableEq U]
    (inj : Function.Injective φ) (r : I → Sheet) (s : Site I → ℤ) (hs : unit s)
    (o : U → ZMod P) (cfg : ∀ i, fixed (r i)) (bad : ∃ i, ¬good (r i))
    (k : Early F I (Support U I) → F)
    (a b : Early F I (Support U I) → U → ℤ) (rangeOk : words a b)
    (z : Finset (Draw F I (Support U I) U))
    (ok : ∀ x ∈ z, accept φ r (mask s) o k (fun y u => direct (a y u) (b y u)) x) :
    Suffix.bound (2^Fintype.card U*Suffix.Q F)
      (max (3*2^Fintype.card U) (Suffix.Q F+2^Fintype.card U)) z := by
  have bnd (y : Early F I (Support U I)) (u : U) :=
    (ReplyAddress.safe _ _ (rangeOk y u).1 (rangeOk y u).2).1
  simpa only [one_mul] using EdgeTrial.count φ inj r (mask s) o K _ _
    (BinaryCost.cost r s hs o K (by decide)) cfg bad k _ bnd z ok

end
end Akita.DirectTrial
