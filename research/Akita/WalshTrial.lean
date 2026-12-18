import Akita.ChoiceTrial
import Akita.WalshBuckets

/-! I0717, I0718. Deterministic signed balancing with all adaptive choices counted. -/
namespace Akita.WalshTrial
open Finset WalshDistance EdgeTrial EdgePair MaskSource JointCount TagQuery TagDifference
open RoundTie (P)
open DirectTrial (words)
noncomputable section
variable {F B I A U : Type} {l : ℕ} [Field F] [Fintype I] [Fintype U]

def signs (key : Site I → Cube l) (a : Cube l) := fun p => sign a (key p)
def raw (r : I → Sheet) (m : Bits A U I) (f : A) (u : U) (p : Site I) :=
  spin (m f u p)*h r p
def index (r : I → Sheet) (m : Bits A U I) (key : Site I → Cube l) (f : A) :=
  WalshBuckets.select key (raw r m f)

/--
id: F5431
from: [I0714, I0718, F5385, F5386, F5427, E05152]
keywords: [honest response energy, signed digits, all slots, common output]

All unbalanced slots have exactly the same squared mass.
-/
theorem rawMass (r : I → Sheet) (m : Bits A U I) (f : A) :
    (∑ u, ∑ p, (raw r m f u p)^2)=(Fintype.card U : ℤ)*∑ p, h r p^2 := by
  have sq (b : Bool) : spin b^2=1 := by cases b <;> decide
  simp only [raw,mul_pow,sq,one_mul,sum_const,card_univ,nsmul_eq_mul]

/--
id: F5432
from: [I0714, I0718, F5386, F5427, F5431, E05134, E05152]
keywords: [honest radius, signed total, deterministic balance, row count]

A single bucketed Walsh index works in all slots with this energy budget.
-/
theorem cap (r : I → Sheet) (tr : ∀ i, real (r i)) (m : Bits A U I)
    (key : Site I → Cube l) (w : ℕ) (load : WalshBuckets.loadAt key w)
    (L : ℤ) (pos : 0≤L)
    (budget : (w : ℤ)*(Fintype.card U*((Fintype.card I : ℤ)*67371520))≤(2*L)^2)
    (f : A) (u : U) :
    |total r (signs key (index r m key f)) (m f u)|≤2*L := by
  apply (sq_le_sq₀ (abs_nonneg _) (by positivity : 0≤2*L)).mp
  rw [sq_abs]
  have e := WalshBuckets.simultaneous key w load (raw r m f) u
  rw [rawMass] at e
  apply le_trans _ budget
  have t := mul_le_mul_of_nonneg_left (size r tr).2 (Int.natCast_nonneg (Fintype.card U))
  have z := e.trans (mul_le_mul_of_nonneg_left t (Int.natCast_nonneg w))
  simpa only [total,signs,index,raw,mul_assoc] using z

variable (φ : ZMod P →+* F)

/--
id: F5433
from: [I0716, I0717, I0718, F5416, F5418, F5432, E05135, E05152]
keywords: [complete signed trial, literal addresses, deterministic Walsh index, honest gain]

The selected signs and short answer maps work without a retry for
any support function, with the parity shift fixed before the draw.
-/
theorem perfect (inj : Function.Injective φ) (r : I → Sheet) (tr : ∀ i, real (r i))
    (m : Bits A U I) (key : Site I → Cube l) (w : ℕ) (load : WalshBuckets.loadAt key w)
    (g : ℤ → ℤ → ℤ) (L : ℤ) (onto : AnswerPair.onto g L) (pos : 0≤L)
    (budget : (w : ℤ)*(Fintype.card U*((Fintype.card I : ℤ)*67371520))≤(2*L)^2) :
    ∃ a b : A → U → ℤ, words a b ∧
      ∀ z : Draw F I A U, accept φ r
        (MaskSource.signed (signs key (index r m key z.1.2)) m) (fun _ => shift r)
        (fun x => AffineBatch.form (JointBlend.bend (pair φ r)) x.1)
        (fun x u => g (a x.2 u) (b x.2 u)) z :=
  TagTrial.perfect φ inj r tr (fun f => signs key (index r m key f))
    (fun _ _ => WalshChoose.unit _ _) m g L onto (cap r tr m key w load L pos budget)

/--
id: F5434
from: [I0716, I0717, I0718, F5410, F5417, F5418, F5430, E05135, E05154]
keywords: [adaptive signed trial, one product, response addresses, parity, shared support]

Count every alternative Walsh row, including choices depending on
the row weights. No correct computation of the index is assumed.
-/
theorem count [Fintype B] [DecidableEq B] [Fintype F] [DecidableEq F]
    [DecidableEq I] [DecidableEq U]
    (inj : Function.Injective φ) (r : I → Sheet) (key : Site I → Cube l)
    (t : Site I → Finset B) (d : ℕ) (ht : tags t d) (o : U → ZMod P)
    (g : ℤ → ℤ → ℤ) (K : ℤ) (safe : AnswerPair.safe g K) (lim : (↑(2^d : ℕ) : ℤ)*K≤134217726)
    (cfg : ∀ i, fixed (r i)) (bad : ∃ i, ¬good (r i))
    (c : Early F I (U → Seed B) → Cube l) (k : Early F I (U → Seed B) → F)
    (a b : Early F I (U → Seed B) → U → ℤ) (rangeOk : words a b)
    (z : Finset (Draw F I (U → Seed B) U))
    (ok : ∀ x ∈ z, accept φ r (MaskSource.signed (signs key (c x.1)) (response t)) o k
      (fun y u => g (a y u) (b y u)) x) :
    Suffix.bound ((2^d)^Fintype.card U*Suffix.Q F)
      (max (3*(2^d)^Fintype.card U)
        (2^l*(2^d-1)^Fintype.card U*Suffix.Q F+(2^d)^Fintype.card U)) z := by
  have cost (a : Cube l) := TagPrice.cost r (signs key a)
    (fun _ => WalshChoose.unit _ _) t d ht o K lim
  have result := ChoiceTrial.count φ inj r
    (fun a => MaskSource.signed (signs key a) (response t)) (fun _ => o) K _ _
    cost cfg bad c k _ (fun y u => safe _ _ (rangeOk y u).1 (rangeOk y u).2) z ok
  have len : Fintype.card (Cube l)=2^l := by simp only [Cube,Fintype.card_fun,Fintype.card_bool,Fintype.card_fin]
  rwa [len] at result

end
end Akita.WalshTrial
