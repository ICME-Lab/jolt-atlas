import Akita.ScoreCast

/-! I0709. The projected equations leave precisely the cell and word
memberships to check separately. The guard value is fixed too. -/
namespace Akita.ScorePacket
open Finset RatioBracket TernaryCell TernaryRow CeilingEnergy CeilingPacket
open CeilingWitness SlantWord ScoreCast
open RoundTie (P)
open SharedDivisor (low)
noncomputable section
variable {I : Type*} [Fintype I] {n : ℕ}
variable (F : Type*) [Field F]

def src (x : I → Row) (d : I → ℤ) (i : I) := scaled F (x i) 1 (d i)
def hi (z : I → Row) (i : I) (j : Fin 1024) := (current (z i) j:F)
def lo (z : I → Row) (d : I → ℤ) (i : I) := scaled F (prior (z i)) (d i-1) (d i)
def goalHi (d s v : I → ℤ) (i : I) := target F 8192 (d i) (d i) (-first (s i) (v i))
def goalLo (d s w : I → ℤ) (i : I) := target F 8192 (d i-1) (d i) (second (s i) (w i)+1)

def data (x z : I → Row) (d t s v w : I → ℤ) (q : ℤ) :=
  MirrorScore.exactData (src F x d) (hi F z) (lo F z d) (goalHi F d s v) (goalLo F d s w)
    (pooled F t q)

def ranges (x z u : I → Row) (d c r s v w : I → ℤ) (q : ℤ) :=
  (∀ i j, visible (x i j) (z i j) (u i j) (d i) (c i) (r i)) ∧
  (∀ i, word (s i) ∧ word (v i) ∧ word (w i)) ∧ low U q

def test (a : I → RowCheck.Row n) (x z : I → Row) (d t s v w : I → ℤ) (q : ℤ) :=
  MirrorScore.charge a (src F x d) (hi F z) (lo F z d) (goalHi F d s v) (goalLo F d s w)
    (pooled F t q)

variable [CharP F P]

omit [Fintype I] in
/--
id: F5216
from: [I0705, I0706, I0708, I0709, F5190, F5213, F5214, E05050]
keywords: [upper slack, lower slack, adjacent trials, affine targets]

The concrete rescalings give exactly the two original comparisons.
-/
theorem pair (x z : I → Row) (d t s v w : I → ℤ) (i : I) (band : admissible (t i) (d i)) :
    (MirrorScore.gain (src F x d i) (hi F z i)=goalHi F d s v i ∧
      MirrorScore.gain (src F x d i) (lo F z d i)=goalLo F d s w i) ↔
    (front (x i) (z i) (d i) : ZMod P)=(first (s i) (v i) : ZMod P) ∧
    (back (x i) (z i) (d i) : ZMod P)=(second (s i) (w i) : ZMod P) := by
  have l := band.2.2.1
  have u := band.2.2.2.1
  have h := nz F (d i) (by omega) (by unfold P; omega)
  have k := nz F (d i-1) (by omega) (by unfold P; omega)
  have v1 : scaled F (current (z i)) (d i) (d i)=hi F z i := by
    funext j
    simp [scaled,hi,div_self h]
  rw [← v1,src,goalHi,trial F _ _ _ _ _ _ h h,lo,goalLo,trial F _ _ _ _ _ _ k h]
  simp only [front,back,Int.cast_neg,Int.cast_sub,Int.cast_one,Int.cast_add,
    neg_eq_iff_eq_neg,sub_eq_iff_eq_add]

/--
id: F5217
from: [I0706, I0708, I0709, F5165, F5191, F5215, F5216, E05050]
keywords: [fixed guard, field packet, separate ranges, exact data equivalence]

An accepting original packet supplies a fixed guard target and conversely.
-/
theorem equivalence (x z u : I → Row) (d t c r s v w : I → ℤ)
    (band : ∀ i, admissible (t i) (d i)) :
    JointPacket.check x z u d t c r s v w ↔
      ∃ q, ranges x z u d c r s v w q ∧ data F x z d t s v w q := by
  constructor
  · rintro ⟨vis,b,⟨q,small,guard⟩⟩
    exact ⟨q,⟨vis,fun i => ⟨(b i).1,(b i).2.1,(b i).2.2.1⟩,small⟩,
      fun i => (pair F x z d t s v w i (band i)).mpr (b i).2.2.2,
      (ScoreCast.group F t (fun i => current (z i)) q).mpr guard⟩
  · rintro ⟨q,⟨vis,b,small⟩,ok,guard⟩
    exact ⟨vis,fun i => ⟨(b i).1,(b i).2.1,(b i).2.2,
      (pair F x z d t s v w i (band i)).mp (ok i)⟩,
      q,small,(ScoreCast.group F t (fun i => current (z i)) q).mp guard⟩

end
end Akita.ScorePacket
