import Akita.WideLow
import Akita.MergedWords

/-! I0654. Reconstruct a wide upper coordinate with one marked query.
The physical words occur only through their affine combination. -/
namespace Akita.UpperBank
open SharedDivisor WideLow WideDirection Finset

abbrev W : ℤ := 2^20
def mark (x : Z) := ∃ t : ℤ, low W t ∧ (t:Z)=x
def accept (a c : ℤ) (R u e : Z) :=
  let v := u+(B:Z)*e
  let l := R-((a*c:ℤ):Z)*v
  mark v ∧ mark l ∧ mark (l+((W-width a c:ℤ):Z))

/--
id: F4484
from: [I0654]
keywords: [wide band, shift order, full alphabet, upper bank]

Each high band splits with a full high alphabet while the stride
still fits the wide low. The honest high part needs four bits.
-/
theorem band (k : ℕ) (h : 20 ≤ k ∧ k ≤ 24) :
    let a : ℤ := 2^(k-20)
    1 ≤ a ∧ B*a*16=2^k ∧ a*B ≤ W ∧ B*16=W := by
  obtain ⟨hl,hu⟩ := h
  interval_cases k <;> decide

/--
id: F4485
from: [I0654, F4442]
keywords: [honest words, complement, completeness, biased residual]

An integer in the interval supplies two short physical slots and all
three marks at the specified residue. Only the honest direction uses
these bounds on the individual slots.
-/
theorem honest (a c R : ℤ) (pos : 1 ≤ a) (room : a*B ≤ W)
    (step : 1 ≤ c ∧ c ≤ B) (inside : low (denom a 16 c) R) :
    ∃ u e : ℤ, low B u ∧ low 16 e ∧ accept a c R u e := by
  obtain ⟨u,e,hu,he,hl,hr⟩ :=
    (WideLow.image a 16 c W R pos (by decide) step room).mpr inside
  have hv : low W (u+B*e) := by unfold low B W at *; omega
  refine ⟨u,e,hu,he,⟨_,hv,?_⟩,⟨_,hl,?_⟩,⟨_,hr,?_⟩⟩ <;> push_cast <;> ring

/--
id: F4486
from: [I0654, F4440, F4445]
keywords: [virtual linear combination, marked ranges, integer reconstruction, noncanonical digits]

Recover a valid integer test with the same field residual from
arbitrary physical inputs. Canonicalize the combination only after
the lookup. Equality of each slot with its canonical digit is unused.
-/
theorem reconstruct (a c : ℤ) (R u e : Z) (pos : 1 ≤ a) (room : a*B ≤ W)
    (step : 1 ≤ c ∧ c ≤ B) (h : accept a c R u e) :
    ∃ r : ℤ, (r:Z)=R ∧ test a 16 c W r := by
  obtain ⟨⟨v,hv,ev⟩,⟨l,hl,el⟩,⟨t,ht,et⟩⟩ := h
  obtain ⟨ac,fit,le,_⟩ := geometry a 16 c W pos step room
  have eq : (t:Z) = ((l+W-width a c:ℤ):Z) := by
    rw [et,show l+W-width a c=l+(W-width a c) by ring,Int.cast_add,el]
  have right := (WideLow.lift W _ _ _ (by decide) ⟨by omega,le⟩ hl ht eq).2
  refine ⟨a*c*v+l,?_,v%B,v/B,?_,?_,?_⟩
  · rw [Int.cast_add,Int.cast_mul,ev,el]
    ring
  · unfold low B
    omega
  · unfold low W B at *
    omega
  · rw [Int.emod_add_mul_ediv,add_sub_cancel_left,← right]
    exact ⟨hl,ht⟩

/--
id: F4487
from: [I0654, F4444, F4486]
keywords: [local direction, modular source, soundness, virtual remainder, exact rounding]

The recovered input is a short representative of the given field
coordinate even before the chronological lift of the prior update.
-/
theorem source (p : RegisteredRow.Point) (a h : ℤ) (X u e : Z)
    (pos : 1 ≤ a) (room : a*B ≤ W) (prod : p.m=B*a*16)
    (step : 1 ≤ p.c ∧ p.c ≤ B) (short : |h| ≤ 98304)
    (ok : accept a p.c (X-((p.d*h-p.d/2:ℤ):Z)) u e) :
    ∃ x : ℤ, (x:Z)=X ∧ |x| < 2^57 ∧ |x| ≤ 2^62 ∧ RadiusCrossing.rn x p.d=h := by
  obtain ⟨r,eq,valid⟩ := reconstruct a p.c _ u e pos room step ok
  refine ⟨_,?_,WideLow.candidate p a 16 W h r pos (by decide) room prod step short valid⟩
  rw [show p.d*h+r-p.d/2=p.d*h-p.d/2+r by ring,Int.cast_add,eq]
  ring

/--
id: F4488
from: [I0654, F4269, F4320]
keywords: [marked count, 4B, vocabulary, upper bank, multiplicity]

Budget one wide vocabulary occurrence per padded score, two per
intermediate direction coordinate and three per bank coordinate.
The indicated counts exclude all ordinary and unrelated ranges.
-/
theorem counts {I : Type*} (s : Finset I) (m : I → ℕ) (n mid bank : ℕ)
    (shape : n ≤ 1024) (rows : mid+bank ≤ 73*n)
    (total : ∑ i ∈ s, m i = 152064*n+2560*(2*mid+3*bank)) :
    (∑ i ∈ s, m i) ≤ 729808896 ∧ (∑ i ∈ s, m i) < 2^30 ∧
      (∑ i ∈ s, m i/2^24) ≤ 43 ∧
      (bank ≤ 204 → bank*2560 ≤ 512*1024 ∧ (∑ i ∈ s, m i) < 2^29+2^24) := by
  have q := (CountPlanes.splitMass s m (2^24) (by decide)).1
  omega

end Akita.UpperBank
