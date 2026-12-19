import Akita.Q4OpenTail

/-! I0822. The transcript fixes a unique public readout before
the opening, even if its candidate functions are not evaluated. -/
namespace Akita.Q4RootFlow
open Q4Program Q4Chronology Q4Question Q4OpenView Q4OpenTail Q4Remit
noncomputable section
variable {W X S : Type} {l : Script}

def read : {l : Script} → Flow W X l → Log l → X
  | _, .stop v, _ => v
  | _, .gate _ p, z => read p z
  | _, .step _ k, z => read (k (z 0).1 (z 0).2) (drop z)
def valid (p : Flow W X l) (z : Log l) := accepts p z (read p z)

/--
id: F6969
from: [I0822, F6876, F6877]
keywords: [public readout, fixed log, deterministic output, no candidate evaluation]

Reading the complete typed log gives the unique output of
any accepting computation, independently of a choice of candidate.
-/
theorem determined {p : Flow W X l} {z : Log l} {y : X} (a : accepts p z y) :
    y=read p z := by
  induction p with
  | stop _ => exact a
  | gate _ _ ih => exact ih a.2
  | step _ _ ih => exact ih (z 0).1 (z 0).2 (z:=drop z) a

/--
id: F6970
from: [I0822, F6877, F6969]
keywords: [deterministic verification, chronological policy, selected source, actual book]

Rechecking the public gates at this output supplies the local
run on the actual book. The input goal may be any predicate.
-/
theorem program (h : 0<l.length) (g : S → W → Prop) (f : S → Flow W X l)
    (v : Q4Segment.Path (fmt S l h)) (w : W)
    (a : valid (f v.start) v.log) :
    Gives (Q4Segment.book (policy h g f) v w) w (f v.start) (read (f v.start) v.log) :=
  segment h g f v w a

/-- The complete public start of the last block, before choosing
any table. -/
structure StartAt (m : Q4System.Mode) where
  point : Start
  header : Q4PublicProbe.Header
  base : Entry
  early : Q4RangeFlow.Out (width m)
structure Candidate where
  h : Q4RootRow.Grid 26
  x : Q4Raw.Raw
  m : Q4RootRow.Grid 32
  words : Q4Words.Source

def decode (d : Candidate) := data d.h d.x d.m
def grids (d : Candidate) : Q4RootRow.Sources := ⟨d.h,Q4RootRow.signed d.x,d.m⟩
variable {m : Q4System.Mode}
def stage (i : StartAt m) (d : W → Candidate) :=
  run i.point (fun w => decode (d w)) i.header (fun w => (d w).words) i.base m i.early

/--
id: F6971
from: [I0822, F6955, F6966, F6969, F6970]
keywords: [three grid inputs, verification log, native equation, delayed range]

The exact scalar row at this public readout suffices for the
two low vectors, the given entry and all mode-specific extras.
Only the posted count header and the physical count assignment
connect that entry to the prior range stage.
-/
theorem restore {b : Book} {w : W} {y : Out} {p : StartAt m} {d : W → Candidate}
    (r : Gives b w (stage p d) y) (safe : Safe b)
    (f : assigned p.header (d w).words (decode (d w)))
    (e : Q4RootRow.native (points p.point y) (grids (d w)) y.z) :
    low p.point (decode (d w)) ∧ part (d w).x p.base=0 ∧
      extra (d w).words (decode (d w)) m p.early := by
  unfold stage at r
  apply Q4OpenTail.restore r safe f
  rw [decode,same]
  exact e

/--
id: F6972
from: [I0822, F6844, F6970, F6971]
keywords: [accepted terminal path, public positions, native scalar, clean compiled proof]

In particular a verifier using the public gates and submitted
native equation meets the deduction without a book hypothesis.
-/
theorem clean (h : 0<(script m).length) (g : S → W → Prop)
    (i : S → StartAt m) (d : S → W → Candidate)
    (v : Q4Segment.Path (fmt S (script m) h)) (w : W)
    (a : valid (stage (i v.start) (d v.start)) v.log)
    (c : Q4CleanOutput.clear (policy h g (fun j => stage (i j) (d j))) v w)
    (f : assigned (i v.start).header (d v.start w).words (decode (d v.start w)))
    (e : let y := read (stage (i v.start) (d v.start)) v.log
         Q4RootRow.native (points (i v.start).point y) (grids (d v.start w)) y.z) :
    low (i v.start).point (decode (d v.start w)) ∧ part (d v.start w).x (i v.start).base=0 ∧
      extra (d v.start w).words (decode (d v.start w)) m (i v.start).early := by
  have r := program h g (fun j => stage (i j) (d j)) v w a
  exact restore r (Q4CleanOutput.safe _ _ _ c) f e

end
end Akita.Q4RootFlow
