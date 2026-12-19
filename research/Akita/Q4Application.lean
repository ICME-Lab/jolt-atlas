import Akita.Q4RootRow

/-! I0808. Application statement and candidate data for a given
registration, network, request and answer schedule. -/
namespace Akita.Q4Application
open Q4Field Q4Public Q4Sources Q4DoubleCut Q4Segment Q4System
  Q4Request Q4Semantics
open scoped Q4Field
noncomputable section

abbrev Rules (f : Format) (W : Type) :=
  (i : Fin f.n) → Input f i.val → W → Q4Answer.Test (f.Answer i) (f.fee i)

variable {k : ℕ}
structure Plan (r : Request) (m : Network k) where
  mode : Mode
  model : Source
  trace : Source
  hist : Source
  f : Format
  l : Format
  erase : l.Start → Path f
  modelRoot : model.Root
  ref : Reference model modelRoot
  traceRoot : f.Start → trace.Root
  histRoot : l.Start → hist.Root
  raw : trace.Data → Q4Raw.Raw
  report : f.Start → Q4Report.Report r
  mid : Path f → trace.Data → Prop
  first : Rules f (model.Data × trace.Data)
  second : Rules l ((model.Data × trace.Data) × hist.Data)
  weights : model.Data → Q4RootRow.Grid 32
  lines : hist.Data → Q4RootRow.Grid 26
  points : Path l → Q4RootRow.Public
  batch : Path l → E
  checked : Path l → Prop

variable {r : Request} {m : Network k} (p : Plan r m)

def matchesModel (v : p.model.Data) := v=p.model.decode p.ref.state
def stable (x : p.trace.Data) := Q4Early.Stable m.activation (Q4Raw.ext (p.raw x))
def need (x : p.trace.Data) := p.mode=.head → stable p x
def correct (j : p.f.Start) := Q4Report.result r m (p.report j)
def initial (j : p.f.Start) (u : p.model.Data × p.trace.Data) :=
  matchesModel p u.1 → need p u.2 → correct p j
def late (j : p.l.Start) (v : (p.model.Data × p.trace.Data) × p.hist.Data) :=
  matchesModel p v.1.1 → need p v.1.2 → p.mid (p.erase j) v.1.2

def vectors (d : (p.model.Data × p.trace.Data) × p.hist.Data) : Q4RootRow.Sources :=
  ⟨p.lines d.2,Q4RootRow.signed (p.raw d.1.2),p.weights d.1.1⟩

def protocol : Protocol where
  early := p.f
  late := p.l
  before := p.erase
  first := join p.model p.trace
  extra := p.hist
  initial j := (p.modelRoot,p.traceRoot j)
  added := p.histRoot
  head := ⟨initial p,p.first⟩
  tail := ⟨late p,p.second⟩
  accepts v d := p.checked v ∧ Q4RootRow.native (p.points v) (vectors p d) (p.batch v)

abbrev Case := Cert (protocol p)
variable (y : Case p)
def traceValue := p.trace.decode y.src.1.2
def matchAt := matchesModel p (p.model.decode y.src.1.1)
def firstGoal := correct p (path₁ y).start
def laterGoal := p.mid (path₁ y) (traceValue p y)
def active := matchAt p y ∧ need p (traceValue p y)

/--
id: F6583
from: [I0808, F6573, F6580, F6581]
keywords: [conditional target, untrusted registration, earlier obligations, shared test]

Check the two deterministic implications only on matching models
and, in the original mode, stable traces. The initial and middle
tests use exactly the same precondition. Neither reads the suffix.
-/
theorem localize
    (back : ∀ y : Case p, active p y → Q4Question.Safe (notes₂ y) → laterGoal p y)
    (front : ∀ y : Case p, active p y → Q4Question.Safe (notes₁ y) →
      laterGoal p y → firstGoal p y) : Local (protocol p) := by
  constructor
  · exact fun y safe a b => back y ⟨a,b⟩ safe
  · exact fun y safe a b => front y.val ⟨a,b⟩ safe (y.property a b)

variable {T : Type}

/--
id: F6584
from: [I0808, F6577, F6579]
keywords: [comparison, repeated trace, late binding, same root, differing point]

The original three source comparisons suffice for both
item (vi) maps. In particular the one at the first cut does
not compare histograms.
-/
theorem maps (a : Compare p.model T) (u : Compare p.trace T) (v : Compare p.hist T) :
    (∀ y z : Y₂ (protocol p), (path₁ y.val).start=(path₁ z.val).start →
      cand₁ y.val≠cand₁ z.val → Nonempty T) ∧
    (∀ y z : Case p, y.path.start=z.path.start → cand₂ y≠cand₂ z → Nonempty T) :=
  binding (p:=protocol p) (paired a u) v

variable (i : p.f.Start) (w : (join p.model p.trace).State)
def finalTest := need p (p.trace.decode w.2) → correct p i

def read (a : Compare p.model T) (h : Witness (protocol p) i w) :
    T ⊕ PLift (finalTest p i w) :=
  Q4Sources.close a p.ref w.1 h.1.1 h.2

/--
id: F6585
from: [I0808, F6578, F6582, F6583]
keywords: [extracted witness, canonical reference, public result, exact mode distinction]

On a false report, the final witness gives either a registered
comparison or the original-mode dictionary exception. The latter
is impossible by the mode tag alone for the revised protocol.
-/
theorem classify (a : Compare p.model T) (h : Witness (protocol p) i w)
    (bad : ¬correct p i) : Nonempty T ∨ (p.mode=.head ∧ ¬stable p (p.trace.decode w.2)) := by
  cases read p i w a h with
  | inl t => exact .inl ⟨t⟩
  | inr t =>
    exact .inr (Classical.not_imp.mp (show ¬need p (p.trace.decode w.2) from
      fun g => bad (t.down g)))

/--
id: F6586
from: [I0808, F6388, F6585]
keywords: [strict decision, complete report, arbitrary policy, common registered model]

In revised mode a false strict decision with a witness
also supplies a comparison outcome, without testing a trace range.
-/
theorem strict (a : Compare p.model T) (h : Witness (protocol p) i w)
    (u : p.mode=.revised) (v : (p.report i).generated=true)
    (e : ¬claim (machine m) r) : Nonempty T := by
  rcases classify p i w a h (fun k => e (k.2.mp v)) with t|⟨g,_⟩
  · exact t
  rw [u] at g
  contradiction

end
end Akita.Q4Application
