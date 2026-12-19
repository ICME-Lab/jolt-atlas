import Akita.Q4AuthRead

/-! I0821. First segment, up to and including the column response. -/
namespace Akita.Q4FrontFlow
open Q4Field Q4Question Q4Program
open scoped Q4Field
noncomputable section
set_option maxHeartbeats 600000
variable {n j k : ℕ} {W : Type} {b : Book} {w : W}

structure Mode (n : ℕ) where
  range : Q4RangeFlow.Spec n
  pos : Bool → Fin n

def legacy : Mode 4 := ⟨Q4RangeFlow.legacy,fun i => if i then 3 else 2⟩
def changed : Mode 2 := ⟨Q4RangeFlow.changed,fun i => if i then 1 else 0⟩
structure Public where
  header : Q4RangeFlow.Header
  plan : Q4Bank.Plan
  screen : Q4ScoreView.Public
structure Data (k : ℕ) where
  a : Q4State.Candidate k
  source : Q4Words.Source
structure Out (n : ℕ) where
  range : Q4RangeFlow.Out n
  dir : Q4PrefixFlow.Out
  score : Q4ScoreFlow.Out
  column : Q4AuthFlow.Out

def rates (m : Mode n) (x : Q4RangeFlow.Out n) : Q4WordPlane.Prices :=
  ⟨fun i => (x.a i).x,fun i => x.tag (m.pos i)⟩
def direction (m : Mode n) (p : Public) (d : Data k) (x : Q4RangeFlow.Out n) :
    Q4PrefixFlow.Data k :=
  ⟨d.a,p.plan,Q4Wide.reads (rates m x),Q4RangeDirect.early m.range d.source x⟩
def votes (d : Q4PrefixFlow.Data k) (u : Q4PrefixFlow.Out) : Q4ScoreFlow.Data k :=
  ⟨d.a,Q4PrefixFlow.value d u⟩
def masses (d : Q4PrefixFlow.Data k) (u : Q4PrefixFlow.Out) : Q4AuthFlow.Data k :=
  ⟨d.a,Q4Index.probe u.packet.1,Q4PrefixFlow.state d u⟩

abbrev Forecast (W : Type) (n j : ℕ) :=
  Q4RangeFlow.Out n → Q4PrefixFlow.Out → Q4ScoreFlow.Out → Q4AuthFlow.Forecast W j
def zero (W : Type) (n : ℕ) : Forecast W n 1 := fun _ _ _ _ _ _ => Q4MaskFlow.empty

def script (n j : ℕ) := Q4RangeFlow.script n ++ (Q4PrefixFlow.script ++
  (Q4ScoreFlow.script ++ Q4AuthFlow.script j))
def run (m : Mode n) (p : Public) (d : W → Data k) (f : Forecast W n j) :
    Flow W (Out n) (script n j) :=
  .gate (Q4Bank.checkedPlan p.plan) <|
  bind (Q4RangeFlow.run m.range (fun w => (d w).source) p.header) fun x =>
  let a := fun w => direction m p (d w) x
  bind (Q4PrefixFlow.run a) fun u =>
  bind (Q4ScoreFlow.run p.screen (fun w => votes (a w) u)) fun v =>
  liftOut (Out.mk x u v) (Q4AuthFlow.run (fun w => masses (a w) u) (f x u v))

def dir (m : Mode n) (p : Public) (d : Data k) (y : Out n) := direction m p d y.range
def view (m : Mode n) (p : Public) (d : Data k) (y : Out n) :=
  Q4AuthFlow.table (masses (dir m p d y) y.dir) y.column
def residual (m : Mode n) (p : Public) (d : Data k) (y : Out n) :=
  Q4ScoreFlow.value p.screen (votes (dir m p d y) y.dir) y.score
def masks (f : Forecast W n j) (w : W) (y : Out n) :=
  f y.range y.dir y.score w y.column.q y.column.m

structure Path (b : Book) (w : W) (m : Mode n) (p : Public) (d : W → Data k)
    (f : Forecast W n j) (y : Out n) : Prop where
  plan : Q4Bank.checkedPlan p.plan
  range : Gives b w (Q4RangeFlow.run m.range (fun w => (d w).source) p.header) y.range
  prefixRun : Gives b w (Q4PrefixFlow.run (fun w => dir m p (d w) y)) y.dir
  score : Gives b w (Q4ScoreFlow.run p.screen (fun w => votes (dir m p (d w) y) y.dir)) y.score
  column : Gives b w (Q4AuthFlow.run (fun w => masses (dir m p (d w) y) y.dir)
    (f y.range y.dir y.score)) y.column

variable {m : Mode n} {p : Public} {d : W → Data k} {f : Forecast W n j} {y : Out n}

/--
id: F6946
from: [I0821, F6872, F6873, F6904, F6928, F6934, F6942]
keywords: [first segment, ordered packets, common candidate, carried scalar]

The word rates enter the direction product before its first
challenge. The projected state is fixed before either mass vector.
-/
theorem path (r : Gives b w (run m p d f) y) : Path b w m p d f y := by
  unfold run at r
  obtain ⟨x,h,t⟩ := cut r.2
  obtain ⟨u,l,s⟩ := cut t
  obtain ⟨v,q,g⟩ := cut s
  obtain ⟨c,z,rfl⟩ := output g
  exact ⟨r.1,h,l,q,z⟩

def stable (d : Data k) := Q4Early.Stable d.a.m.activation (Q4Raw.ext d.a.x)
def boundary (m : Mode n) (p : Public) (d : Data k) (y : Out n) :=
  residual m p d y=0 ∧ Q4Bridge.Boundary (view m p d y) y.column.z

structure Restored (m : Mode n) (p : Public) (d : Data k) (y : Out n) : Prop where
  lookup : Q4Histogram.Valid (view m p d y)
  mass : Q4Even.Mass d.a
  moments : Q4List.Moments d.a
  scores : Q4List.Scores d.a
  prior : Q4Prior.All d.a p.plan
  range : Q4RangeDirect.early m.range d.source y.range=0

/--
id: F6947
from: [I0821, F6929, F6935, F6943, F6946]
keywords: [first cut, full chronology, projected state, mass, prior, score]

The two outgoing obligations suffice to restore all intermediate
tables on a stable trace. There is no histogram in the input.
-/
theorem restore (r : Gives b w (run m p d f) y) (safe : Safe b)
    (v : Q4ScoreView.Matches p.screen (d w).a) (st : stable (d w))
    (g : boundary m p (d w) y) : Restored m p (d w) y := by
  have a := path r
  obtain ⟨t,u,x⟩ := Q4AuthFlow.restore a.column safe st g.2
  obtain ⟨l,j,h⟩ := Q4ScoreFlow.restore a.score safe v g.1
  obtain ⟨e,q⟩ := Q4PrefixFlow.restore a.prefixRun safe x l
  exact ⟨t,u,j,h,q,e⟩

/--
id: F6948
from: [I0821, F6915, F6947]
keywords: [original segment, conditional dictionary, public header, full range]

The original program still uses an independent stability premise.
-/
theorem original {y : Out 4} {f : Forecast W 4 j}
    (r : Gives b w (run legacy p d f) y) (safe : Safe b)
    (h : (d w).source.ones=p.header) (v : Q4ScoreView.Matches p.screen (d w).a)
    (st : stable (d w)) (g : boundary legacy p (d w) y) :
    Q4Words.valid (d w).source ∧ Restored legacy p (d w) y := by
  have u := restore r safe v st g
  have z := (path r).range
  rw [← h] at z
  have e := Q4RangeDirect.original (w:=w) (s:=fun i => (d i).source) (y:=y.range) z safe u.range
  exact ⟨e,u⟩

/--
id: F6949
from: [I0821, F6304, F6916, F6917, F6947]
keywords: [recoded segment, early activation, conditional boundary, complete words]

In the changed program the two line and reconstruction conditions
activate the dictionary and the full implication. No earlier
assumption on labels or word ranges is needed.
-/
theorem revised {y : Out 2} {f : Forecast W 2 j}
    (r : Gives b w (run changed p d f) y) (safe : Safe b)
    (h : (d w).source.ones=p.header) (v : Q4ScoreView.Matches p.screen (d w).a)
    (c : ∀ i, Q4RangeDirect.digit (d w).source y.range i=0)
    (t : Q4Recover.rebuilt (d w).source (Q4Raw.ext (d w).a.x))
    (g : Q4Checksums.good (d w).source → stable (d w) → boundary changed p (d w) y) :
    Q4Words.valid (d w).source ∧ Restored changed p (d w) y ∧ stable (d w) := by
  have z := (path r).range
  rw [← h] at z
  obtain ⟨a,l,q⟩ := Q4RangeDirect.activate (w:=w) (s:=fun i => (d i).source) (y:=y.range) z safe c t
  have st : stable (d w) := l _
  have u := restore r safe v st (g a st)
  have e := Q4RangeDirect.exactTable (w:=w) (s:=fun i => (d i).source) (y:=y.range) z safe c (fun _ => u.range)
  exact ⟨Q4Recode.decode _ q e.2,u,st⟩

/--
id: F6950
from: [I0821, F6871, F6905, F6930, F6936, F6944, F6946]
keywords: [complete first segment price, ordered moves, concrete bill]

The common charge before the last scalar is 3065 field units.
-/
theorem debit (n : ℕ) (h : j≤77) : bill (script n j)=3065+3*j := by
  rw [script,Q4Program.add,Q4RangeFlow.debit,Q4Program.add,Q4PrefixFlow.debit,
    Q4Program.add,Q4ScoreFlow.debit,Q4AuthFlow.debit h]
  omega

end
end Akita.Q4FrontFlow
