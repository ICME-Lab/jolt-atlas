import Akita.Q4KeepPath

/-! I0817. Keep a full path as the ordinary result of the
two retries. Project to the output of I0813 only in the
probability proof. -/
namespace Akita.Q4CleanOutput
open Q4Evidence Q4Application Q4DoubleCut Q4System Q4Request Q4Semantics
  Q4Output Q4Segment Q4Question
open scoped Classical
noncomputable section

def clear {f : Format} {W : Type} (p : Policy f W) (v : Path f) (w : W) :=
  ∀ i, ¬(stage p v w i).bad (v.log i).1

/--
id: F6844
from: [I0817, F6565, F6566, F6572]
keywords: [segment path, direct loss, chronological book]

A segment with no bad visit exposes only safe questions.
-/
theorem safe {f : Format} {W : Type} (p : Policy f W) (v : Path f) (w : W)
    (c : clear p v w) : Safe (book p v w) := by
  rintro q x ⟨i,e⟩
  exact (stage p v w i).clean _ (c i) q x e

variable {k : ℕ} {r : Request} {m : Network k} {v : Mode}
  (c : Slot v r m) (i : c.p.f.Start)

def clean (y : Case c.p) :=
  clear (scheme c).tail y.path (cand₂ y) ∧ clear (scheme c).head (path₁ y) (cand₁ y)

/--
id: F6845
from: [I0817, F6582, F6733, F6844]
keywords: [ordinary certificate, extractor output, two clean segments, initial witness]

The actual retained path has all the information required
by the initial witness. No new comparison kind occurs.
-/
theorem read (y : Case c.p) (e : (path₁ y).start=i) (a : clean c y) :
    Witness (scheme c) i y.src.1 := by
  subst i
  have h := localRules c
  let z : Y₂ (scheme c) := ⟨y,h.second y (safe _ _ _ a.1)⟩
  exact witness ⟨z,h.first z (safe _ _ _ a.2)⟩

inductive Full where
  | miss
  | binding (t : c.T)
  | path (y : Case c.p) (e : (path₁ y).start=i)

def view : Full c i → Out c i
  | .miss => .miss
  | .binding t => .binding t
  | .path y e => if a : clean c y then .witness y.src.1 (read c i y e a) else .miss

def missed : Full c i → Prop
  | .miss => True
  | .binding _ => False
  | .path y _ => ¬clean c y

/-- The actual comparison algorithm can test every returned
model. It never needs to determine whether the path was clean. -/
def check : Full c i → Option c.T
  | .miss => none
  | .binding t => some t
  | .path y _ =>
    if a : matchesModel c.p (c.p.model.decode y.src.1.1) then none
    else some (c.model c.p.modelRoot y.src.1.1 c.p.ref.state y.ok.1.1 c.p.ref.valid a)

def remaining : Full c i → Prop
  | .path y _ => clean c y ∧ v=.head ∧ matchAt c.p y ∧
    ¬stable c.p (traceValue c.p y) ∧ ¬correct c.p i
  | _ => False

/--
id: F6846
from: [I0817, F6735, F6843, F6845]
keywords: [comparison algorithm, analysis projection, residual probability, clean certificate]

The analysis projects only misses and dirty paths to misses.
Actual comparisons include every projected comparison. Only a
clean path can contribute to the original-mode exception.
-/
theorem translate (o : Full c i) :
    (failed c i (view c i o) ↔ missed c i o) ∧
    ((result c i (view c i o)).isSome=true → (check c i o).isSome=true) ∧
    (exception c i (view c i o) ↔ remaining c i o) := by
  cases o with
  | miss | binding => exact ⟨Iff.rfl,id,Iff.rfl⟩
  | path y e =>
    by_cases a : clean c y
    · rw [view,dif_pos a]
      exact ⟨iff_of_false id (fun u => u a),id,⟨fun u => ⟨a,u⟩,fun u => u.2⟩⟩
    rw [view,dif_neg a]
    exact ⟨iff_of_true trivial a,(fun u => by cases u),iff_of_false id (fun u => a u.1)⟩

def project (p : Law (Full c i)) : Law (Out c i) where
  pr f := p.pr fun o => f (view c i o)
  none := p.none
  all := p.all
  mono _ _ h := p.mono _ _ fun _ => h _
  union _ _ := p.union _ _

/--
id: F6847
from: [I0817, F6736, F6846]
keywords: [pushforward, exact miss, comparison bound, retained exception]

The three statements hold on every outer tape. No comparison
bound conditional on a particular tape is needed.
-/
theorem law (p : Law (Full c i)) :
    missing c i (project c i p)=p.pr (missed c i) ∧
    found c i (project c i p)≤p.pr (fun o => (check c i o).isSome=true) ∧
    unclear c i (project c i p)=p.pr (remaining c i) :=
  ⟨congrArg p.pr (funext fun o => propext (translate c i o).1),
    p.mono _ _ fun o => (translate c i o).2.1,
    congrArg p.pr (funext fun o => propext (translate c i o).2.2)⟩

end
end Akita.Q4CleanOutput
