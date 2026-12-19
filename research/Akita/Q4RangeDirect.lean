import Akita.Q4LookupDirect

/-! I0820. The two recoded count paths already give the activation
condition. The early word tag is used only after activation. -/
namespace Akita.Q4RangeDirect
open Q4Field Q4Question Q4Program Q4Words Q4Bags Q4ForestCost Q4RangeFlow
  Q4Recover Q4Checksums Q4Interval EntryPrices RowCheck Suffix
open scoped Q4Field
noncomputable section
variable {W : Type} {b : Book} {w : W} {s : W → Source}

def early {n : ℕ} (d : Spec n) (v : Source) (y : Out n) :=
  AffineBatch.form (d.errors v y.r y.a y.c) y.tag
def digit (v : Source) (y : Out 2) (j : Bool) :=
  (y.c j).line-project (Q4NewLeaf.leaf v y.r ∘ Q4Inventory.label j ∘ nat) (cx y.c j)

/--
id: F6915
from: [I0820, F5999, F6510, F6522, F6523, F6531, F6904]
keywords: [original range, public roots, zero residual, standalone reduction]

A zero tag residual for the original four walks implies the
complete word bound. No early assumption on the word values
or on their internal definition enters this implication.
-/
theorem original {y : Out 4} (r : Gives b w (run legacy s (s w).ones) y)
    (safe : Safe b) (zero : early legacy (s w) y=0) : valid (s w) := by
  have p := path r
  obtain ⟨u,h⟩ := p.guard
  have e := (safe.tags p.tag ((zero_add _).trans zero)).2
  apply Q4Bridge.words u _ y.r safe h
  apply Q4Bags.early Q4Forest.layout _ _ y.z.1 y.z.2 p.checked
  · intro i
    apply Q4ProductWalk.words (p.word i) safe
    apply sub_eq_zero.mp
    cases i
    · exact neg_eq_zero.mp (congrFun e 2)
    · exact neg_eq_zero.mp (congrFun e 3)
  intro i
  apply (p.count i).sound safe
  apply sub_eq_zero.mp
  cases i
  · exact congrFun e 0
  · exact congrFun e 1

variable {y : Out 2}

/--
id: F6916
from: [I0820, F6324, F6510, F6522, F6523, F6532, F6904]
keywords: [recoded word equality, digit leaves, conditional tag, exact counts]

The two digit lines are unconditional. The early word scalar
is needed only given good counts.
-/
theorem exactTable (r : Gives b w (run changed s (s w).ones) y) (safe : Safe b)
    (c : ∀ j, digit (s w) y j=0)
    (zero : good (s w) → early changed (s w) y=0) :
    Q4OneDraw.exactCounts (s w) := by
  have p := path r
  obtain ⟨u,h⟩ := p.guard
  apply Q4Bridge.counts u _ y.r safe h
  apply Q4Receipt.restore y.z.2 _ _ Q4Forest.layout y.z.1 p.checked
  · exact fun j => (p.count j).sound safe (sub_eq_zero.mp (c j))
  intro g
  have e := (safe.tags p.tag ((zero_add _).trans (zero g))).2
  intro i
  apply Q4ProductWalk.words (p.word i) safe
  apply sub_eq_zero.mp
  cases i
  · exact neg_eq_zero.mp (congrFun e 0)
  · exact neg_eq_zero.mp (congrFun e 1)

/--
id: F6917
from: [I0820, F6298, F6299, F6916]
keywords: [independent activation, no word tag, auxiliary reconstruction, label stability]

Two zero digit lines suffice for the count condition. Adding
only the reconstructions gives stability and valid overflow keys.
There is no premise about the word residual.
-/
theorem activate (r : Gives b w (run changed s (s w).ones) y) (safe : Safe b)
    (c : ∀ j, digit (s w) y j=0) {d : Q4Early.Data} (a : rebuilt (s w) d) :
    good (s w) ∧ (∀ t, Q4Early.Stable t d) ∧ typed (s w) := by
  have g : good (s w) := by
    by_contra bad
    exact bad (exactTable r safe c (fun u => (bad u).elim)).1
  exact ⟨g,(dictionary _ _ g.2 a).2,keys _ _ g.2 a⟩

def rows (v : Source) (d : Q4Early.Data) (y : Out 2) :
    Q4LastTag.Family → Row 14 → E
  | .inl i => fun _ => digit v y i
  | .inr j => fun x => inc (check v d j ((Q4Bits.cube 14).symm x))

def probe (s : W → Source) (d : W → Q4Early.Data) (y : Out 2) (g : W → E) :=
  Q4TagFlow.probe g (fun w => rows (s w) (d w) y)
def endValue (v : Source) (d : Q4Early.Data) (y : Out 2) (g : E) (x : Q4LastTag.Fresh) :=
  Q4Projection.mix (fun _ => g) (rows v d y) x.1 x.2

/--
id: F6918
from: [I0820, F5917, F6161, F6331, F6541, F6903]
keywords: [late probe, previous arbitrary expression, reconstructed rows, two digits]

Recover the offset, the two digit lines and all 33 tables with
no premise identifying the previous expression.
-/
theorem clear {x : Q4LastTag.Fresh} {d : W → Q4Early.Data} {g : W → E}
    (p : Gives b w (probe s d y g) x) (safe : Safe b)
    (z : endValue (s w) (d w) y (g w) x=0) :
    g w=0 ∧ (∀ j, digit (s w) y j=0) ∧ rebuilt (s w) (d w) := by
  have t := Q4TagFlow.joint p
  obtain ⟨u,h⟩ := Q4LocalTests.probe safe t (by decide) z
  refine ⟨u,fun i => h (.inl i) (fun _ => false),?_⟩
  intro j i
  have a := h (.inr j) (Q4Bits.cube 14 i)
  simp only [rows,Equiv.symm_apply_apply] at a
  exact constants.1 (a.trans (map_zero inc).symm)

/--
id: F6919
from: [I0820, F6304, F6916, F6917, F6918]
keywords: [two clean segments, separate candidate spaces, unconditional dictionary, word recovery]

The late candidate need only agree on the early source and
auxiliary data. Activate without using any implication through
the dictionary, then apply that implication to recover all words.
-/
theorem both {V : Type} {v : V} {l : Book} {x : Q4LastTag.Fresh}
    {d : V → Q4Early.Data} {g : V → E} {t : V → Source}
    (r : Gives b w (run changed s (s w).ones) y) (safe : Safe b)
    (p : Gives l v (probe t d y g) x) (late : Safe l)
    (same : t v=s w) (z : endValue (t v) (d v) y (g v) x=0)
    (rest : good (s w) → (∀ a, Q4Early.Stable a (d v)) → g v=0 →
      early changed (s w) y=0) :
    valid (s w) ∧ (∀ a, Q4Early.Stable a (d v)) ∧ g v=0 := by
  have u := clear p late z
  rw [same] at u
  obtain ⟨a,h,k⟩ := activate r safe u.2.1 u.2.2
  have e := exactTable r safe u.2.1 (fun _ => rest a h u.1)
  exact ⟨Q4Recode.decode _ k e.2,h,u.1⟩

end
end Akita.Q4RangeDirect
