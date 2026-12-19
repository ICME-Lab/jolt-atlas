import Akita.Q4RowPrice
import Akita.SlottedCounts

/-! I0806. The probe uses the full Boolean cube.
Every other public entry uses only 73 complete stages. -/
namespace Akita.Q4RowMask
open Q4Field Q4Packing Q4Sheet Q4SheetPrice Q4Stage Q4Cubic
  Q4RowPrice Q4Formula Q4Bank Finset RowCheck EntryPrices
open scoped Q4Field
noncomputable section

variable (q y : Point) (b : Table) (v : Place → Terms)
def eqAt {n : ℕ} (x z : Suffix.V E n) :=
  ∏ i, ((1-x i)*(1-z i)+x i*z i)
def atRows (f : Place → E) := ∑ u, weight q u*f u
def outside (d : Plan) := univ.filter fun u => (d u).isSome
def changeAt (d : Plan) (f : Place → E) :=
  ∑ u ∈ outside d, weight q u*f u
def overTime (t : Pos → E) := ∑ i, time q i*t i
def overStage (l : Stage → E) := ∑ s, layer q s*l s
def live := ∑ s, layer q s

/--
id: F6502
from: [I0806, F5564, F6146]
keywords: [probe, full cube, equality polynomial, 17 coordinates, padded stages]

The 44th polynomial input is the equality product on the full
domain even when the terminal coordinates are non-Boolean.
-/
theorem probe (l : Q4Stage.Layout b v y) :
    computed b q 11=eqAt y q := by
  have e (i) : b.y i 11=eqWeight y i := by
    by_cases h : i ∈ Set.range position
    · obtain ⟨u,rfl⟩ := h
      rw [l.second]
      rfl
    simp [(l.pad i h).2]
  simp only [computed,project,e]
  simpa [eqAt] using SlottedCounts.sparse q y (1:E) (fun _ => 0) ∅

/--
id: F6503
from: [I0806, F6146, F6498]
keywords: [known slots, active rectangle, multilinear extension, local evaluation]

Each of the other 14 slots is a weighted sum over the rectangle.
-/
theorem activeKnown (l : Q4Stage.Layout b v y) (j : Fin 15) (h : j≠11) :
    computed b q j=atRows q (fun u => known (v u) (eqWeight y (position u)) j) := by
  rw [computed,active q _ (fun i e => by simp only [(l.pad i e).2,if_neg h])]
  simp only [atRows,l.second]

/--
id: F6504
from: [I0806, F6489]
keywords: [separable public inputs, direction rows, time by stage, product of sums]

A separable table needs two independent sums. The stage vector
is truncated and has no mass-one assumption.
-/
theorem separable (f : Place → E) (t : Pos → E) (l : Stage → E)
    (e : ∀ u, f u=t u.2*l u.1) :
    atRows q f=overTime q t*overStage q l := by
  rw [atRows,Fintype.sum_prod_type,overTime,overStage,mul_sum]
  refine sum_congr rfl fun s _ => ?_
  rw [sum_mul]
  exact sum_congr rfl fun i _ => by rw [e,weight]; dsimp only; ring

/--
id: F6505
from: [I0806, F6162, F6504]
keywords: [time projection, full time vector, arbitrary stage, live stages]

Stage-only terms use the full time mass. Time-only terms
retain the weight of the active stages.
-/
theorem single (t : Pos → E) (l : Stage → E) :
    atRows q (fun u => l u.1)=overStage q l ∧
    atRows q (fun u => t u.2)=overTime q t*live q ∧
    atRows q (fun _ => 1)=live q := by
  have e : overTime q (fun _ => 1)=1 := by
    simp only [overTime,mul_one]
    exact Q4Bits.mass (Q4Bits.head 10 7 q)
  have g : overStage q (fun _ => 1)=live q := by simp only [overStage,live,mul_one]
  have one (f) := separable q (fun u => f u.1) (fun _ => 1) f (by simp)
  have two := separable q (fun u => t u.2) t (fun _ => 1) (by simp)
  exact ⟨by simpa only [e,one_mul] using one l,by rw [two,g],
    by rw [one (fun _ => 1),e,g,one_mul]⟩

/--
id: F6506
from: [I0806, F5564, F6503]
keywords: [sparse corrections, optional directions, projection, public exceptions]

An arbitrary row-dependent replacement needs only its change
at the listed positions. The special case of a zero base is exact.
-/
theorem sparse (d : Plan) (f g h : Place → E)
    (off : ∀ u, d u=none → f u=g u) (on : ∀ u, (d u).isSome → f u=g u+h u) :
    atRows q f=atRows q g+changeAt q d h := by
  rw [atRows,atRows,changeAt,outside,sum_filter,← sum_add_distrib]
  refine sum_congr rfl fun u _ => ?_
  cases a : d u with
  | none => simp [off u a]
  | some r => rw [on u (by simp [a]),mul_add]; simp

end
end Akita.Q4RowMask
