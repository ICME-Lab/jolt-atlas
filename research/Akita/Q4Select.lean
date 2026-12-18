import Akita.Q4Trees

/-! I0785. Selection before a descent. The continuation type is a
subtype of all tapes at selection, including rejected tapes. -/
namespace Akita.Q4Select
open Q4Tape Q4Checks Q4Trees Finset Suffix
open scoped Classical
noncomputable section
variable {Ω I A : Type*} [Fintype I] [LinearOrder I]

def wrong (r : I → Ω → Prop) (w : Ω) := univ.filter fun i => ¬r i w
def first (r : I → Ω → Prop) (w : Ω) : Option I :=
  if h : (wrong r w).Nonempty then some ((wrong r w).min' h) else none
abbrev Cut (r : I → Ω → Prop) (i : I) := {w : Ω // first r w=some i}
def onCut (r : I → Ω → Prop) (i : I) (p : Ω → Prop) (w : Cut r i) := p w.val

/--
id: F5910
from: [I0785, E05541, F4010]
keywords: [first discrepancy, minimizer, candidate selection, rejected histories]

Selection is characterized using just this claim and earlier ones.
-/
theorem selected (r : I → Ω → Prop) (w : Ω) (i : I) :
    first r w=some i ↔ ¬r i w ∧ ∀ j < i, r j w := by
  constructor
  · unfold first
    split
    next h =>
      intro e
      obtain rfl := Option.some.inj e
      refine ⟨(mem_filter.mp (min'_mem _ h)).2,fun j hj => ?_⟩
      by_contra g
      exact (not_le.mpr hj) (min'_le _ _ (mem_filter.mpr ⟨mem_univ j,g⟩))
    next => simp
  · rintro ⟨hi,h⟩
    have e : i ∈ wrong r w := mem_filter.mpr ⟨mem_univ i,hi⟩
    have z : (wrong r w).Nonempty := ⟨i,e⟩
    rw [first,dif_pos z]
    exact congrArg some (le_antisymm (min'_le _ _ e) (le_of_not_gt
      fun c => (mem_filter.mp (min'_mem _ z)).2 (h _ c)))

def inside (r : I → Ω → Prop) (i : I) (x : Draw Ω A)
    (prior : ∀ w a j, j ≤ i → (r j (x.put w a) ↔ r j w)) : Draw (Cut r i) A where
  get w := x.get w.val
  put w a := ⟨x.put w.val a,by
    obtain ⟨e,f⟩ := (selected r w.val i).mp w.property
    exact (selected ..).mpr ⟨fun b => e ((prior _ _ _ le_rfl).mp b),
      fun j hj => (prior _ _ _ hj.le).mpr (f _ hj)⟩⟩
  read w a := x.read w.val a
  undo w a := Subtype.ext (x.undo w.val a)

variable [Fintype Ω] {q d : ℕ} {p : Ω → Prop} {r : I → Ω → Prop}

/--
id: F5911
from: [I0785, F4008, F4009, F5894, F5910]
keywords: [stopping time, adaptive forest, maximum, conditional tape]

An implication on each selected subtype suffices. When all claims
are true the failing fiber is empty. No acceptance filter appears
in the denominator of a selected branch.
-/
theorem maximum (each : ∀ i,
    Cost q d (onCut r i p) (onCut r i (r i))) :
    Cost q d p (fun w => ∀ i, r i w) := by
  have failAt {s t : Ω → Prop} {w : Ω} (h : w ∈ fails s t) : s w ∧ ¬t w := (mem_filter.mp h).2
  unfold Cost bound
  rw [← card_univ]
  apply FirstFault.average _ _ (first r)
  intro k
  cases k with
  | none =>
    have z : (fails p (fun w => ∀ i, r i w)).filter (fun w => first r w=none)=∅ := by
      refine eq_empty_of_forall_notMem fun w h => ?_
      obtain ⟨m,e⟩ := mem_filter.mp h
      apply (failAt m).2
      intro i
      by_contra b
      have ne : (wrong r w).Nonempty := ⟨i,mem_filter.mpr ⟨mem_univ _,b⟩⟩
      simp [first,ne] at e
    simp [z]
  | some i =>
    let f := fails p (fun w => ∀ i, r i w)
    have sub : (f.filter (fun w => first r w=some i)).card ≤
        (fails (onCut r i p) (onCut r i (r i))).card := by
      apply card_le_card_of_surjOn (fun u : Cut r i => u.val)
      intro w hw
      obtain ⟨hw0,e⟩ := mem_filter.mp hw
      exact ⟨⟨w,e⟩,mem_filter.mpr ⟨mem_univ _,(failAt hw0).1,
        ((selected r w i).mp e).1⟩,rfl⟩
    have size : Fintype.card (Cut r i) =
        (univ.filter fun w => first r w=some i).card := by
      exact Fintype.card_subtype _
    rw [← size]
    exact (Nat.mul_le_mul_right _ sub).trans (each i)

variable {F : Type} [Field F] [Fintype F] [DecidableEq F]

/--
id: F5912
from: [I0785, F5894]
keywords: [budget domination, loss, fixed denominator]

Increase a numerator without changing the experiment.
-/
theorem raiseCost {s : Ω → Prop} {k : ℕ} (h : Cost q k p s) (le : k≤d) :
    Cost q d p s := by
  unfold Cost bound at *
  exact h.trans (Nat.mul_le_mul_right _ le)

def Path (F : Type) [Field F] (i : Fin 9) (p s : Ω → Prop) : Prop :=
  if i.val<2 then Descent F 1 29 p s
  else if i.val=2 then Count F 16 p s
  else if i.val=3 then Count F 20 p s
  else Fraction F (if i.val<7 then 28 else if i.val=7 then 27 else 25) p s

def Forest (F : Type) [Field F] (p : Ω → Prop) (r : Fin 9 → Ω → Prop) :=
  ∀ i, Path F i (onCut r i p) (onCut r i (r i))

/--
id: F5913
from: [I0785, F5906, F5907, F5908, F5909, F5911, F5912]
keywords: [Q4Head38, nine trees, shared maximum, conditional tape, adaptive histogram]

The same 871 units cover the two word products, two count loops and
five rational trees. Later true roots can depend on all earlier draws.
-/
theorem forest {v : Fin 9 → Ω → Prop} (a : Forest F p v) :
    Cost (Q F) 871 p (fun w => ∀ i, v i w) := by
  apply maximum
  intro i
  have h := a i
  unfold Path at h
  split_ifs at h <;> exact raiseCost h.cost (by decide)

/--
id: F5914
from: [I0785, F5902, F5911, F5912]
keywords: [joint opening, high point, histogram, matrix, common high block]

If the transmitted arrays are fixed before the high draws, the
first wrong vector needs at most eight fresh coordinates.
-/
theorem high {v : Fin 2 → Ω → Prop}
    (a : ∀ i, Projection F (if i.val=0 then 8 else 2) (onCut v i p) (onCut v i (v i))) :
    Cost (Q F) 8 p (fun w => ∀ i, v i w) := by
  apply maximum
  intro i
  exact raiseCost (a i).cost (by split <;> decide)

end
end Akita.Q4Select
