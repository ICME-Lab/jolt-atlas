import Akita.ChunkedResidues

/-! I0182. Element order matches the four consecutive low planes.
The two high coordinates are independent, sequential sumcheck coins. -/
namespace Akita.LinearPlanes
open Finset Polynomial Suffix LowProjection
variable {F I J : Type*} [Field F]
abbrev Quad (F : Type*) := (F × F) × (F × F)

def fold2 (x : F) (v : F × F) := mix x v.1 v.2
def project4 (x y : F) (v : Quad F) := mix y (fold2 x v.1) (fold2 x v.2)
def dot2 (w v : F × F) := w.1 * v.1 + w.2 * v.2
def dot4 (w v : Quad F) := dot2 w.1 v.1 + dot2 w.2 v.2
def total (s : Finset I) (w v : I → Quad F) := ∑ i ∈ s, dot4 (w i) (v i)

/--
id: F1073
from: [I0182]
keywords: [linear terminal, high correction, attention]

The known high correction contribution can be subtracted before authenticating the low planes.
-/
theorem high (s : Finset I) (w v h : I → Quad F) :
    total s w (fun i => v i + h i) = total s w v + total s w h := by
  unfold total
  rw [← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  simp only [dot4,dot2,Prod.fst_add,Prod.snd_add]
  ring

/--
id: F1074
from: [I0182]
keywords: [Akita, multilinear opening, bit order]

Folding the low pair bit first and the other bit second gives the four ordered opening coefficients.
-/
theorem order (x y : F) (v : Quad F) :
    project4 x y v = (1-x)*(1-y)*v.1.1 + x*(1-y)*v.1.2 +
      (1-x)*y*v.2.1 + x*y*v.2.2 := by
  unfold project4 fold2 mix
  ring

/--
id: F1075
from: [I0182, F0410]
keywords: [sumcheck, degree two, samples]

An affine pair of weights and an affine pair of values have the familiar quadratic interpolation formula.
-/
theorem samples (a b : F × F) (x : F) :
    fold2 x a * fold2 x b = a.1*b.1 + (a.2*b.2-a.1*b.1)*x +
      (a.2-a.1)*(b.2-b.1)*x*(x-1) :=
  LowProjection.samples _ _ _ _ _

noncomputable def line (v : F × F) : F[X] := C v.1 + X * C (v.2-v.1)

/--
id: F1076
from: [I0182]
keywords: [interpolation, polynomial evaluation]

The line polynomial evaluates to the affine fold of its ordered pair.
-/
theorem evalLine (v : F × F) (x : F) : (line v).eval x = fold2 x v := by
  simp [line,fold2,mix]

/--
id: F1077
from: [I0182]
keywords: [polynomial identity, affine fold]

The fold has degree at most one including degenerate pairs.
-/
theorem degreeLine (v : F × F) : (line v).natDegree ≤ 1 := by
  exact (natDegree_add_le _ _).trans (max_le (by simp) ((natDegree_mul_C_le _ _).trans (by simp)))

noncomputable def first (s : Finset I) (w v : I → Quad F) : F[X] :=
  ∑ i ∈ s, (line (w i).1 * line (v i).1 + line (w i).2 * line (v i).2)

def bindOne (x : F) (a : Quad F) := (fold2 x a.1, fold2 x a.2)

noncomputable def last (s : Finset I) (w v : I → Quad F) (x : F) : F[X] :=
  ∑ i ∈ s, line (bindOne x (w i)) * line (bindOne x (v i))

/--
id: F1078
from: [I0182, F1077]
keywords: [degree bound, bilinear form]

The product of two such lines has degree at most two.
-/
theorem product (v a : F × F) : (line v * line a).natDegree ≤ 2 :=
  (natDegree_mul_le).trans (Nat.add_le_add (degreeLine v) (degreeLine a))

/--
id: F1079
from: [I0182, F1078]
keywords: [sumcheck, linear planes, degree bound]

The honest first and second messages have degree at most two for any fixed rows and any first draw.
-/
theorem degrees (s : Finset I) (w v : I → Quad F) :
    (first s w v).natDegree ≤ 2 ∧ ∀ x, (last s w v x).natDegree ≤ 2 := by
  constructor
  · apply natDegree_sum_le_of_forall_le
    exact fun _ _ => (natDegree_add_le _ _).trans (max_le (product _ _) (product _ _))
  intro x
  apply natDegree_sum_le_of_forall_le
  exact fun _ _ => product _ _

/--
id: F1080
from: [I0182, F1076]
keywords: [sumcheck, Boolean sum, initial claim]

The first polynomial sums to the complete linear claim across all groups.
-/
theorem start (s : Finset I) (w v : I → Quad F) :
    (first s w v).eval 0 + (first s w v).eval 1 = total s w v := by
  simp only [first,eval_finset_sum,eval_add,eval_mul,evalLine,total,← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  unfold dot4 dot2 fold2 mix
  ring

/--
id: F1081
from: [I0182, F1076]
keywords: [sumcheck, recursion, packed planes]

At any first coordinate the next polynomial has the required endpoint sum.
-/
theorem step (s : Finset I) (w v : I → Quad F) (x : F) :
    (last s w v x).eval 0 + (last s w v x).eval 1 = (first s w v).eval x := by
  simp only [last,first,eval_finset_sum,eval_add,eval_mul,evalLine,← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  simp [fold2,bindOne,mix]

/--
id: F1082
from: [I0182, F1076]
keywords: [sumcheck, high coordinates, Akita opening]

The last evaluation is a dot product using just one packed evaluation per group.
-/
theorem endRead (s : Finset I) (w v : I → Quad F) (x y : F) :
    (last s w v x).eval y = ∑ i ∈ s, project4 x y (w i) * project4 x y (v i) := by
  simp only [last,eval_finset_sum,eval_mul,evalLine]
  rfl

variable [Fintype F] [DecidableEq F]

/--
id: F1083
from: [I0182, F0757]
keywords: [affine projection, fixed tuple, soundness]

An unequal pair can agree at one fresh affine coefficient on at most one field unit.
-/
theorem collision (a b : F × F) (bad : a ≠ b) (s : Finset F)
    (ok : ∀ x ∈ s, fold2 x a = fold2 x b) : bound (Q F) 1 s := by
  refine PairedTrees.twoClaims a.1 (a.2-a.1) b.1 (b.2-b.1) ?_ s ok
  by_contra! h
  apply bad
  refine Prod.ext h.1 ?_
  linear_combination h.1 + h.2

/--
id: F1084
from: [I0182, F0534, F1083]
keywords: [two coordinates, packed opening, nonlinear planes]

Two distinct raw four-tuples agree at the final packed opening with cost at most two field units.
-/
theorem raw (a b : Quad F) (bad : a ≠ b) (s : Finset (F × F))
    (ok : ∀ t ∈ s, project4 t.1 t.2 a = project4 t.1 t.2 b) :
    bound (Q F) 2 s := by
  let ex := univ.filter (fun x => bindOne x a = bindOne x b)
  have firstBad : bound (Q F) 1 ex := by
    by_cases eq : a.1 = b.1
    · exact collision a.2 b.2 (fun h => bad (Prod.ext eq h)) ex
        (fun _ h => congrArg Prod.snd (mem_filter.mp h).2)
    exact collision a.1 b.1 eq ex (fun _ h => congrArg Prod.fst (mem_filter.mp h).2)
  refine Suffix.join s ex _ 1 1 firstBad ?_
  intro x hx
  exact collision _ _ (fun e : bindOne x a = bindOne x b => hx (mem_filter.mpr ⟨mem_univ _,e⟩))
    _ (fun y hy => ok (x,y) (mem_filter.mp hy).2)

omit [DecidableEq F] in
/--
id: F1085
from: [I0182]
keywords: [polynomial identity, quadratic, root bound]

A collision of distinct polynomials of degree at most two costs at most two field units.
-/
theorem degreeTwo (a b : F[X]) (d : a.natDegree ≤ 2) (e : b.natDegree ≤ 2)
    (bad : a ≠ b) (s : Finset F) (ok : ∀ x ∈ s, a.eval x = b.eval x) :
    bound (Q F) 2 s := by
  have small : s.card ≤ 2 := by
    by_contra! many
    exact bad (eq_of_natDegree_lt_card_of_eval_eq' a b s ok
      (lt_of_le_of_lt (max_le d e) many))
  exact Nat.mul_le_mul_right _ small

/--
id: F1086
from: [I0182, F0534, F1079, F1080, F1081, F1082, F1085]
keywords: [adaptive sumcheck, linear form, conditional probability]

A wrong linear scalar costs four units with genuine final evaluations, even if the second quadratic depends arbitrarily on the first draw.
-/
theorem linear (s : Finset I) (w v : I → Quad F) (l : F) (bad : l ≠ total s w v)
    (a : F[X]) (b : F → F[X])
    (da : a.natDegree ≤ 2) (db : ∀ x, (b x).natDegree ≤ 2)
    (root : a.eval 0 + a.eval 1 = l)
    (mid : ∀ x, (b x).eval 0 + (b x).eval 1 = a.eval x)
    (accept : Finset (F × F))
    (endpoints : ∀ t ∈ accept, (b t.1).eval t.2 =
      ∑ i ∈ s, project4 t.1 t.2 (w i) * project4 t.1 t.2 (v i)) :
    bound (Q F) 4 accept := by
  let ex := univ.filter (fun x => a.eval x = (first s w v).eval x)
  have ne : a ≠ first s w v := by
    intro eq
    apply bad
    rw [← root,eq,start]
  have deg := degrees s w v
  have small := degreeTwo a _ da deg.1 ne ex (fun _ hx => (mem_filter.mp hx).2)
  refine Suffix.join accept ex _ 2 2 small ?_
  intro x hx
  have nb : b x ≠ last s w v x := by
    intro eq
    apply hx
    refine mem_filter.mpr ⟨mem_univ _,?_⟩
    rw [← mid x,eq,step]
  refine degreeTwo _ _ (db x) (deg.2 x) nb _ ?_
  intro y hy
  rw [endRead]
  exact endpoints (x,y) (mem_filter.mp hy).2

/--
id: F1087
from: [I0182, F1026, F1084, F1086]
keywords: [shared point, raw query and key, linear planes, soundness]

Using the same two draws for the raw-plane comparison and linear scalar costs at most four units for their joint check.
-/
theorem joint (s : Finset I) (w v : I → Quad F) (l : F) (shown trueRaw : J → Quad F)
    (bad : (∃ j, shown j ≠ trueRaw j) ∨ l ≠ total s w v)
    (a : F[X]) (b : F → F[X])
    (da : a.natDegree ≤ 2) (db : ∀ x, (b x).natDegree ≤ 2)
    (root : a.eval 0 + a.eval 1 = l)
    (mid : ∀ x, (b x).eval 0 + (b x).eval 1 = a.eval x)
    (accept : Finset (F × F))
    (prior : ∀ t ∈ accept, ∀ j, project4 t.1 t.2 (shown j) = project4 t.1 t.2 (trueRaw j))
    (endpoints : ∀ t ∈ accept, (b t.1).eval t.2 =
      ∑ i ∈ s, project4 t.1 t.2 (w i) * project4 t.1 t.2 (v i)) :
    bound (Q F) 4 accept := by
  rcases bad with ⟨j,bad⟩|bad
  · exact ComparisonRisk.grow _ (raw _ _ bad accept (fun t ht => prior t ht j)) (by decide)
  exact linear s w v l bad a b da db root mid accept endpoints

/--
id: F1088
from: [I0182]
keywords: [counterexample, challenge order, multilinear projection]

Selecting the raw entries after seeing the high coordinate admits a nonzero tuple with zero projection.
-/
theorem chosenAfter (x y : ℚ) :
    project4 x y ((x,x-1),(x,x-1)) = 0 ∧ ((x,x-1),(x,x-1)) ≠ ((0,0),(0,0)) := by
  constructor
  · unfold project4 fold2 mix
    ring
  · intro h
    have a := congrArg (fun v : Quad ℚ => v.1.1) h
    have b := congrArg (fun v : Quad ℚ => v.1.2) h
    simp at a b
    linarith

def saving (w : ℕ) := (28*w - (28*24 + 5 + 28*((w-24)/4))) * 16

/--
id: F1089
from: [I0182]
keywords: [Qwen3-0.6B, proof size, terminal elements]

The predicted reduction in arithmetic bytes at the three supported attention widths excludes any change in the PCS encoding.
-/
theorem sizes : saving 124 = 33520 ∧ saving 136 = 37552 ∧ saving 184 = 53680 := by decide

end Akita.LinearPlanes
