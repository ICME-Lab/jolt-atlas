import Akita.Entry
import Akita.CounterMixer
import Akita.RoundPrices

/-! I0219. A selected coefficient in the model check can depend on the
last row challenge and time, or on digits, or be a scalar. It has to be
selected before the coins in question. Other coefficients may be arbitrary
functions of this prefix, fixed before the independent tag coordinates. -/
namespace Akita.EntryPrices
open Finset RowCheck Suffix
noncomputable section
variable {F I A B : Type*} [Field F] {n m k a : ℕ}

def project (e : Row n → F) (x : V F n) := ∑ i, e i * eqWeight x i

/--
id: F1483
from: [I0219, F0171]
keywords: [multilinear restriction, Boolean completion, nonzero projection]

Retaining the suffix of a wrong entry gives one nonzero section before the prefix is sampled.
-/
theorem completion (e : Row n → Row m → F) (i : Row n) (j : Row m) :
    project (fun r => e r j) (fun t => if i t then 1 else 0) = e i j := by
  simp [project, corner]

/--
id: F1484
from: [I0219, F0172]
keywords: [multilinear extension, axis split, partial contraction]

A blockwise restriction evaluates the original ordered multilinear table.
-/
theorem split (e : Row (n+m) → F) (x : V F n) (y : V F m) :
    project e (Fin.append x y) =
      project (fun j => project (fun i => e (Fin.append i j)) x) y := by
  unfold project
  rw [← Equiv.sum_comp (Fin.appendEquiv n m), Fintype.sum_prod_type]
  simp_rw [sum_mul]
  rw [sum_comm]
  refine sum_congr rfl fun j _ => sum_congr rfl fun i _ => ?_
  change e (Fin.append i j) * eqWeight (Fin.append x y) (Fin.append i j) = _
  rw [mul_assoc]
  unfold eqWeight
  rw [Fin.prod_univ_add]
  simp only [Fin.append_left, Fin.append_right]

/--
id: F1485
from: [I0219, F0114, F1484]
keywords: [gate projection, repeated values, unused coordinates]

Repeating each gate section along unused high bits keeps the same evaluation.
-/
theorem repeatHigh (e : Row n → F) (x : V F n) (y : V F m) :
    project (fun j : Row (n+m) => e (fun i => j (Fin.castAdd m i))) (Fin.append x y) =
      project e x := by
  rw [split]
  simp only [Fin.append_left]
  exact (neg_add_eq_zero.mp (cancellation (project e x) y)).symm

/--
id: F1486
from: [I0219, F1483]
keywords: [adaptive choice, counterexample, coordinate reuse]

A different affine function selected after each draw can always vanish there.
-/
theorem after (x : F) : (x ≠ 0 ∨ x-1 ≠ 0) ∧ (1-x)*x + x*(x-1) = 0 := by
  refine ⟨?_, by ring⟩
  by_cases e : x = 0
  · exact Or.inr (by simp [e])
  exact Or.inl e

section Counting
variable [Fintype F] [DecidableEq F] [Fintype A] [Fintype B]

/--
id: F1487
from: [I0219, F0976]
keywords: [Schwartz-Zippel, multilinear restriction, uniform marginal]

The complete loss of one fixed nonzero section costs its arity in field units.
-/
theorem oneBlock (e : Row n → F) (i : Row n) (bad : e i ≠ 0)
    (order : A ≃ V F n) (s : Finset A) (hit : ∀ x ∈ s, project e (order x) = 0) :
    bound (Q F) n s := by
  have h := MultipleRoots.rootRisk e i bad univ
  rw [Fintype.piFinset_univ, card_univ] at h
  have prod := (div_le_div_iff₀ (by positivity) (by positivity)).mp h
  let z := univ.filter fun x : V F n => project e x = 0
  have estimate : z.card * Fintype.card F ≤ n * Fintype.card F ^ n := by
    unfold z project V
    exact_mod_cast prod
  have le : s.card ≤ z.card := card_le_card_of_injOn order
    (fun x hx => mem_filter.mpr ⟨mem_univ _, hit x hx⟩) order.injective.injOn
  unfold bound Q
  rw [Fintype.card_congr order]
  unfold V
  rw [Fintype.card_fun, Fintype.card_fin]
  exact (Nat.mul_le_mul_right _ le).trans estimate

/--
id: F1488
from: [I0219, F1483, F1484, F1487]
keywords: [prefix, surviving witness, shared time, partial assignment]

The number of future Boolean completions and of other tables does not enter the cost of losing all of them.
-/
theorem lose (e : I → Row (n+m) → F) (i : I) (r : Row n) (t : Row m)
    (bad : e i (Fin.append r t) ≠ 0) (s : Finset (V F n))
    (hit : ∀ x ∈ s, ∀ j : I, ∀ u : Row m, project (fun p => e j (Fin.append p u)) x = 0) :
    bound (Q F) n s :=
  oneBlock (fun p => e i (Fin.append p t)) r bad (Equiv.refl _) s fun x hx => hit x hx i t

variable [DecidableEq A] [DecidableEq B]

omit [DecidableEq A] [DecidableEq B] in
/--
id: F1489
from: [I0219, F0534]
keywords: [uniform product, projection, conditional counting]

Additional coordinates cannot enlarge a bound on a necessary fixed first event.
-/
theorem first (s : Finset (A × B)) (rare : Finset A) {q b : ℕ}
    (small : bound q b rare) (hit : ∀ z ∈ s, z.1 ∈ rare) :
    bound q b s := by
  classical
  have sub : s ⊆ rare ×ˢ univ := fun z hz => mem_product.mpr ⟨hit z hz, mem_univ _⟩
  unfold bound at *
  calc
    _ ≤ (rare ×ˢ (univ : Finset B)).card * q := Nat.mul_le_mul_right _ (card_le_card sub)
    _ = rare.card * q * Fintype.card B := by rw [card_product, card_univ]; ring
    _ ≤ b * Fintype.card A * Fintype.card B := Nat.mul_le_mul_right _ small
    _ = _ := by rw [Fintype.card_prod, mul_assoc]

abbrev Tape (F : Type*) (n m : ℕ) := (F × V F n) × V F m

-- A surviving embedding discrepancy is a quadratic difference at the
-- last row round. The other alternatives select one fixed coefficient.
inductive Fault (v : Tape F n m → I → F) : Prop
  | embedding (i : I) (p r : Polynomial F) (a : F)
      (pc : p.natDegree ≤ 2) (rc : r.natDegree ≤ 2)
      (one : p.eval 1 = a - p.eval 0) (bad : a ≠ r.eval 0 + r.eval 1)
      (form : ∀ x, v x i = p.eval x.1.1 - r.eval x.1.1)
  | matrix (i : I) (e : Row (n+1) → F) (j : Row (n+1)) (bad : e j ≠ 0)
      (form : ∀ x, v x i = project e (Fin.cons x.1.1 x.1.2))
  | digit (i : I) (e : Row m → F) (j : Row m) (bad : e j ≠ 0)
      (form : ∀ x, v x i = project e x.2)
  | scalar (i : I) (b : F) (bad : b ≠ 0) (form : ∀ x, v x i = b)

/--
id: F1490
from: [I0219, F0614, F0615, F1459, F1487, F1489]
keywords: [joint response, shared row, time point, digit point, simultaneous repair]

A single fixed discrepancy bounds the event that every coefficient disappears. No independence of the coefficients is assumed.
-/
theorem joint (v : Tape F n m → I → F) (bad : Fault v) (s : Finset (Tape F n m))
    (hit : ∀ x ∈ s, ∀ i, v x i = 0) :
    bound (Q F) (max 2 (max (n+1) m)) s := by
  cases bad with
  | embedding i p r a pc rc one wrong form =>
    let roots := univ.filter fun x : F => p.eval x = r.eval x
    have h : roots.card ≤ 2 := RoundPrices.compressed p r a roots pc rc one wrong
      (fun _ h => (mem_filter.mp h).2)
    have sm : bound (Q F) 2 roots := Nat.mul_le_mul_right _ h
    apply Entry.weaker (i := 2) _ (le_max_left _ _)
    refine first s (roots ×ˢ univ) (first _ roots sm (fun _ h => (mem_product.mp h).1)) ?_
    intro x hx
    exact mem_product.mpr ⟨mem_filter.mpr ⟨mem_univ _, sub_eq_zero.mp ((form x).symm.trans
      (hit x hx i))⟩, mem_univ _⟩
  | matrix i e j nz form =>
    let z := univ.filter fun x : F × V F n => project e (Fin.cons x.1 x.2) = 0
    have small : bound (Q F) (n+1) z :=
      oneBlock e j nz (Fin.consEquiv (fun _ => F)) z (fun _ h => (mem_filter.mp h).2)
    exact Entry.weaker (first s z small (fun x hx =>
      mem_filter.mpr ⟨mem_univ _, (form x).symm.trans (hit x hx i)⟩)) (by omega)
  | digit i e j nz form =>
    apply Entry.weaker (i := m) _ (by omega)
    apply Entry.sections
    intro x
    exact oneBlock e j nz (Equiv.refl _) _ fun y hy =>
      (form (x,y)).symm.trans (hit (x,y) (by simpa only [sectionAt, mem_filter, mem_univ, true_and] using hy) i)
  | scalar i b nz form =>
    have empty : s = ∅ := eq_empty_iff_forall_notMem.mpr fun x hx =>
      nz ((form x).symm.trans (hit x hx i))
    simp [empty, bound]

open CounterMixer
variable [Fintype I]

def short (tag : I ↪ Address k a) (e : I → F) (d : F) (t : V F ((a+0)*k)) :=
  MvPolynomial.eval (t ∘ layout) (mix d (pack tag (fun i (_ : Address k 0) => e i)))

/--
id: F1491
from: [I0219, F1455]
keywords: [tensor tags, spare address, scalar separation, finite counting]

A constant row in the tag construction requires no row draw.
-/
theorem shortBound (tag : I ↪ Address k a) (spare : ∃ j, ∀ i, tag i ≠ j)
    (e : I → F) (d : F) (bad : ∃ i, e i ≠ 0)
    (s : Finset (V F ((a+0)*k))) (hit : ∀ t ∈ s, short tag e d t = 0) :
    bound (Q F) a s := by
  obtain ⟨i, hi⟩ := bad
  have h := packedRisk tag spare d (fun i (_ : Address k 0) => e i)
    (Or.inr ⟨i, (fun _ => none), hi⟩) univ
  rw [Fintype.piFinset_univ, card_univ] at h
  have prod := (div_le_div_iff₀ (by positivity) (by positivity)).mp h
  let z := univ.filter fun t => short tag e d t = 0
  have le : s.card ≤ z.card := card_le_card fun t ht => mem_filter.mpr ⟨mem_univ _, hit t ht⟩
  have estimate : z.card * Fintype.card F ≤ (a+0) * Fintype.card F ^ ((a+0)*k) := by
    unfold z short V
    exact_mod_cast prod
  unfold bound Q V
  rw [Fintype.card_fun, Fintype.card_fin]
  exact (Nat.mul_le_mul_right _ le).trans estimate

omit [Fintype I] in
/--
id: F1492
from: [I0219, F0534, F1490]
keywords: [adaptive continuation, conditional loss, coefficient test]

After fixing the prefix, the next check need only separate a nonzero vector. Its offset and all other coefficients can already depend on the prefix.
-/
theorem follow (v : Tape F n m → I → F) (bad : Fault v) (s : Finset (Tape F n m × A))
    (next : ∀ x, (∃ i, v x i ≠ 0) → bound (Q F) a (sectionAt s x)) :
    bound (Q F) (max 2 (max (n+1) m) + a) s := by
  classical
  let vanish := univ.filter fun x => ∀ i, v x i = 0
  refine Suffix.join s vanish _ _ _ (joint v bad vanish (fun _ h => (mem_filter.mp h).2)) ?_
  intro x h
  apply next x
  by_contra! all
  exact h (mem_filter.mpr ⟨mem_univ _, all⟩)

/--
id: F1493
from: [I0219, F1491, F1492]
keywords: [compressed tags, model entry, shared challenges, joint loss]

The bound covers one contiguous vector ending in the short tags.
-/
theorem tensorEntry (v : Tape F n m → I → F) (bad : Fault v)
    (tag : I ↪ Address k a) (spare : ∃ j, ∀ i, tag i ≠ j)
    (d : Tape F n m → F) (s : Finset (Tape F n m × V F ((a+0)*k)))
    (hit : ∀ z ∈ s, short tag (v z.1) (d z.1) z.2 = 0) :
    bound (Q F) (max 2 (max (n+1) m) + a) s := by
  refine follow v bad s ?_
  exact fun x hx => shortBound tag spare (v x) (d x) hx _ fun y hy =>
    hit (x,y) (by simpa only [sectionAt, mem_filter, mem_univ, true_and] using hy)

/--
id: F1494
from: [I0219, F0945, F1492]
keywords: [independent tags, model entry, arbitrary offset]

One independent field coefficient per relation gives a separate control.
-/
theorem independentEntry [DecidableEq I] (v : Tape F n m → I → F) (bad : Fault v)
    (d : Tape F n m → F) (s : Finset (Tape F n m × (I → F)))
    (hit : ∀ z ∈ s, d z.1 + AffineBatch.form (v z.1) z.2 = 0) :
    bound (Q F) (max 2 (max (n+1) m) + 1) s := by
  refine follow v bad s ?_
  intro x hx
  obtain ⟨i, nz⟩ := hx
  exact Reciprocals.affine (d x) (v x) i nz _ fun y hy => hit (x,y) (by simpa only [sectionAt, mem_filter, mem_univ, true_and] using hy)

end Counting

/--
id: F1495
from: [I0219, F1463]
keywords: [adaptive stamp, attention projection, residual projection, continuation]

Two scalars sent after the tags can repair a genuine nonzero residual only by creating an incorrect stamp.
-/
theorem stamps (z c r h r' h' : F) (nz : z ≠ 0) (next : z + c*((r'-r)+(h'-h)) = 0) :
    r' ≠ r ∨ h' ≠ h := by
  by_contra! ok
  simp [ok.1, ok.2, nz] at next

/--
id: F1496
from: [I0219, F0623, F1493, F1494]
keywords: [Q10, entry cost, full vocabulary, tag allocation, transcript]

The digit and gate checks use disjoint tags. The maximal joint projection loss at the last row coin is 24, before the final tag test.
-/
theorem prefixSize :
    let d := (28*42*1024+149*9*1001+16383)/16384
    let panels := (1024+26)/27
    let tags := 28*12+149+1001+1+d+1+panels*9*23
    d = 156 ∧ panels = 38 ∧ tags = 9510 ∧ tags + 1 ≤ 4^7 ∧
      max 2 (max (10+1) 24) + 7 = 31 ∧ max 2 (max (10+1) 24) + 1 = 25 := by decide

end
end Akita.EntryPrices
