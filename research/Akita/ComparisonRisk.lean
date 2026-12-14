import Akita.LateResidues
import Akita.MultipleRoots

/-! I0179. One ideal comparison experiment. All products and rational
values in the hypotheses are actual evaluations. An error of a protocol
that is meant to establish an evaluation is a different event. -/
namespace Akita.ComparisonRisk
open Finset Polynomial Suffix

variable {A B J F I : Type*}

/--
id: F1026
from: [I0179]
keywords: [finite experiment, soundness budget, monotonicity]

Charging a larger number of field units preserves a bound.
-/
theorem grow (s : Finset A) [Fintype A] {q a b : ℕ}
    (h : bound q a s) (le : a ≤ b) : bound q b s :=
  h.trans (Nat.mul_le_mul_right _ le)

/--
id: F1027
from: [I0179]
keywords: [empty event, finite experiment, upper bound]

An impossible event fits any nonnegative budget.
-/
theorem none [Fintype B] (s : Finset B) (q n : ℕ) (h : ∀ b, b ∉ s) : bound q n s := by
  have z : s = ∅ := eq_empty_iff_forall_notMem.mpr h
  simp [bound,z]

variable [Fintype A] [DecidableEq A] [Fintype B] [DecidableEq B]

/--
id: F1028
from: [I0179, F0534, F1027]
keywords: [random tape, first false equality, adaptive continuation]

If the event forces a fixed early failure, arbitrary later choices do not increase its upper bound.
-/
theorem liftFirst (s : Finset (A × B)) (bad : Finset A) (q n : ℕ)
    (small : bound q n bad) (forces : ∀ x ∈ s, x.1 ∈ bad) : bound q n s := by
  rw [← Nat.add_zero n]
  refine Suffix.join s bad q n 0 small ?_
  intro x hx
  refine none _ _ _ fun b hb => hx ?_
  exact forces (x,b) (mem_filter.mp hb).2

/--
id: F1029
from: [I0179, F0534]
keywords: [adaptive sections, random tape, conditional probability]

A uniform conditional bound for every prefix gives the same bound for the entire event.
-/
theorem liftLast (s : Finset (A × B)) (q n : ℕ)
    (small : ∀ x, bound q n (sectionAt s x)) : bound q n s := by
  rw [← Nat.zero_add n]
  exact Suffix.join s ∅ q 0 n (by simp [bound]) fun x _ => small x

variable [Fintype F] [DecidableEq F]

def fiber (r : A → F) (z : F) := univ.filter (fun a => r a = z)

def flat (r : A → F) := ∀ z, bound (Q F) 1 (fiber r z)

/--
id: F1030
from: [I0179]
keywords: [uniform marginal, random tape, preimage count]

At most d exceptional field values of a uniform marginal cost at most d field units, including unused tape coordinates.
-/
theorem pull (r : A → F) (h : flat r) (points : Finset F) :
    bound (Q F) points.card (univ.filter (fun a => r a ∈ points)) := by
  have sub : univ.filter (fun a => r a ∈ points) ⊆ points.biUnion (fiber r) := by
    intro a ha
    exact mem_biUnion.mpr ⟨r a,(mem_filter.mp ha).2,mem_filter.mpr ⟨mem_univ _,rfl⟩⟩
  unfold bound
  calc
    _ ≤ (∑ z ∈ points, (fiber r z).card) * Q F :=
      Nat.mul_le_mul_right _ ((card_le_card sub).trans card_biUnion_le)
    _ = ∑ z ∈ points, (fiber r z).card * Q F := sum_mul _ _ _
    _ ≤ ∑ _z ∈ points, (1 * Fintype.card A) := sum_le_sum fun i _ => h i
    _ = _ := by simp

variable [Field F]

section Tape
variable [Fintype J] [DecidableEq J]

-- Uniform marginals can include completely independent unused coins.
omit [DecidableEq B] in
/--
id: F1031
from: [I0179]
keywords: [uniform challenge, finite product, fiber cardinality]

Every coordinate of an ideal vector of draws has uniform marginal, including in a product with arbitrary unused coins.
-/
theorem coordinate (j : J) :
    flat (fun a : (J → F) × B => a.1 j) := by
  let r := fun a : (J → F) × B => a.1 j
  intro z
  have same (y : F) : (fiber r z).card = (fiber r y).card := by
    refine card_bij (fun a _ => (fun i => a.1 i - z + y,a.2)) ?_ ?_ ?_
    · intro a ha
      have e : a.1 j = z := (mem_filter.mp ha).2
      exact mem_filter.mpr ⟨mem_univ _,by simp [r,e]⟩
    · intro a _ b _ eq
      ext i
      · have f := congrFun (congrArg Prod.fst eq) i
        simpa using f
      · have f := congrArg Prod.snd eq
        exact f
    · intro b hb
      have e : b.1 j = y := (mem_filter.mp hb).2
      refine ⟨((fun i => b.1 i - y + z),b.2),mem_filter.mpr ⟨mem_univ _,?_⟩,?_⟩
      · simp [r,e]
      · simp
  have whole : (∑ y : F, (fiber r y).card) = Fintype.card ((J → F) × B) := by
    simpa [fiber,eq_comm] using card_eq_sum_card_fiberwise (s := univ) (t := univ) (f := r)
      (fun a _ => mem_univ (r a)) |>.symm
  unfold bound
  change (fiber r z).card * Fintype.card F ≤ _
  rw [one_mul,← whole]
  simp_rw [← same]
  simp [Nat.mul_comm]
end Tape

/--
id: F1032
from: [I0179, F1026, F1028, F1030]
keywords: [polynomial identity, fixed discrepancy, marginal bound]

Any event requiring one particular false product equality to pass costs at most its degree cap. The later draws may be used arbitrarily.
-/
theorem early (s : Finset (A × B)) (r : A → F) (p t : F[X]) (n : ℕ)
    (fair : flat r) (dp : p.natDegree ≤ n) (dt : t.natDegree ≤ n) (bad : p ≠ t)
    (ok : ∀ x ∈ s, p.eval (r x.1) = t.eval (r x.1)) : bound (Q F) n s := by
  let points := univ.filter fun z => p.eval z = t.eval z
  have k : points.card ≤ n := by
    by_contra! many
    exact bad (eq_of_natDegree_lt_card_of_eval_eq' p t points
      (fun _ h => (mem_filter.mp h).2) (lt_of_le_of_lt (max_le dp dt) many))
  refine liftFirst s _ _ _ (grow _ (pull r fair points) k) ?_
  intro x hx
  exact mem_filter.mpr ⟨mem_univ _,mem_filter.mpr ⟨mem_univ _,ok x hx⟩⟩

omit [Fintype F] [DecidableEq F] in
/--
id: F1033
from: [I0179, F0884]
keywords: [binary multiplicities, dummy powers, cancellation]

A passed count equality at a nonzero shift supplies the ordinary early equality after the public powers are cancelled.
-/
theorem counted (p t : F[X]) (z : F) (k : ℕ) (hz : z ≠ 0)
    (ok : p.eval z * z^k = t.eval z * z^k) : p.eval z = t.eval z :=
  (Multiplicities.cancel _ _ _ _ hz).mp ok

omit [Field F] [Fintype F] in
/--
id: F1034
from: [I0179]
keywords: [rational identity, pole count, in-domain keys]

If every key belongs to the fixed table, the pole set is exactly its public domain.
-/
theorem known (s : Finset I) (u : I → F) (d : Finset F) (inside : ∀ i ∈ s, u i ∈ d) :
    LateResidues.poles s u d = d := by
  exact union_eq_right.mpr (image_subset_iff.mpr inside)

open LateResidues in
/--
id: F1035
from: [I0179, F0955, F1026, F1027, F1029, F1032]
keywords: [first false claim, adaptive sections, LogUp, conditional soundness]

A fixed family of early polynomial checks and a possibly adaptive late rational check share the larger of the two bounds. All evaluations are assumed correct. The late witnesses are fixed before the last two draws.
-/
theorem joint {p : ℕ} [CharP F p] (s : Finset (A × F × F))
    (r : J → A → F) (left right : J → F[X]) (a b : ℕ)
    (h : ∀ j, flat (r j)) (dl : ∀ j, (left j).natDegree ≤ a)
    (dr : ∀ j, (right j).natDegree ≤ a)
    (keys : Finset I) (d : Finset F) (u w : A → I → F) (c m : A → F → F) (e : F → F)
    (small : keys.card < p) (size : ∀ x, (poles keys (u x) d).card ≤ b)
    (ok : ∀ t ∈ s, ∀ j, (left j).eval (r j t.1) = (right j).eval (r j t.1))
    (off : ∀ t ∈ s, t.2.1 ∉ poles keys (u t.1) d)
    (rational : ∀ t ∈ s,
      (∑ i ∈ keys, (w t.1 i + t.2.2) / (t.2.1 - u t.1 i)) =
        ∑ y ∈ d, (c t.1 y + t.2.2 * m t.1 y) / (t.2.1 - y))
    (wrong : ∀ t ∈ s, (∃ j, left j ≠ right j) ∨
      (∃ i ∈ keys, u t.1 i ∉ d) ∨
      (∑ i ∈ keys, w t.1 i * e (u t.1 i)) ≠ ∑ y ∈ d, c t.1 y * e y) :
    bound (Q F) (max a b) s := by
  by_cases prior : ∃ j, left j ≠ right j
  · obtain ⟨j,hj⟩ := prior
    exact grow _ (early s (r j) _ _ a (h j) (dl j) (dr j) hj (fun t ht => ok t ht j)) (le_max_left _ _)
  refine liftLast s _ _ ?_
  intro x
  by_cases active : (sectionAt s x).Nonempty
  · obtain ⟨t,ht⟩ := active
    have bad := (wrong (x,t) (mem_filter.mp ht).2).resolve_left prior
    exact grow _ (LateResidues.risk keys (u x) (w x) small d (c x) (m x) e bad
      (sectionAt s x) (fun y hy => off (x,y) (mem_filter.mp hy).2)
      (fun y hy => rational (x,y) (mem_filter.mp hy).2)) ((size x).trans (le_max_right _ _))
  exact none _ _ _ (fun y hy => active ⟨y,hy⟩)

omit [DecidableEq F] [Fintype F] in
/--
id: F1036
from: [I0179]
keywords: [counterexample, challenge order, adaptive polynomial]

Choosing an early polynomial after seeing its coordinate can force an identity test on unequal polynomials to accept everywhere.
-/
theorem afterShift (z : F) : (X - C z : F[X]) ≠ 0 ∧ (X - C z : F[X]).eval z = 0 := by
  exact ⟨X_sub_C_ne_zero _,by simp⟩

def layer (t : ℕ) := 200 * 128 * t + 8 * t^2
def first (t k : ℕ) := (28 / k) * layer t + 12 * 1024 * t
def largest (t k slots : ℕ) :=
  max (max (first t k) (4 * 57 * 1024 * t)) (max (slots * t) (28 * 8 * t^2 + 65536))

/--
id: F1037
from: [I0179]
keywords: [Qwen3-0.6B, scalar histogram, range degree, pole count]

The largest early cap or late pole count for each of the three heights, including the normalization words in the first histogram.
-/
theorem widths :
    largest 64 1 16384 = 47579136 ∧
    largest 256 1 16384 = 201326592 ∧
    largest 1024 4 32768 = 254803968 ∧
    first 1024 1 = 981467136 ∧
    28 * 8 * 1024^2 + 65536 = 234946560 := by decide

/--
id: F1038
from: [I0179]
keywords: [quadratic extension, conditional security, field size, arithmetic budget]

At the largest height the ideal 100-bit budget has this exact integer slack. Combining all four histograms into one product would exceed it.
-/
theorem limit :
    let q := (2^64 - 59)^2
    let n := largest 1024 4 32768
    (n + 13631487) * 2^100 ≤ q ∧ q < (n + 13631488) * 2^100 ∧
      q < first 1024 1 * 2^100 := by decide

end Akita.ComparisonRisk
