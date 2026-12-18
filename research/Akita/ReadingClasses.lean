import Akita.Recovery
import Mathlib.Data.Int.GCD
import Mathlib.Tactic.Ring

/-! I0661. The query is chosen after the summary. All equalities in
this file concern exact outputs on the given domain. -/
namespace Akita.ReadingClasses
open Function

variable {X A Q Y Z : Type*}

/--
id: F4521
from: [I0661, F0004, E04711]
keywords: [complete invariant, exact query family, factorization, sufficient information]

It suffices to retain any complete invariant of the response vector.
The state may distinguish more inputs and need not be linear.
-/
theorem sufficient (state : X → A) (read : Q → X → Y) (label : X → Z)
    (same : ∀ x y, (∀ q, read q x = read q y) ↔ label x = label y) :
    (∀ q, FactorsThrough (read q) state) ↔ FactorsThrough label state :=
  ⟨fun h x y he => (same x y).mp (fun q => h q he),
   fun h q x y he => (same x y).mpr (h he) q⟩

/--
id: F4522
from: [I0661, F0003, F0004, F4521, E04711]
keywords: [state alphabet, exact separation, arbitrary decoder, attainable labels]

The alphabet must accommodate the attainable labels, even if a
representative of each label is never requested explicitly.
-/
theorem capacity (read : Q → X → Y) (label : X → Z) (alphabet : Type*)
    (same : ∀ x y, (∀ q, read q x = read q y) ↔ label x = label y) :
    (∃ state : X → alphabet, ∀ q, FactorsThrough (read q) state) ↔
      Nonempty (Set.range label ↪ alphabet) := by
  classical
  constructor
  · rintro ⟨state,h⟩
    have pre (z : Set.range label) : ∃ x, label x = z.val := z.property
    choose x hx using pre
    have sep (a b : Set.range label)
        (eq : ∀ q, read q (x a) = read q (x b)) : a = b :=
      Subtype.ext ((hx a).symm.trans (((same _ _).mp eq).trans (hx b)))
    have inj := (all_reads_iff (fun z => state (x z))
      (fun q z => read q (x z)) sep).mp (fun q _ _ eq => h q eq)
    exact ⟨⟨_,inj⟩⟩
  · rintro ⟨f⟩
    refine ⟨fun x => f ⟨label x,x,rfl⟩,(sufficient _ _ label same).mpr ?_⟩
    exact fun _ _ eq => congrArg Subtype.val (f.injective eq)

def readAt (g d : Q → ℤ) (q : Q) (e : ℤ) := (e+g q)/d q
def reachable (g d : Q → ℤ) (t : ℤ) := ∃ q k, t = k*d q-g q

/--
id: F4523
from: [I0661, F0004, E04711]
keywords: [reachable threshold, signed division, quotient fiber, arbitrary query set]

A prospective integer threshold matters precisely when a query
can move it to an exact multiple of its positive divisor.
-/
theorem cuts (g d : Q → ℤ) (pos : ∀ q, 0 < d q) (x y : ℤ) :
    (∀ q, readAt g d q x = readAt g d q y) ↔
      ∀ t, reachable g d t → (t ≤ x ↔ t ≤ y) := by
  have test (q : Q) (k z : ℤ) : k*d q-g q ≤ z ↔ k ≤ readAt g d q z := by
    rw [readAt,Int.le_ediv_iff_mul_le (pos q),sub_le_iff_le_add]
  constructor
  · rintro h _ ⟨q,k,rfl⟩
    rw [test,test,h q]
  · intro h q
    have eq (k : ℤ) : k ≤ readAt g d q x ↔ k ≤ readAt g d q y := by
      rw [← test,← test]
      exact h _ ⟨q,k,rfl⟩
    exact le_antisymm ((eq _).mp le_rfl) ((eq _).mpr le_rfl)

/--
id: F4524
from: [I0661, F4523, E04710]
keywords: [Bézout identity, arithmetic progression, accessible boundary, common divisor]

For every signed multiple of a fixed coefficient, the cut set is
exactly the multiples of the gcd, including when the coefficient is zero.
-/
theorem multiples (g d t : ℤ) :
    reachable (fun h => g*h) (fun _ => d) t ↔ (Int.gcd g d : ℤ) ∣ t := by
  constructor
  · rintro ⟨h,k,rfl⟩
    exact dvd_sub (dvd_mul_of_dvd_right (Int.gcd_dvd_right g d) k)
      (dvd_mul_of_dvd_left (Int.gcd_dvd_left g d) h)
  · rintro ⟨j,rfl⟩
    refine ⟨-Int.gcdA g d*j,Int.gcdB g d*j,?_⟩
    rw [Int.gcd_eq_gcd_ab]
    ring

/--
id: F4525
from: [I0661, F4523, F4524]
keywords: [Euclidean quotient, exact equivalence class, future shift, rounding invariance]

The observable part is precisely the high word at the gcd radix.
The hidden input can include an arbitrary common bias.
-/
theorem quotient (g d x y : ℤ) (hd : 0 < d) :
    (∀ h : ℤ, (x+g*h)/d = (y+g*h)/d) ↔
      x/(Int.gcd g d : ℤ) = y/(Int.gcd g d : ℤ) := by
  let c := (Int.gcd g d : ℤ)
  have hc : 0 < c := by
    dsimp [c]
    exact_mod_cast Int.gcd_pos_of_ne_zero_right g hd.ne'
  rw [show (∀ h : ℤ, (x+g*h)/d = (y+g*h)/d) ↔
      ∀ t, c ∣ t → (t ≤ x ↔ t ≤ y) from by
    simpa only [readAt,multiples,c] using cuts (fun h => g*h) (fun _ => d) (fun _ => hd) x y]
  have le (k z : ℤ) : c*k ≤ z ↔ k ≤ z/c := by rw [mul_comm,Int.le_ediv_iff_mul_le hc]
  constructor
  · intro h
    have e (k : ℤ) : k ≤ x/c ↔ k ≤ y/c := by
      rw [← le,← le]
      exact h _ (dvd_mul_right _ _)
    exact le_antisymm ((e _).mp le_rfl) ((e _).mpr le_rfl)
  · rintro eq _ ⟨k,rfl⟩
    rw [le,le]
    exact iff_of_eq (congrArg (fun v => k ≤ v) eq)

/--
id: F4526
from: [I0661, F4522, F4525]
keywords: [minimum alphabet, admissible errors, future integer query, nonlinear state]

There is no obligation to store an unreachable high word. The
lower bound assumes every query h is available for every hidden input.
-/
theorem minimum (e : X → ℤ) (g d : ℤ) (hd : 0 < d) (alphabet : Type*) :
    (∃ state : X → alphabet,
      ∀ h : ℤ, FactorsThrough (fun x => (e x+g*h)/d) state) ↔
      Nonempty (Set.range (fun x => e x/(Int.gcd g d : ℤ)) ↪ alphabet) :=
  capacity (fun h x => (e x+g*h)/d) _ alphabet (fun _ _ => quotient _ _ _ _ hd)

/--
id: F4527
from: [I0661, F1611, F2015, E04710]
keywords: [nested floor, coarse word, low digit deletion, signed integer bias]

Sufficiency only requires a common positive factor. An aligned
contribution moves outside the first division exactly.
-/
theorem coarse (e h c d : ℤ) (hc : 0 < c) :
    (e+c*h)/(c*d) = (e/c+h)/d := by
  rw [← Int.ediv_ediv_of_nonneg hc.le,Int.add_mul_ediv_left _ _ hc.ne']

/--
id: F4528
from: [I0661, F4527, E04709, E04710]
keywords: [exact branch elimination, rounding cell, constant quotient, low digit]

An entire computation can be removed whenever only this rounded
consumer is needed and both bounds fall in a common coarse cell.
-/
theorem drop (e h c d L U j : ℤ) (hc : 0 < c)
    (band : L ≤ e ∧ e ≤ U) (lo : L/c = j) (hi : U/c = j) :
    (e+c*h)/(c*d) = (j+h)/d := by
  have same : e/c = j := le_antisymm ((Int.ediv_le_ediv hc band.2).trans_eq hi)
    (lo.symm.trans_le (Int.ediv_le_ediv hc band.1))
  rw [coarse e h c d hc,same]

end Akita.ReadingClasses
