import Akita.WorkCurve

/-! I0607. A sufficient linear SNARK work comparison. W is the
budget before one final packet. A statement for one W is a single
point on the curve. Shared failures have their own allowance. -/
namespace Akita.WorkLevel
open Finset Suffix TwoOwners WorkPasses WorkCurve
noncomputable section
variable {Ω : Type*} [Fintype Ω] [DecidableEq Ω] {q w s d k D : ℕ}

omit [DecidableEq Ω] in
/--
id: F4080
from: [I0607]
keywords: [time-success ratio, query exponent, residual probability, work normalization]

At W = 2ᵗ, a linear s-bit comparison is exactly a residual
probability exponent s−t when t ≤ s.
-/
theorem residual (a : Finset Ω) {t : ℕ} (h : t ≤ s) :
    bound (2^s) (2^t) a ↔ bound (2^(s-t)) 1 a := by
  have eq : (2:ℕ)^s = 2^t * 2^(s-t) := by rw [← pow_add,Nat.add_sub_of_le h]
  unfold bound
  rw [eq,mul_left_comm,one_mul]
  exact Nat.mul_le_mul_left_iff (by positivity)

/--
id: F4081
from: [I0607, F4065, F4079]
keywords: [linear work comparison, common error, positive budget, verifier completion]

Combine an additive short-path price with a separate linear
allowance for other failures at any positive work budget.
-/
theorem threshold (bad common : Finset Ω) (pos : 0 < q) (hw : 1 ≤ w)
    (core : bound (q*2^153) (d*w*2^153+q) (bad \ common))
    (other : bound q (k*w) common)
    (budget : d+k ≤ D) (capacity : (D*2^153+q)*2^s ≤ q*2^153) :
    bound (2^s) w bad := by
  have sum : bound (q*2^153) ((D*2^153+q)*w) bad := by
    have sub : bad ⊆ (bad \ common) ∪ common := by
      intro x hx
      by_cases h : x ∈ common
      · exact mem_union_right _ h
      · exact mem_union_left _ (mem_sdiff.mpr ⟨hx,h⟩)
    unfold bound at *
    refine (Nat.mul_le_mul_right _ ((card_le_card sub).trans (card_union_le _ _))).trans ?_
    rw [add_mul,← mul_assoc common.card]
    refine (Nat.add_le_add core (Nat.mul_le_mul_right _ other)).trans ?_
    have fixed : q ≤ q*w := by simpa using Nat.mul_le_mul_left q hw
    calc
      _ = (((d+k)*2^153)*w + q)*Fintype.card Ω := by ring
      _ ≤ _ := (Nat.mul_le_mul_right (Fintype.card Ω) (Nat.add_le_add
        (Nat.mul_le_mul_right w (Nat.mul_le_mul_right _ budget)) fixed)).trans
          (le_of_eq (by ring))
  exact LaneBudget.reprice bad (by positivity) sum (by
    rw [mul_right_comm, mul_comm _ w]
    exact Nat.mul_le_mul_left w capacity)

/--
id: F4082
from: [I0607, F4074, F4079, F4081]
keywords: [conditional soundness, single transcript, full curve, work factor, one packet]

Sufficient single-lane interface for a work target at arbitrary
positive W. The price includes every obligation assigned to an
address. Bad outcomes outside this interface must be covered by
the explicit common allowance.
-/
theorem certified {H K J : Type*} [Fintype H] [DecidableEq H]
    [Fintype K] [DecidableEq K] [Fintype J] [DecidableEq J]
    {P R : ℕ → Finset Ω} {view : ℕ → Ω → H} {later : ℕ → Ω → K}
    {r c : ℕ} (hw : 1 ≤ w)
    (A : Attempts P view 2048) (B : Attempts R later 77)
    (E G : ℕ → Finset Ω) (v : ℕ → Ω → J)
    (C bad common : Finset Ω) (le : r ≤ d)
    (tag : ∀ i < w, ∀ x ∈ G i, ∀ y, v i y = v i x → y ∈ G i)
    (price : ∀ i < w, ∀ h, ((E i).filter fun x => v i x = h).card * fieldSize ≤
      (if ∃ x ∈ G i, v i x = h then r else d) *
        (univ.filter fun x => v i x = h).card)
    (completion : C.card*fieldSize ≤ c*(large G w).card)
    (debit : c ≤ (d-r)*2048)
    (covered : (bad \ common) ∩ large G w ⊆ (range w).biUnion E ∪ C)
    (short : ∀ x ∈ bad \ common, x ∉ large G w → ∃ t, 1100 ≤ passes P 2048 x + t ∧
      ∀ i < t, x ∈ R i)
    (other : bound fieldSize (k*w) common)
    (budget : d+k ≤ D) (capacity : (D*2^153+fieldSize)*2^s ≤ fieldSize*2^153) :
    bound (2^s) w bad := by
  exact threshold bad common (by decide : 0 < fieldSize) hw
    (single A B E G C _ (fun i hi => slot _ _ (v i) le (tag i hi) (price i hi))
      completion debit covered short) other budget capacity

/--
id: F4083
from: [I0607, F4082]
keywords: [integer capacity, work threshold, field units, completion slack]

Exact ceilings for the rate numerator including the short-path
allowance. The final clauses check two completion screens.
-/
theorem levels :
    let q := fieldSize
    (15*2^153+q)*2^124 ≤ q*2^153 ∧ q*2^153 < (16*2^153+q)*2^124 ∧
    (31*2^153+q)*2^123 ≤ q*2^153 ∧ q*2^153 < (32*2^153+q)*2^123 ∧
    (255*2^153+q)*2^120 ≤ q*2^153 ∧ q*2^153 < (256*2^153+q)*2^120 ∧
    (268435455*2^153+q)*2^100 ≤ q*2^153 ∧ q*2^153 < (268435456*2^153+q)*2^100 ∧
    16593+1217 ≤ (10-1)*2048 ∧
    16593+1217*154 ≤ (255-154)*2048 ∧ (255-155)*2048 < 16593+1217*155 ∧
    16593+2*246 ≤ (255-246)*2048 ∧ (255-247)*2048 < 16593+2*247 := by
  decide

/--
id: F4084
from: [I0607]
keywords: [quadratic probability, time-success ratio, endpoint comparison, positive work]

For a nonnegative quadratic upper bound, checking a linear target
at the first and last positive budgets suffices for the whole
interval. This also covers a fixed completion cost.
-/
theorem endpoints (a b c z m : ℕ) (first : a+b+c ≤ z)
    (last : a*m*m+b*m+c ≤ z*m) (hw : 1 ≤ w) (wm : w ≤ m) :
    a*w*w+b*w+c ≤ z*w := by
  by_cases h : m = 1
  · have ew : w = 1 := by omega
    simpa [ew] using first
  obtain ⟨u,rfl⟩ := Nat.exists_eq_add_of_le hw
  obtain ⟨v,rfl⟩ := Nat.exists_eq_add_of_le wm
  apply Nat.le_of_mul_le_mul_left _ (show 0 < v+u by omega)
  calc
    _ ≤ _ + a*v*u*(v+u) := Nat.le_add_right _ _
    _ = v*(a+b+c) + u*(a*(1+u+v)*(1+u+v)+b*(1+u+v)+c) := by ring
    _ ≤ _ := (Nat.add_le_add (Nat.mul_le_mul_left v first)
      (Nat.mul_le_mul_left u last)).trans (le_of_eq (by ring))

end
end Akita.WorkLevel
