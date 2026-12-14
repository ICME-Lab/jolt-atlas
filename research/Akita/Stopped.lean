import Akita.Causal
import Akita.WordFold
import Akita.RoundedRows

/-! From a batch of causal claims to a complete deterministic response.
EOS inside the supplied prefix is not a stop for the new generation. -/

namespace Akita.Stopped

open Causal Finset
variable {X Y : Type*}

def generate (step : ℕ → Layer X) (embed : Y → X) (pick : X → Y) (p n : ℕ)
    (initial : ℕ → Y) : ℕ → ℕ → Y
  | 0 => initial
  | j+1 =>
    let before := generate step embed pick p n initial j
    fun i => if i = p+j then pick (forward step (embed ∘ before) n (p+j-1)) else before i

/--
id: F0211
from: [I0090, F0186]
keywords: [causal replay, stopped generation, prefix stability]

Appending the next token cannot change an earlier input or output.
-/
theorem stable (step : ℕ → Layer X) (embed : Y → X) (pick : X → Y) (p n : ℕ)
    (initial : ℕ → Y) {j r i : ℕ} (l : j ≤ r) (early : i < p+j) :
    generate step embed pick p n initial r i = generate step embed pick p n initial j i := by
  induction r, l using Nat.le_induction with
  | base => rfl
  | succ k hk ih =>
    rw [generate]
    simpa only [if_neg (show i ≠ p+k by omega)] using ih

/--
id: F0212
from: [I0090, F0186, F0187, F0211]
keywords: [causal replay, stopped generation, batched predictions]

The unknown tail of the initial array is arbitrary. A batch of predictions
is equivalent to matching the actual prefix obtained after r decoding steps.
-/
theorem batch (step : ℕ → Layer X) (embed : Y → X) (pick : X → Y) (p n r : ℕ)
    (initial ids : ℕ → Y) (hp : 0 < p) (prompt : ∀ i < p, initial i = ids i) :
    (∀ j < r, pick (forward step (embed ∘ ids) n (p+j-1)) = ids (p+j)) ↔
    (∀ i < p+r, generate step embed pick p n initial r i = ids i) := by
  let g := generate step embed pick p n initial
  have one (j : ℕ) (h : ∀ i < p+j, g j i = ids i) :
      g (j+1) (p+j) = pick (forward step (embed ∘ ids) n (p+j-1)) := by
    have e := prefix_eq step (embed ∘ g j) (embed ∘ ids) n (p+j-1)
      (fun i hi => congrArg embed (h i (by omega)))
    change generate step embed pick p n initial (j+1) _ = _
    rw [generate]
    simpa only [if_pos rfl] using congrArg pick e
  constructor
  · intro claims
    induction r with
    | zero => exact prompt
    | succ r ih =>
      have prior := ih (fun j hj => claims j (by omega))
      intro i hi
      by_cases last : i = p+r
      · subst i
        exact (one r prior).trans (claims r (by omega))
      · exact (stable step embed pick p n initial (Nat.le_succ r) (by omega : i < p+r)).trans
          (prior i (by omega))
  · intro h j hj
    have cut (k : ℕ) (hk : k ≤ r) (i : ℕ) (hi : i < p+k) : g k i = ids i :=
      (stable step embed pick p n initial hk hi).symm.trans (h i (by omega))
    exact (one j (cut j (by omega))).symm.trans (cut (j+1) (by omega) (p+j) (by omega))

def firstStop (stop : Y) (p r : ℕ) (ids : ℕ → Y) : Prop :=
  0 < r ∧ ids (p+r-1) = stop ∧ ∀ i, p ≤ i → i < p+r-1 → ids i ≠ stop

/--
id: F0213
from: [I0090, F0212]
keywords: [causal replay, stopped generation, response boundary]

Checking the response boundary alongside all batch claims certifies the
first generated stop, even when the prompt itself contains the stop ID.
-/
theorem complete (step : ℕ → Layer X) (embed : Y → X) (pick : X → Y) (p n r : ℕ)
    (initial ids : ℕ → Y) (stop : Y) (hp : 0 < p) (prompt : ∀ i < p, initial i = ids i) :
    ((∀ j < r, pick (forward step (embed ∘ ids) n (p+j-1)) = ids (p+j)) ∧ firstStop stop p r ids) ↔
    ((∀ i < p+r, generate step embed pick p n initial r i = ids i) ∧
      firstStop stop p r (generate step embed pick p n initial r)) := by
  rw [batch step embed pick p n r initial ids hp prompt]
  apply and_congr_right
  intro eqs
  unfold firstStop
  apply and_congr_right
  intro hr
  rw [eqs (p+r-1) (by omega)]
  apply and_congr_right
  intro _
  refine forall_congr' fun i => forall_congr' fun _ => forall_congr' fun hi => ?_
  rw [eqs i (by omega)]

/--
id: F0214
from: [I0091, F0167, F0168]
keywords: [batched sumcheck, range check, nonnegative penalty]

The four short tables have independent range tags and one common
nonnegative width and padding check. The sum still has no modular wrap.
-/
theorem penalties {I : Type*} (s : Finset I) (n : s.card ≤ 4*2^24)
    (k : I → Octal.Kind) (x : I → ℤ) (h : ∀ i ∈ s, RoundTie.box (x i)) :
    ∑ i ∈ s, (Octal.penalty (k i) (x i) : ZMod RoundTie.P) = 0 ↔
      ∀ i ∈ s, Octal.legal (k i) (x i) := by
  let q (i : I) := Octal.penalty (k i) (x i)
  have each (i) (hi : i ∈ s) := Octal.cost (k i) (x i) (h i hi)
  have pos : ∀ i ∈ s, 0 ≤ q i := fun i hi => (each i hi).1.1
  have cap : |∑ i ∈ s, q i| ≤ 2^30 := by
    rw [abs_of_nonneg (sum_nonneg pos)]
    calc
      _ ≤ ∑ _ ∈ s, (16:ℤ) := sum_le_sum fun i hi => (each i hi).1.2
      _ = (s.card:ℤ)*16 := by simp
      _ ≤ _ := by omega
  rw [← Int.cast_sum]
  constructor
  · intro eq i hi
    have zero : ∑ i ∈ s, q i = 0 :=
      Parity.no_wrap (p := RoundTie.P) cap (by norm_num) (by decide)
        (by simpa only [Int.cast_zero] using eq)
    exact (each i hi).2.mp ((sum_eq_zero_iff_of_nonneg pos).mp zero i hi)
  · intro good
    have all : ∑ i ∈ s, Octal.penalty (k i) (x i) = 0 :=
      sum_eq_zero fun i hi => (each i hi).2.mpr (good i hi)
    rw [all, Int.cast_zero]

/--
id: F0215
from: [I0091, F0206, F0208]
keywords: [batched sumcheck, range check, shared selector]

The common selector lets the prover aggregate tagged histograms
before the range evaluations. Tags must still weight their own tables.
-/
theorem share {B K A : Type*} [Fintype B] [Fintype K] [Field A]
    (tag : B → A) (mass : B → K → A) (f : K → A) :
    (∑ b, tag b * ∑ k, mass b k * f k) =
    ∑ k, (∑ b, tag b * mass b k) * f k := by
  simp only [mul_sum, sum_mul, mul_assoc]
  rw [sum_comm]

/--
id: F0216
from: [I0091, F0201, F0210, F0215]
keywords: [batched sumcheck, range check, round count]

Increasing the number of groups does not add rounds. The largest
individual table still fits the arity cap in the initial tagged test.
-/
theorem costs :
    9*(32+2048+4*(2^22-1):ℕ) = 151013628 ∧
    9*(4*(2^24-1):ℕ) = 603979740 ∧
    (25+24*9:ℚ)/(18446744073709551557^2) + 29/2^161 < 1/2^120 := by
  exact ⟨by decide, by decide, RoundedRows.interactive_budget⟩

end Akita.Stopped
