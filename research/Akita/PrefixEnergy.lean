import Akita.EnergyGuard
import Akita.NormHistory
import Akita.CommonMass

/-! I0515. The initial constant run and a checked low-energy complement. -/
namespace Akita.PrefixEnergy
open Finset Residue
noncomputable section

/--
id: F3465
from: [I0515, F2959, E03628, E03629]
keywords: [integer attention, constant value, arbitrary scores, guaranteed mass]

Exact nearest division returns the common integer value for any
nonempty mass. Individual weights may depend on position and head.
-/
theorem common {I : Type*} (A : Finset I) (w v : I → ℤ) (x R : ℤ)
    (mass : ∑ i ∈ A, w i = R) (hr : 0 < R) (same : ∀ i ∈ A, v i = x) :
    ((∑ i ∈ A, w i*v i)+R/2)/R = x := by
  have e : (∑ i ∈ A, w i*v i) = R*x := by
    rw [← mass,sum_mul]
    exact sum_congr rfl fun i h => by rw [same i h]
  rw [e,add_comm,Int.add_mul_ediv_left _ _ hr.ne',
     Int.ediv_eq_zero_of_lt (by omega) (by omega),zero_add]

/--
id: F3466
from: [I0515, F3465, E03265, E03628, E03629]
keywords: [constant prefix, causal induction, attention heads, position-independent value]

The family of head coordinates is arbitrary. Different queries may
use different supports, masses and position-dependent weights.
-/
theorem stacked {S J : Type*} (n : ℕ) (X : ℕ → ℕ → S) (z : ℕ → S)
    (value : ℕ → S → J → ℤ) (update : ℕ → S → (J → ℤ) → S)
    (A : ℕ → ℕ → J → Finset ℕ) (w : ℕ → ℕ → J → ℕ → ℤ) (R : ℕ → ℕ → J → ℤ)
    (start : ∀ i < n, X 0 i = z 0)
    (causal : ∀ l i j r, r ∈ A l i j → r ≤ i)
    (total : ∀ l i j, ∑ r ∈ A l i j, w l i j r = R l i j)
    (pos : ∀ l i j, 0 < R l i j)
    (step : ∀ l i, X (l+1) i = update l (X l i) (fun j =>
        ((∑ r ∈ A l i j, w l i j r * value l (X l r) j)+R l i j/2)/R l i j))
    (single : ∀ l, z (l+1) = update l (z l) (value l (z l))) :
    ∀ l i, i < n → X l i = z l := by
  intro l
  induction l with
  | zero => exact start
  | succ l ih =>
    intro i hi
    rw [step,single,ih i hi]
    congr 1
    funext j
    exact common _ (w l i j) (fun r => value l (X l r) j) _ _
      (total l i j) (pos l i j) fun r h => by dsimp only; rw [ih r ((causal l i j r h).trans_lt hi)]

/--
id: F3467
from: [I0515, F2959, F3466, E03628, E03629]
keywords: [prefix projection, shared value, attention multiplicity, suffix weights]

Keep every later score weight, even for a repeated value.
-/
theorem grouped {F I : Type*} [CommRing F] (A : Finset I)
    (w v : I → F) (x : F) (same : ∀ i ∈ A, v i=x) :
    (∑ i ∈ A, w i*v i) = (∑ i ∈ A, w i)*x := by
  rw [sum_mul]
  exact sum_congr rfl fun i h => by rw [same i h]

/--
id: F3468
from: [I0515, F0672, F3389, F3410, F3412, E03626, E03628]
keywords: [energy threshold, high part, small state, adjacent signed update]

The nonadjacent threshold controls the full state. The small high
bound concerns the canonical encoder only.
-/
theorem small (x : Fin 1024 → ℤ) (h : energy x ≤ 1578516837212) (i : Fin 1024) :
    |x i| ≤ 1256390 ∧ |(x i+32768)/65536| ≤ 19 := by
  have sq : (x i)^2 ≤ energy x :=
    single_le_sum (f:=fun j => (x j)^2) (fun j _ => sq_nonneg _) (mem_univ i)
  have hi : |x i| ≤ 1256390 := by
    by_contra! hh
    have pos : 1256391 ≤ |x i| := by omega
    have hh' := pow_le_pow_left₀ (by norm_num : (0:ℤ) ≤ 1256391) pos 2
    rw [sq_abs] at hh'
    norm_num at hh'
    omega
  exact ⟨hi,by rw [abs_le] at hi ⊢; omega⟩

/--
id: F3469
from: [I0515, F0670, F3389, F3414, F3468, E03628]
keywords: [skip update, signed step, sparse endpoint, low energy]

Two rows below the cut need no endpoint check for this step bound.
-/
theorem edge (x y : Fin 1024 → ℤ) (hx : energy x ≤ 1578516837212)
    (hy : energy y ≤ 1578516837212) (i : Fin 1024) :
    |y i-x i| ≤ 2512780 ∧ |y i-x i| < 2^23 := by
  have ex := abs_le.mp (small x hx i).1
  have ey := abs_le.mp (small y hy i).1
  rw [abs_le,abs_lt]
  omega

end
end Akita.PrefixEnergy
