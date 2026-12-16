import Akita.ScoreWindow
import Akita.LaneGram
import Akita.Signs
import Akita.Fold

/-! I0529. Keep the chronological point across all prefix updates.
A stage supplies its short output but needs no separate prefix value. -/
namespace Akita.PrefixTerminal
open Finset EnergyWindow
local notation "ev" => QuotientReads.bind
noncomputable section
variable {S I J K F : Type} [Field F]

/--
id: F3557
from: [I0529, F3533, F3535, F3536, E03717]
keywords: [reflected ticket, integer range, score window, common mixed coefficient]

Reflecting the right ticket keeps the same interval and gives
the same coefficient on the raw mixed moment as the left ticket.
-/
theorem reflect (a E R S T J N : ℤ) :
    let g := ScoreWindow.lower a E R S T J
    (ScoreWindow.ticket N g ↔ ScoreWindow.ticket N (N-1-g)) ∧
    N-1-g = ScoreWindow.upper a E R S T + N-J := by
  simp only [ScoreWindow.ticket,ScoreWindow.lower,ScoreWindow.upper]
  exact ⟨by omega,by ring⟩

/--
id: F3558
from: [I0529, F0810, F3481, E03715, E03717]
keywords: [time Gram, mixed moment, chronological lane, partial contraction, sumcheck]

Collapse the two Grams with the same time point and fold their
coefficients independently. Only the diagonal of each result is used.
-/
theorem moments (s : Finset I) (h x : I → ℕ → F)
    (a b : ℕ → F) (rs : List F) (k : ℕ) :
    (∑ i ∈ s, ev rs (h i) k *
      (ev rs a k * ev rs (h i) k + ev rs b k * ev rs (x i) k)) =
    ev rs a k * collapse rs (cross s (fun _ => 1) h h) k k +
    ev rs b k * collapse rs (cross s (fun _ => 1) h x) k k := by
  rw [many,many,cross,cross,mul_sum,mul_sum,←sum_add_distrib]
  exact sum_congr rfl fun i _ => by ring

/--
id: F3559
from: [I0529, F3483, F3523, E03715]
keywords: [wide accumulator, mixed Gram, discrete normalization, signed product]

Every partial mixed entry fits a signed 128-bit accumulator for
the honest source bounds. One can also add two transposed entries.
-/
theorem bound (s : Finset I) (h x : I → ℤ) (n : s.card ≤ 1024)
    (hh : ∀ i ∈ s, |h i| ≤ 32786) (hx : ∀ i ∈ s, |x i| ≤ 2^59) :
    |∑ i ∈ s, h i*x i| < 2^85 := by
  calc
    _ ≤ ∑ i ∈ s, |h i*x i| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ _ ∈ s, (32786:ℤ)*2^59 := by
      refine sum_le_sum fun i hi => ?_
      rw [abs_mul]
      exact mul_le_mul (hh i hi) (hx i hi) (abs_nonneg _) (by decide)
    _ = s.card * ((32786:ℤ)*2^59) := by simp
    _ < 2^85 := by omega

/--
id: F3560
from: [I0529, F0047, F3471, E03716]
keywords: [concentration, honest overflow, chronological order, centered projection]

Even with a single lane, 128 sign draws and a threshold of 2²⁷−1,
the union exponent suffices for the maximal honest energy here.
-/
theorem tail :
    256 * Real.exp (-((2^27-1:ℝ)^2) / (2*57*1024*32786^2)) < 1/2^199 := by
  have hi : (2:ℝ)^207 < Real.exp (((2^27-1:ℝ)^2)/(2*57*1024*32786^2)) := by
    rw [← Real.exp_log (by norm_num : (0:ℝ)<2^207),Real.log_pow]
    exact Real.exp_lt_exp.mpr (by norm_num; linarith [Real.log_two_lt_d9])
  rw [neg_div,Real.exp_neg,←div_eq_mul_inv,div_lt_div_iff₀ (by positivity) (by positivity)]
  norm_num at hi ⊢
  exact hi

section
variable [Fintype I] [Fintype J] [Fintype K]
def cell (p : I → F) (c : J → F) (x : I → J → F) : F :=
  ∑ i, p i * ∑ j, c j * x i j

def update (u : I → K → F) (w : J → K → F) (i : I) (j : J) : F :=
  ∑ k, u i k * w j k

/--
id: F3561
from: [I0529, F0792, F2969, F3018, E03715]
keywords: [output projection, linear read, raw Down, common mass, weighted input]

A pre-projection input and an output matrix use the unchanged
time and channel directions separately, including zero-padded roles.
-/
theorem project (p : I → F) (c : J → F) (u : I → K → F) (w : J → K → F) :
    cell p c (update u w) = ∑ k, (∑ i, p i*u i k)*(∑ j, c j*w j k) := by
  simp only [cell,update,sum_mul]
  simp only [mul_sum]
  rw [sum_comm (f:=fun k i => ∑ j, p i*u i k*(c j*w j k))]
  refine sum_congr rfl fun i _ => ?_
  rw [sum_comm]
  exact sum_congr rfl fun k _ => sum_congr rfl fun j _ => by ring

variable [Fintype S] [LinearOrder S]
def state (e : I → J → F) (n : S → I → J → F) (s : S) (i : I) (j : J) :=
  e i j + ∑ l, if l<s then n l i j else 0

def suffix (z : S → F) (l : S) := ∑ s, if l<s then z s else 0

/--
id: F3562
from: [I0529, F2659, F3523, E03672, E03715]
keywords: [prefix sum, transposed recurrence, residual stream, suffix weights]

An arbitrary weighted terminal on chronological skip states needs
one embedding read and one weighted sum of the update reads.
-/
theorem transpose (p : I → F) (c : J → F) (e : I → J → F)
    (n : S → I → J → F) (z : S → F) :
    ∑ s, z s*cell p c (state e n s) =
      (∑ s, z s)*cell p c e + ∑ l, suffix z l*cell p c (n l) := by
  have one (s) : cell p c (state e n s) =
      cell p c e + ∑ l, if l<s then cell p c (n l) else 0 := by
    have inner (i : I) :
        (∑ j, c j * ∑ l, if l<s then n l i j else 0) =
        ∑ l, if l<s then ∑ j, c j*n l i j else 0 := by
      simp only [mul_sum]
      rw [sum_comm]
      exact sum_congr rfl fun l _ => by by_cases t : l<s <;> simp [t]
    simp only [state,cell,mul_add,sum_add_distrib,inner]
    congr 1
    simp only [mul_sum]
    rw [sum_comm]
    exact sum_congr rfl fun l _ => by by_cases t : l<s <;> simp [t,mul_sum]
  simp only [one,mul_add,mul_sum,sum_add_distrib,suffix,sum_mul]
  congr 1
  rw [sum_comm]
  refine sum_congr rfl fun l _ => sum_congr rfl fun s _ => ?_
  split <;> simp

/--
id: F3563
from: [I0529, F3561, F3562, E03715]
keywords: [virtual prefix, mixed norm, late projection, common point, suffix recurrence]

Bind the short evaluations first. Their values set the suffix weights.
No component of the long prefix needs to appear in the terminal message.
-/
theorem terminal (p : I → F) (c : J → F) (e : I → J → F)
    (u : S → I → K → F) (w : S → J → K → F) (a b A B h : S → F) :
    let x := fun s => cell p c (state e (fun l => update (u l) (w l)) s)
    let z := fun s => A s+b s*h s
    (∑ s, (h s*(a s*h s+b s*x s) + A s*x s+B s*h s)) =
      (∑ s, h s*(a s*h s+B s)) + ((∑ s, z s)*cell p c e +
        ∑ l, suffix z l * ∑ k, (∑ i, p i*u l i k)*(∑ j, c j*w l j k)) := by
  intro x z
  simp_rw [←project p c]
  rw [←transpose,←sum_add_distrib]
  exact sum_congr rfl fun s _ => by dsimp [x,z]; ring

end
end
end Akita.PrefixTerminal
