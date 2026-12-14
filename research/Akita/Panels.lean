import Akita.Stopped
import Akita.Tagged
import Akita.WeightBasis

/-! Panelization changes the physical addresses of gate digits only.
The sequence clock, row-selector weights and attention are global. -/
namespace Akita.Panels
open Finset RowCheck

variable {F : Type*} [Field F]

def panels (t : ℕ) := (t+26)/27

def grouped (t : ℕ) (f : ℕ → F) :=
  ∑ p ∈ range (panels t), ∑ i ∈ range 27, if p*27+i<t then f (p*27+i) else 0

private theorem rectangle (n : ℕ) (f : ℕ → F) :
    ∑ p ∈ range n, ∑ i ∈ range 27, f (p*27+i) =
    ∑ i ∈ range (n*27), f i := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [sum_range_succ, ih, Nat.succ_mul, sum_range_add]

/--
id: F0458
from: [I0123, F0215]
keywords: [panel decomposition, long context, 27 rows]

Splitting into panels of 27 rows with a truncated last panel preserves an arbitrary weighted sum.
-/
theorem flatten (t : ℕ) (f : ℕ → F) : grouped t f = ∑ i ∈ range t, f i := by
  let g (i : ℕ) := if i < t then f i else 0
  change (∑ p ∈ range (panels t), ∑ i ∈ range 27, g (p*27+i)) = _
  rw [rectangle]
  calc
    _ = ∑ i ∈ range t, g i := by
      symm
      refine sum_subset (range_mono (by unfold panels; omega)) ?_
      intro i _ hi
      rw [mem_range] at hi
      exact if_neg hi
    _ = _ := sum_congr rfl fun i hi => if_pos (mem_range.mp hi)

/--
id: F0459
from: [I0123, F0458]
keywords: [panel decomposition, long context, token address]

A live token has exactly one pair of panel and in-panel indices.
-/
theorem address (t k : ℕ) (hk : k < t) :
    k/27 < panels t ∧ k%27 < 27 ∧ k/27*27 + k%27 = k ∧
    ∀ p i : ℕ, i < 27 → p*27+i=k → p=k/27 ∧ i=k%27 := by
  unfold panels
  refine ⟨by omega, by omega, by omega, ?_⟩
  intro p i hi eq
  omega

/--
id: F0460
from: [I0123, F0114]
keywords: [panel decomposition, long context, weight reuse counterexample]

Using the same row weight in two different panels permits deterministic cancellation.
-/
theorem resetFailure (r : F) :
    (1:F) ≠ 0 ∧ 1*r + (-1)*r = 0 := by simp

/--
id: F0461
from: [I0123, F0116, F0458, F0460]
keywords: [panel decomposition, long context, global row selector]

An injective global row assignment isolates every error even after physical panelization.
-/
theorem isolate {n : ℕ} (t : ℕ) (addr : ℕ → Row n)
    (unique : ∀ i < t, ∀ j < t, addr i = addr j → i=j)
    (err : ℕ → F) (k : ℕ) (hk : k<t) :
    grouped t (fun i => err i * eqWeight (fun a => if addr k a then 1 else 0) (addr i)) =
      err k := by
  classical
  rw [flatten, sum_eq_single_of_mem k (mem_range.mpr hk)]
  · simp [corner]
  · intro i hi ne
    have hd : addr i ≠ addr k := fun ex => ne (unique i (mem_range.mp hi) k hk ex)
    simp [corner,hd]

/--
id: F0462
from: [I0123, F0431, F0458]
keywords: [panel decomposition, long context, shared weight]

One fixed weight can be contracted against all panels together.
-/
theorem shareWeight (t : ℕ) (x b : ℕ → F) (w : F) :
    grouped t (fun i => b i * (w * x i)) = w * ∑ i ∈ range t, b i * x i := by
  rw [flatten, mul_sum]
  exact sum_congr rfl fun _ _ => by ring

/--
id: F0463
from: [I0123, F0462]
keywords: [panel decomposition, long context, down claim]

Using a shared claimed down value in many terms plus a single fresh linear test has this residual.
-/
theorem commonClaim {I : Type*} (s : Finset I) (w z a : I → F)
    (tag : I → F) :
    (∑ i ∈ s, a i * z i) + (∑ i ∈ s, tag i * (w i - z i)) -
      (∑ i ∈ s, a i * w i) =
    ∑ i ∈ s, (tag i - a i) * (w i - z i) := by
  rw [← sum_add_distrib, ← sum_sub_distrib]
  exact sum_congr rfl fun _ _ => by ring

/--
id: F0464
from: [I0123, F0463]
keywords: [panel decomposition, long context, soundness error]

Conditioned on the other tests and fixed erroneous claims, at most one value of a fresh tag cancels the residual.
-/
theorem oneBad {I : Type*} [DecidableEq I] (s : Finset I) (w z a : I → F)
    (tag tag' : I → F) (j : I) (mem : j ∈ s)
    (same : ∀ i ∈ s, i ≠ j → tag i = tag' i)
    (bad : w j ≠ z j) (fresh : tag j ≠ tag' j) :
    (∑ i ∈ s, (tag i - a i) * (w i - z i)) ≠
    (∑ i ∈ s, (tag' i - a i) * (w i - z i)) := by
  rw [← sub_ne_zero, ← sum_sub_distrib, sum_eq_single_of_mem j mem]
  · rw [← sub_mul, sub_sub_sub_cancel_right]
    exact mul_ne_zero (sub_ne_zero.mpr fresh) (sub_ne_zero.mpr bad)
  · intro i hi ne
    rw [same i hi ne, sub_self]

/--
id: F0465
from: [I0123, F0439]
keywords: [panel decomposition, long context, nonlinear separation]

The preceding linear interchange does not permit merging nonlinear witnesses before evaluation.
-/
theorem splitNonlinear :
    ∃ x y u v : ℚ, x+y=u+v ∧ x^2+y^2 ≠ u^2+v^2 := by
  exact ⟨1,-1,0,0,by norm_num⟩

/--
id: F0466
from: [I0123, F0215, F0465]
keywords: [panel decomposition, long context, sumcheck messages]

Component round messages can be added before the next common challenge is drawn.
-/
theorem roundMessages {I : Type*} (s : Finset I) (m : I → F → F) (g : I → F)
    (h : ∀ i ∈ s, m i 0 + m i 1 = g i) :
    (∑ i ∈ s, m i 0) + (∑ i ∈ s, m i 1) = ∑ i ∈ s, g i := by
  rw [← sum_add_distrib]
  exact sum_congr rfl h

/--
id: F0467
from: [I0123, F0214]
keywords: [panel decomposition, long context, padding penalty]

At the larger capacity, the common low-plane integer padding penalty still cannot wrap.
-/
theorem penalties {I : Type*} (s : Finset I) (n : s.card ≤ 84*2^24)
    (k : I → Octal.Kind) (x : I → ℤ) (h : ∀ i ∈ s, RoundTie.box (x i)) :
    ∑ i ∈ s, (Octal.penalty (k i) (x i) : ZMod RoundTie.P) = 0 ↔
      ∀ i ∈ s, Octal.legal (k i) (x i) := by
  let q (i : I) := Octal.penalty (k i) (x i)
  have each (i) (hi : i ∈ s) := Octal.cost (k i) (x i) (h i hi)
  have pos : ∀ i ∈ s, 0 ≤ q i := fun i hi => (each i hi).1.1
  have cap : |∑ i ∈ s, q i| ≤ 2^35 := by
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

def low (t r : ℕ) := (28*42*t+149*9*r+16383)/16384
def tables (t r : ℕ) := low t r + 3*panels t

/--
id: F0468
from: [I0123, F0459]
keywords: [panel decomposition, long context, label capacity]

For up to 1024 positions and 128 labels the two groups together fit below 2^32 input cells.
-/
theorem capacity (t r : ℕ) (ht : t ≤ 1024) (hr : r ≤ 128) :
    28*42*t+149*9*r ≤ low t r * 16384 ∧ low t r ≤ 84 ∧
    panels t ≤ 38 ∧ 28*27 ≤ 3*256 ∧ tables t r ≤ 198 ∧
    (tables t r + 36)*2^24 < 2^32 := by
  unfold tables low panels
  omega

/--
id: F0469
from: [I0123, F0468]
keywords: [panel decomposition, long context, payload count]

Exact slab counts and retained gate and down payloads at the proposed capacities.
-/
theorem counts :
    tables 27 12 = 6 ∧ tables 54 24 = 12 ∧ tables 216 96 = 48 ∧
    low 1024 128 = 84 ∧ panels 1024 = 38 ∧ tables 1024 128 = 198 ∧
    tables 1024 128 * 2^24 * 3 = 1188 * 2^20 * 8 ∧
    38 * (9*21) * 16 = 114912 ∧ 84*16=1344 := by decide

end Akita.Panels
