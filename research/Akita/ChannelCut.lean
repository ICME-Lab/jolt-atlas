import Akita.QuotientReads

/-! I0160. Bind channels before time. The coefficient for a normalized
head can depend on both axes through a shared public rotation table. -/
namespace Akita.ChannelCut
open Finset LowProjection
local notation "ev" => QuotientReads.bind

variable {F I J : Type*} [Field F]

/--
id: F0792
from: [I0160, F0785]
keywords: [separable coefficients, time projection, channel binding]

Each separable linear term uses only one time contraction until the first time coordinate is bound.
-/
theorem separate (rows : Finset I) (terms : Finset J) (x : I → ℕ → F)
    (a : J → I → F) (b : J → ℕ → F) (rs : List F) (k : ℕ) :
    ∑ i ∈ rows, ev rs (x i) k * (∑ j ∈ terms, a j i * ev rs (b j) k) =
    ∑ j ∈ terms, ev rs (fun c => project rows (a j) (fun i => x i c)) k * ev rs (b j) k := by
  simp only [mul_sum]
  rw [sum_comm]
  refine sum_congr rfl fun j _ => ?_
  rw [QuotientReads.early, project, sum_mul]
  exact sum_congr rfl fun i _ => by ring

/--
id: F0793
from: [I0160, F0785]
keywords: [RoPE, shared coefficient, head projection]

A shared rotary coefficient table may depend arbitrarily on both axes. Each head must multiply it by a fixed scalar.
-/
theorem rotary (rows : Finset I) (heads : Finset J) (x : J → I → ℕ → F)
    (w : J → F) (rot : I → ℕ → F) (rs : List F) (k : ℕ) :
    ∑ i ∈ rows, ∑ h ∈ heads, ev rs (x h i) k * (w h * ev rs (rot i) k) =
      ∑ i ∈ rows, ev rs (fun c => project heads w (fun h => x h i c)) k * ev rs (rot i) k := by
  refine sum_congr rfl fun i _ => ?_
  rw [QuotientReads.early, project, sum_mul]
  exact sum_congr rfl fun j _ => by ring

/--
id: F0794
from: [I0160]
keywords: [coordinate binding, sumcheck, variable ordering]

The channel prefix can be evaluated first while leaving the remaining arguments in the original order.
-/
theorem append (rs ts : List F) (x : ℕ → F) :
    ev (rs ++ ts) x = ev ts (ev rs x) := by
  induction rs generalizing x with
  | nil => rfl
  | cons r rs ih => exact ih _

/--
id: F0795
from: [I0160, F0794, F0784]
keywords: [channel evaluation, time binding, second pass, equality polynomial]

At the switch to time, a fresh read of each original 128-channel row gives the same value for all future time choices.
-/
theorem revisit (rs ts : List F) (x : ℕ → F) (h : rs.length = 7) :
    ev (rs ++ ts) x =
      ev ts (fun i => ∑ j ∈ range 128, QuotientReads.weight rs j * x (128*i+j)) := by
  rw [append]
  refine congrArg (ev ts) ?_
  funext i
  rw [QuotientReads.dense, h]
  rfl

/--
id: F0796
from: [I0160, F0414]
keywords: [time projection, kernel, information loss]

Projecting a time axis with constant weights does not retain the values at a later evaluation of that axis.
-/
theorem notEnough :
    (1:ℚ) + (-1) = 0 + 0 ∧ mix (1/3:ℚ) 1 (-1) ≠ mix (1/3:ℚ) 0 0 := by
  norm_num [mix]

/--
id: F0797
from: [I0160]
keywords: [signed word, high correction, integer range]

An authenticated high correction and a signed low word give a strictly bounded full signed input.
-/
theorem corrected (x h : ℤ) (hx : -32768 ≤ x ∧ x < 32768) (hh : |h| ≤ 127) :
    |x + 65536*h| < 2^23 := by
  rw [abs_le] at hh
  rw [abs_lt]
  omega

/--
id: F0798
from: [I0160, F0789]
keywords: [signed accumulation, delayed reduction, time weights]

Each scalar coordinate of the time, head or channel contraction fits within 97 magnitude bits at the supported lengths.
-/
theorem magnitude (s : Finset I) (v d : I → ℤ) (size : s.card ≤ 1024)
    (hv : ∀ i ∈ s, |v i| < 2^64) (hd : ∀ i ∈ s, |d i| < 2^23) :
    |∑ i ∈ s, v i*d i| < 2^97 := by
  calc
    _ ≤ ∑ i ∈ s, |v i*d i| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ _ ∈ s, ((2:ℤ)^64-1)*(2^23-1) := by
      refine sum_le_sum fun i hi => ?_
      have := hv i hi
      have := hd i hi
      rw [abs_mul]
      exact mul_le_mul (by omega) (by omega) (abs_nonneg _) (by decide)
    _ = s.card * (((2:ℤ)^64-1)*(2^23-1)) := by simp
    _ < 2^97 := by omega

/--
id: F0799
from: [I0160, F0797, F0798, F0783]
keywords: [corrected dot product, fp64, ZMod]

Reuse the existing signed reduction, including the original corrections before applying any weights.
-/
theorem correctedDot (s : Finset I) (v x h : I → ℤ) (size : s.card ≤ 1024)
    (hv : ∀ i ∈ s, |v i| < 2^64) (hx : ∀ i ∈ s, -32768 ≤ x i ∧ x i < 32768)
    (hh : ∀ i ∈ s, |h i| ≤ 127) :
    let z := ∑ i ∈ s, v i*(x i + 65536*h i)
    let f : ZMod RoundTie.P := SharedBins.reduce (SharedBins.shrink z.natAbs)
    (if z < 0 then -f else f) = (z : ZMod RoundTie.P) := by
  have small := magnitude s v (fun i => x i + 65536*h i) size hv
    (fun i hi => corrected (x i) (h i) (hx i hi) (hh i hi))
  exact KeyFold.signed _ (lt_trans small (by decide))

/--
id: F0800
from: [I0160]
keywords: [projection cost, channel rounds, rotary embedding, memory footprint]

Count only the 96 linear planes at 1024 positions, including the shared rotary table and the later channel read.
-/
theorem counts :
    (48+48+80+48+64 : ℕ) = 288 ∧
    (28*96*1024*127 : ℕ) = 349569024 ∧
    (28*(288+1024)*127 : ℕ) = 4665472 ∧
    (28*(288+24+96)*1024*128*2 : ℕ) = 2994733056 ∧
    (28*(288+1024)*128*16 : ℕ) = 75235328 ∧
    (28*96*1024*16 : ℕ) = 44040192 := by decide

end Akita.ChannelCut
