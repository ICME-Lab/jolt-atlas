import Akita.StateWords

/-! I0162. Hold the time and high channel coordinates fixed until a
short channel prefix is complete. The two matrix axes share the same
binding even when the linear factors are different. -/
namespace Akita.EnergyWindow
open Finset LowProjection SharedBins

variable {I F : Type*} [Field F]
local notation "ev" => QuotientReads.bind

def cross (s : Finset I) (w : I → F) (x y : I → ℕ → F) (a b : ℕ) :=
  ∑ i ∈ s, w i * x i a * y i b

def contract (r : F) (G : ℕ → ℕ → F) (a b : ℕ) :=
  mix r (mix r (G (2*a) (2*b)) (G (2*a) (2*b+1)))
        (mix r (G (2*a+1) (2*b)) (G (2*a+1) (2*b+1)))

def collapse : List F → (ℕ → ℕ → F) → (ℕ → ℕ → F)
  | [], G => G
  | r :: rs, G => collapse rs (contract r G)

/--
id: F0809
from: [I0162, F0406, F0785]
keywords: [bilinear form, interpolation, channel binding, weighted products]

Contracting both axes by the same challenge binds the two factors separately, including for a nonsymmetric linear contribution.
-/
theorem both (s : Finset I) (w : I → F) (x y : I → ℕ → F) (r : F) :
    contract r (cross s w x y) =
      cross s w (fun i => ev [r] (x i)) (fun i => ev [r] (y i)) := by
  funext a b
  simp only [contract, cross, QuotientReads.bind, mix, ← sum_sub_distrib, mul_sum, ← sum_add_distrib]
  exact sum_congr rfl fun i _ => by ring

/--
id: F0810
from: [I0162, F0809]
keywords: [matrix contraction, delayed binding, sumcheck prefix]

A matrix of weighted products retains the aggregate after any prefix of channel bindings.
-/
theorem many (s : Finset I) (w : I → F) (x y : I → ℕ → F) (rs : List F) :
    collapse rs (cross s w x y) =
      cross s w (fun i => ev rs (x i)) (fun i => ev rs (y i)) := by
  induction rs generalizing x y with
  | nil => rfl
  | cons r rs ih =>
    rw [collapse, both, ih]
    rfl

/--
id: F0811
from: [I0162, F0810]
keywords: [weighted Gram matrix, trace, quadratic form]

Taking the trace gives exactly the sumcheck value with all still-unbound Boolean channel choices summed.
-/
theorem trace (s : Finset I) (w : I → F) (x y : I → ℕ → F) (rs : List F) (n : ℕ) :
    ∑ j ∈ range n, collapse rs (cross s w x y) j j =
      ∑ i ∈ s, w i * ∑ j ∈ range n, ev rs (x i) j * ev rs (y i) j := by
  rw [many]
  unfold cross
  rw [sum_comm]
  exact sum_congr rfl fun i _ => by simp only [mul_sum, mul_assoc]

/--
id: F0812
from: [I0162, F0811]
keywords: [degree two, trial evaluation, endpoint, extrapolation]

The two trial messages need only four entries per remaining pair, with no inverse at a singular challenge.
-/
theorem samples (G : ℕ → ℕ → F) (j : ℕ) :
    contract 0 G j j = G (2*j) (2*j) ∧
    contract 2 G j j = G (2*j) (2*j) -
      2 * (G (2*j+1) (2*j) + G (2*j) (2*j+1)) + 4 * G (2*j+1) (2*j+1) := by
  unfold contract mix
  constructor <;> ring

/--
id: F0813
from: [I0162, F0811]
keywords: [Gram matrix, symmetry, sum of squares]

A square uses a symmetric Gram matrix before any linear terms have been added.
-/
theorem triangle (s : Finset I) (w : I → F) (x : I → ℕ → F) (a b : ℕ) :
    cross s w x x a b = cross s w x x b a := by
  exact sum_congr rfl fun i _ => by ring

/--
id: F0814
from: [I0162, F0792, F0811]
keywords: [time projection, outer product, linear form]

A linear coefficient independent of the time coordinate can be combined with the time projection before forming the matrix.
-/
theorem linear (s : Finset I) (w : I → F) (x : I → ℕ → F) (c : ℕ → F) (a b : ℕ) :
    cross s w x (fun _ => c) a b = project s w (fun i => x i a) * c b := by
  rw [project, sum_mul]
  rfl

/--
id: F0815
from: [I0162, F0784, F0794]
keywords: [eight channels, sumcheck prefix, second pass]

Restoring one value per eight original channels after the third choice gives every later binding in order.
-/
theorem restore (rs ts : List F) (x : ℕ → F) (h : rs.length = 3) :
    ev (rs ++ ts) x =
      ev ts (fun i => ∑ j ∈ range 8, QuotientReads.weight rs j * x (8*i+j)) := by
  rw [ChannelCut.append]
  refine congrArg (ev ts) ?_
  funext i
  rw [QuotientReads.dense, h]
  rfl

/--
id: F0816
from: [I0162, F0797]
keywords: [RMSNorm, signed products, row sum, integer bound]

A row at the residual width contains at most 128 eight-channel blocks, so each signed Gram entry fits in one i64.
-/
theorem row (s : Finset I) (x y : I → ℤ) (n : s.card ≤ 128)
    (hx : ∀ i ∈ s, |x i| < 2^23) (hy : ∀ i ∈ s, |y i| < 2^23) :
    |∑ i ∈ s, x i * y i| < 2^53 := by
  calc
    _ ≤ ∑ i ∈ s, |x i * y i| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ _ ∈ s, ((2:ℤ)^23-1)*((2:ℤ)^23-1) := by
      refine sum_le_sum fun i hi => ?_
      have := hx i hi
      have := hy i hi
      rw [abs_mul]
      exact mul_le_mul (by omega) (by omega) (abs_nonneg _) (by decide)
    _ = s.card * (((2:ℤ)^23-1)*((2:ℤ)^23-1)) := by simp
    _ < 2^53 := by omega

/--
id: F0817
from: [I0162, F0816]
keywords: [second moment, late reduction, signed accumulation, integer bound]

After weighting the partial row sums, every partial sum for one plane fits a signed 128-bit lane.
-/
theorem lane (s : Finset I) (w a : I → ℤ) (n : s.card ≤ 1024)
    (hw : ∀ i ∈ s, |w i| < 2^64) (ha : ∀ i ∈ s, |a i| < 2^53) :
    |∑ i ∈ s, w i * a i| < 2^127 := by
  calc
    _ ≤ ∑ i ∈ s, |w i * a i| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ _ ∈ s, ((2:ℤ)^64-1)*((2:ℤ)^53-1) := by
      refine sum_le_sum fun i hi => ?_
      have := hw i hi
      have := ha i hi
      rw [abs_mul]
      exact mul_le_mul (by omega) (by omega) (abs_nonneg _) (by decide)
    _ = s.card * (((2:ℤ)^64-1)*((2:ℤ)^53-1)) := by simp
    _ < 2^127 := by omega

/--
id: F0818
from: [I0162, F0518, F0782, F0817]
keywords: [fp64, modular reduction, 128-bit arithmetic]

The extra high-word reduction used by the signed dot product works over the entire required magnitude.
-/
theorem wide (n : ℕ) (h : n < 2^127) :
    reduce (shrink n) = n % RoundTie.P := by
  have small : shrink n < 2^80 := by unfold shrink; omega
  rw [(lateReduction _ small).2]
  have eq : n = shrink n + RoundTie.P * (n/2^64) := by unfold shrink RoundTie.P; omega
  exact ((congrArg (fun a => a % RoundTie.P) eq).trans (Nat.add_mul_mod_self_left ..)).symm

/--
id: F0819
from: [I0162, F0783, F0818]
keywords: [fp64, ZMod, signed accumulation]

Restoring the sign produces the original coordinate in the prime field without an intermediate modular division.
-/
theorem signed (z : ℤ) (h : |z| < 2^127) :
    let f : ZMod RoundTie.P := reduce (shrink z.natAbs)
    (if z < 0 then -f else f) = (z : ZMod RoundTie.P) := by
  rw [abs_lt] at h
  have hi : z.natAbs < 2^127 := by omega
  dsimp only
  rw [wide _ hi, ZMod.natCast_mod]
  split
  · rw [← Int.cast_natCast, show (z.natAbs : ℤ) = -z by omega, Int.cast_neg, neg_neg]
  · rw [← Int.cast_natCast, show (z.natAbs : ℤ) = z by omega]

/--
id: F0820
from: [I0162, F0815, O0024]
keywords: [residual stream, channel blocks, operation count, memory footprint]

At full height, restoring after three rounds divides the first stored residual triple table by four and leaves the first stored Q/K table unchanged.
-/
theorem numbers :
    (57 * 1024 * (1024 / 2) * 3 * 16 : ℕ) = 1434451968 ∧
    (57 * 1024 * (1024 / 8) * 3 * 16 : ℕ) = 358612992 ∧
    (28 * 24 * 1024 * (128 / 8) * 16 : ℕ) = 176160768 ∧
    ((57*128 + 28*24*16)*1024*36 : ℕ) = 665321472 := by decide

end Akita.EnergyWindow
