import Akita.ChannelCut
import Akita.PackedForest

/-! I0174. The verifier knows its final two equality vectors by the
time it checks the linear forms. It can evaluate each factor directly.
The signed half-turn pairs columns j and j+64 in the Q10 layout. -/
namespace Akita.TerminalWeights
open Finset QuotientReads
local notation "ev" => QuotientReads.bind
variable {F I : Type*} [Field F]

/--
id: F0968
from: [I0174, F0784]
keywords: [separable linear form, independent axes, terminal evaluation]

The folded linear term uses a product of final evaluations since its two factors depend on disjoint axes.
-/
theorem linear (time col : List F) (a c : ℕ → F) (k : F) :
    ev time a 0 * ev col (fun i => c i * k) 0 =
      k * (∑ i ∈ range (2^time.length), weight time i * a i) *
          (∑ j ∈ range (2^col.length), weight col j * c j) := by
  simp only [dense, Nat.mul_zero, Nat.zero_add, ← mul_assoc]
  rw [← sum_mul]
  ring

/--
id: F0969
from: [I0174, F0784, F0968]
keywords: [deduplication, shared coefficients, norm scale, terminal point]

Equal stored factors can be evaluated once. The norm factor omits the time projection while it awaits the scale read.
-/
theorem reuse {A C : Type*} (s : Finset I) (time col : List F) (a c : I → ℕ → F)
    (storedA : A → ℕ → F) (storedC : C → ℕ → F) (ia : I → A) (ic : I → C)
    (ha : ∀ i ∈ s, storedA (ia i) = a i) (hc : ∀ i ∈ s, storedC (ic i) = c i)
    (k : I → F) (norm : I → Bool) (scale : I → F) :
    (∑ i ∈ s, (if norm i then scale i else ev time (a i) 0) *
      ev col (fun j => c i j * k i) 0) =
    ∑ i ∈ s, k i * (if norm i then scale i else
      ∑ t ∈ range (2^time.length), weight time t * storedA (ia i) t) *
      (∑ j ∈ range (2^col.length), weight col j * storedC (ic i) j) := by
  refine sum_congr rfl fun i hi => ?_
  rw [ha i hi, hc i hi]
  cases norm i <;> simp only [Bool.false_eq_true, if_false, if_true]
  · exact linear _ _ _ _ _
  · simp only [dense, Nat.mul_zero, Nat.zero_add, ← mul_assoc]
    rw [← sum_mul]
    ring

/--
id: F0970
from: [I0174]
keywords: [rotary embedding, cosine, signed sine, paired channels]

Pairing the two separated channels gives a cosine coefficient and a signed sine coefficient, without division.
-/
theorem pair (x y a b u v co si : F) :
    y * (u * (x * (a*co + b*si)) + v * (x * (b*co - a*si))) =
      x*y*co * (u*a + v*b) + x*y*si * (u*b - v*a) := by ring

def project (ts : List F) (a : ℕ → F) (rot : ℕ → ℕ → F) (j : ℕ) :=
  ∑ i ∈ range (2^ts.length), a i * weight ts i * rot i j

/--
id: F0971
from: [I0174, F0784, F0795, F0970]
keywords: [RoPE, Q10, time projection, channel projection, terminal evaluation]

The projection of the Q10 rotary array is identical to the 128-channel fold followed by all time rounds.
-/
theorem rotary (ts cs : List F) (hc : cs.length = 7) (a c : ℕ → F)
    (co si : ℕ → ℕ → F) (x : ℕ → F)
    (lo : ∀ i, ∀ j < 64, x (128*i+j) = a i * (c j * co i j + c (j+64) * si i j))
    (hi : ∀ i, ∀ j < 64, x (128*i+(j+64)) = a i * (c (j+64) * co i j - c j * si i j)) :
    ev (cs ++ ts) x 0 =
      ∑ j ∈ range 64,
        (project ts a co j * (weight cs j * c j + weight cs (j+64) * c (j+64)) +
        project ts a si j * (weight cs j * c (j+64) - weight cs (j+64) * c j)) := by
  rw [ChannelCut.revisit cs ts x hc, dense]
  simp only [Nat.mul_zero, Nat.zero_add]
  have halves (f : ℕ → F) : (∑ j ∈ range 128, f j) =
      (∑ j ∈ range 64, f j) + ∑ j ∈ range 64, f (64+j) := sum_range_add f 64 64
  simp only [halves]
  simp only [← sum_add_distrib, mul_sum]
  rw [sum_comm]
  refine sum_congr rfl fun j hj => ?_
  rw [project, project, sum_mul, sum_mul, ← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  rw [Nat.add_comm 64 j, lo i j (mem_range.mp hj), hi i j (mem_range.mp hj)]
  exact pair _ _ _ _ _ _ _ _

/--
id: F0972
from: [I0174]
keywords: [multilinear evaluation, pointwise product, counterexample]

Combining projected time weights separately loses the shared index, already on two rows.
-/
theorem noSplit :
    let a : ℕ → ℚ := fun i => if i=0 then 1 else 0
    let c : ℕ → ℚ := fun i => if i=0 then 0 else 1
    ev [1/2] (fun i => a i * c i) 0 ≠ ev [1/2] a 0 * ev [1/2] c 0 := by
  norm_num [QuotientReads.bind, LowProjection.mix]

/--
id: F0973
from: [I0174, F0798]
keywords: [signed accumulator, integer bound, rotary coefficient]

Each coefficient remains below the previous wide-accumulator bound.
-/
theorem wide (s : Finset I) (v d : I → ℤ) (size : s.card ≤ 1024)
    (hv : ∀ i ∈ s, |v i| < 2^64) (hd : ∀ i ∈ s, |d i| ≤ 16) :
    |∑ i ∈ s, v i*d i| < 2^97 := by
  exact ChannelCut.magnitude s v d size hv fun i hi => lt_of_le_of_lt (hd i hi) (by decide)

/--
id: F0974
from: [I0174, F0784, F0920]
keywords: [shared terminal, address bits, packing, equality polynomial]

The identical low point of packed calls permits one rotation per distinct tree point, keeping the high coefficient outside.
-/
theorem shared (low high : List F) (k : I → ℕ) (s : Finset I)
    (a : ℕ → F) (w : I → F) :
    (∑ i ∈ s, w i * (∑ j ∈ range (2^low.length),
      weight (low++high) (2^low.length*k i+j) * a j)) =
      (∑ i ∈ s, w i * weight high (k i)) * ev low a 0 := by
  rw [dense, sum_mul]
  simp only [Nat.mul_zero, Nat.zero_add]
  refine sum_congr rfl fun i _ => ?_
  rw [mul_sum, mul_sum]
  refine sum_congr rfl fun j hj => ?_
  rw [PackedForest.factorWeight _ _ _ _ (mem_range.mp hj)]
  ring

/--
id: F0975
from: [I0174]
keywords: [Qwen3-0.6B, table size, rotation count, memory traffic]

Logical dense rotation storage at full height and entries read by eight shared projections.
-/
theorem cost :
    28*1024*128*16 = 58720256 ∧
    8*1024*128 = 1048576 ∧
    28*1024*128 = 3670016 := by decide
end Akita.TerminalWeights
