import Akita.PanelFold
import Akita.ExactAttention

/-! A known-length greedy prefix, distinct from a first-EOS certificate.
The head can be reduced one tile at a time in increasing vocabulary order. -/
namespace Akita.LongReply
open Causal Stopped Finset PackedResponse

/--
id: F0499
from: [I0127, F0212]
keywords: [long response, greedy decoding, causal replay]

All 1,001 predictions agree exactly with sequential decoding from the first 24 tokens.
-/
theorem fixedRows {X Y : Type*} (step : ℕ → Layer X) (embed : Y → X) (pick : X → Y)
    (initial ids : ℕ → Y) (prompt : ∀ i < 24, initial i = ids i) :
    (∀ j < 1001, pick (forward step (embed ∘ ids) 28 (23+j)) = ids (24+j)) ↔
    (∀ i < 1025, generate step embed pick 24 28 initial 1001 i = ids i) := by
  have h (j : ℕ) : 23 + j = 24 + j - 1 := by omega
  simpa only [h] using (batch step embed pick 24 28 1001 initial ids (by decide) prompt)

/--
id: F0500
from: [I0127, F0499]
keywords: [long response, greedy decoding, stop token]

Matching 1,001 predictions does not by itself certify an end of generation.
-/
theorem strictPrefix :
    ∃ step : ℕ → Layer ℕ, ∃ y : ℕ → ℕ,
      (∀ i < 1025, generate step id (fun _ => 1) 24 28 y 1001 i = y i) ∧
      (∀ j < 1000, y (24+j) ≠ 151645) ∧ y 1024 ≠ 151645 := by
  let step : ℕ → Layer ℕ := fun _ _ _ => 0
  let y : ℕ → ℕ := fun _ => 1
  refine ⟨step, y, ?_, fun _ _ => by norm_num [y], by norm_num [y]⟩
  exact (fixedRows step id (fun _ => 1) y y (fun _ _ => rfl)).mp (fun _ _ => rfl)

/--
id: F0501
from: [I0127]
keywords: [long response, greedy decoding, vocabulary coverage]

The 149 tiles including the 384-entry tail check exactly the vocabulary of 151,936 labels.
-/
theorem cover (p : ℕ → Prop) :
    (∀ t < 149, ∀ u < 1024, t*1024+u < 151936 → p (t*1024+u)) ↔
    (∀ i < 151936, p i) := by
  constructor
  · intro h i hi
    have e : (i/1024)*1024 + i%1024 = i := by omega
    simpa only [e] using h (i/1024) (by omega) (i%1024) (by omega) (by omega)
  · exact fun h t _ u _ hi => h _ hi

/--
id: F0502
from: [I0127, F0190, F0501]
keywords: [long response, greedy decoding, winner bound]

The winner's own bound binds its raw product, and the tiled inequalities enforce first-maximum priority.
-/
theorem winner (a : ℕ → ℤ) (w : ℕ) (hw : w < 151936) (s : ℤ)
    (bind : gap (logit s) (a w) w w = gap (logit s) s w w) :
    (∀ t < 149, ∀ u < 1024, t*1024+u < 151936 →
      0 ≤ gap (logit s) (a (t*1024+u)) (t*1024+u) w) ↔
    (s = a w ∧ (∀ i < 151936, logit (a i) ≤ logit s) ∧
      (∀ i < w, logit (a i) < logit s)) := by
  have actual : s = a w := by unfold gap at bind; omega
  have short : gap (logit s) (a w) w w < 1024 := by
    rw [bind]
    simp only [gap, logit, lt_self_iff_false, if_false]
    omega
  rw [cover (fun i => 0 ≤ gap (logit s) (a i) i w)]
  have result := greedy a 151936 w hw (logit s)
  rw [and_iff_left short] at result
  simpa only [actual, true_and] using result

/--
id: F0503
from: [I0127, F0502]
keywords: [long response, greedy decoding, tie-breaking]

A strict update while scanning tiles in order preserves the earlier ID on a tie.
-/
theorem mergeGuard (a b : ℤ) (i j : ℕ) (h : i < j) :
    (if b > a then j else i) = i ↔ b ≤ a := by
  split <;> omega

/--
id: F0504
from: [I0127, F0469]
keywords: [long response, greedy decoding, 32-bit index limit]

Increasing only the number of labels crosses the 32-bit flat input boundary while the low table still fits.
-/
theorem cells :
    Panels.low 1024 1001 = 156 ∧ Panels.tables 1024 1001 = 270 ∧
    1001*151936 = 152087936 ∧ 149*1024 - 151936 = 640 ∧
    (28*42*1024+149*9*1001)*1024 ≤ 156*2^24 ∧
    156*2^24 < (2:ℕ)^32 ∧ 2^32 < 270*2^24 ∧
    270*2^24*3/8 = 1620*2^20 ∧ 36*2^24 + 270*2^24 < 2^33 := by decide

/--
id: F0505
from: [I0127, F0504]
keywords: [long response, greedy decoding, slab addressing]

One slab index and its local digit address suffice. The starting byte of each eight-digit pack fits a signed word.
-/
theorem localIndex (t i : ℕ) (ht : t < 270) (hi : i < 2^24) :
    (t*2^24 + i)/2^24 = t ∧ (t*2^24 + i)%2^24 = i ∧
    t*2^24 + i < 2^33 ∧ (t*2^24 + i)/8*3 + 2 < 2^31 := by omega

/--
id: F0506
from: [I0127, F0505]
keywords: [long response, greedy decoding, index collision]

Element zero of slab 256 collides with the first element under a flat 32-bit truncation.
-/
theorem alias32 :
    ((256:ℕ)*2^24) % 2^32 = 0 ∧ 256 < 270 ∧ (256:ℕ) * 2^24 ≠ 0 := by decide

/--
id: F0507
from: [I0127, F0467, F0504]
keywords: [long response, greedy decoding, padding penalty]

Nonnegative padding penalties over all 156 low slabs still lift from the base field to integers.
-/
theorem padding {I : Type*} (s : Finset I) (n : s.card ≤ 156*2^24)
    (k : I → Octal.Kind) (x : I → ℤ) (h : ∀ i ∈ s, RoundTie.box (x i)) :
    ∑ i ∈ s, (Octal.penalty (k i) (x i) : ZMod RoundTie.P) = 0 ↔
      ∀ i ∈ s, Octal.legal (k i) (x i) := by
  let q i := Octal.penalty (k i) (x i)
  have each (i) (hi : i ∈ s) := Octal.cost (k i) (x i) (h i hi)
  have nn : ∀ i ∈ s, 0 ≤ q i := fun i hi => (each i hi).1.1
  rw [← Int.cast_sum]
  suffices ((∑ i ∈ s, q i : ℤ) : ZMod RoundTie.P) = 0 ↔ ∑ i ∈ s, q i = 0 by
    rw [this, sum_eq_zero_iff_of_nonneg nn]
    exact forall_congr' fun i => forall_congr' fun hi => (each i hi).2
  refine ⟨fun eq => ?_,fun eq => by rw [eq,Int.cast_zero]⟩
  have cap : |∑ i ∈ s, q i| ≤ 2^36 := by
    rw [abs_of_nonneg (sum_nonneg nn)]
    calc
      _ ≤ ∑ _ ∈ s, (16:ℤ) := sum_le_sum fun i hi => (each i hi).1.2
      _ = (s.card:ℤ)*16 := by simp
      _ ≤ _ := by omega
  exact Parity.no_wrap (p:=RoundTie.P) cap (by norm_num) (by decide)
    (by simpa only [Int.cast_zero] using eq)

/--
id: F0508
from: [I0127, F0470, F0474, F0504]
keywords: [long response, greedy decoding, batch geometry]

The selected 270-slab plan uses 45 batches and its total offset table fits 16 bits.
-/
theorem geometry :
    (270:ℕ) = 45*6 ∧ 270*4*42 < 65536 ∧ 36*1024+270*4*64 = 105984 ∧
    6*4 ≤ 112 ∧ 45*(6*4)*53*4 = 228960 ∧ 228960 < 2^31 := by decide

/--
id: F0509
from: [I0127, F0472, F0508]
keywords: [long response, greedy decoding, local decoding]

Decoding each of 45 local jobs first gives the exact two full response coordinates inside signed 32 bits.
-/
theorem accumulate {J B : Type*} (panels : Finset J) (blocks : Finset B)
    (p : panels.card ≤ 45) (b : blocks.card ≤ 24)
    (x y : J → B → ℤ)
    (hx : ∀ j ∈ panels, ∀ i ∈ blocks, |x j i| ≤ 212)
    (hy : ∀ j ∈ panels, ∀ i ∈ blocks, |y j i| ≤ 212) :
    let z j := ∑ i ∈ blocks, join (x j i) (y j i)
    (∑ j ∈ panels, first (z j)) = (∑ j ∈ panels, ∑ i ∈ blocks, x j i) ∧
    (∑ j ∈ panels, second (z j)) = (∑ j ∈ panels, ∑ i ∈ blocks, y j i) ∧
    |∑ j ∈ panels, first (z j)| ≤ 228960 ∧ |∑ j ∈ panels, second (z j)| ≤ 228960 := by
  intro z
  have eq (j) (hj : j ∈ panels) := pairSum blocks (by omega) (x j) (y j) (hx j hj) (hy j hj)
  have a : (∑ j ∈ panels, first (z j)) = ∑ j ∈ panels, ∑ i ∈ blocks, x j i :=
    sum_congr rfl fun j hj => (eq j hj).2.1
  have c : (∑ j ∈ panels, second (z j)) = ∑ j ∈ panels, ∑ i ∈ blocks, y j i :=
    sum_congr rfl fun j hj => (eq j hj).2.2
  refine ⟨a,c,?_⟩
  rw [a,c]
  have bound (v : J → B → ℤ) (h : ∀ j ∈ panels, ∀ i ∈ blocks, |v j i| ≤ 212) :
      |∑ j ∈ panels, ∑ i ∈ blocks, v j i| ≤ 228960 := by
    have each (j) (hj : j ∈ panels) : |∑ i ∈ blocks, v j i| ≤ 5088 := by
      refine (abs_sum_le_sum_abs _ _).trans ((sum_le_sum (h j hj)).trans ?_)
      rw [sum_const,nsmul_eq_mul]
      omega
    refine (abs_sum_le_sum_abs _ _).trans ((sum_le_sum each).trans ?_)
    rw [sum_const,nsmul_eq_mul]
    omega
  exact ⟨bound x hx,bound y hy⟩

end Akita.LongReply
