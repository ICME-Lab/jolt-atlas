import Akita.Panels
import Akita.WideResponse

/-! Wider digit groups need not widen the individual packed sums.
Unpack each contribution before the sum across batches of slabs. -/
namespace Akita.PanelFold
open Finset PackedResponse

/--
id: F0470
from: [I0124, F0469]
keywords: [panel Fold, packed response, batch schedule]

The three schedules admit groups of six slabs and a bounded partial cache.
-/
theorem job (m b : ℕ) (h : (m=12 ∧ b=8) ∨ (m=48 ∧ b=8) ∨ (m=198 ∧ b=4)) :
    6 ∣ m ∧ m / 6 ≤ 33 ∧ 6*b ≤ 112 ∧ m*b ≤ 792 ∧
    (36*1024 + m*b*64 ≤ 87552) ∧ (m=198 → 36*1024 + m*b*64 = 87552) := by
  rcases h with ⟨rfl,rfl⟩ | ⟨rfl,rfl⟩ | ⟨rfl,rfl⟩ <;> decide

/--
id: F0471
from: [I0124, F0388]
keywords: [panel Fold, packed response, 792 blocks]

Even the full 792-block sum fits a signed word at mass 53.
-/
theorem reach (slabs blocks : ℕ) (small : slabs*blocks ≤ 792)
    (total : ℤ) (cap : |total| ≤ (slabs*blocks:ℕ) * (53:ℤ)*4) :
    |total| ≤ 167904 ∧ |total| < 2147483648 := by omega

/--
id: F0472
from: [I0124, F0391, F0470, F0471]
keywords: [panel Fold, packed response, partial decoding]

Decoding each small response before accumulation preserves both signed coordinates.
-/
theorem accumulate {J B : Type*} (panel : Finset J) (blocks : Finset B)
    (within : blocks.card ≤ 112) (overall : panel.card * blocks.card ≤ 792)
    (x y : J → B → ℤ)
    (hx : ∀ j ∈ panel, ∀ i ∈ blocks, |x j i| ≤ (31+2*11)*4)
    (hy : ∀ j ∈ panel, ∀ i ∈ blocks, |y j i| ≤ (31+2*11)*4) :
    let z := fun j => ∑ i ∈ blocks, join (x j i) (y j i)
    (∑ j ∈ panel, first (z j)) = (∑ j ∈ panel, ∑ i ∈ blocks, x j i) ∧
    (∑ j ∈ panel, second (z j)) = (∑ j ∈ panel, ∑ i ∈ blocks, y j i) ∧
    |∑ j ∈ panel, first (z j)| ≤ 167904 ∧ |∑ j ∈ panel, second (z j)| ≤ 167904 := by
  intro z
  have same j hj := pairSum blocks within (x j) (y j) (hx j hj) (hy j hj)
  have a : (∑ j ∈ panel, first (z j)) = ∑ j ∈ panel, ∑ i ∈ blocks, x j i :=
    sum_congr rfl fun j hj => (same j hj).2.1
  have b : (∑ j ∈ panel, second (z j)) = ∑ j ∈ panel, ∑ i ∈ blocks, y j i :=
    sum_congr rfl fun j hj => (same j hj).2.2
  refine ⟨a,b,?_⟩
  rw [a,b]
  have bounded (v : J → B → ℤ) (h : ∀ j ∈ panel, ∀ i ∈ blocks, |v j i| ≤ (31+2*11)*4) :
      |∑ j ∈ panel, ∑ i ∈ blocks, v j i| ≤ 167904 := by
    refine (reach _ _ overall _ ?_).1
    refine (abs_sum_le_sum_abs _ _).trans ?_
    calc
      _ ≤ ∑ _j ∈ panel, ∑ _i ∈ blocks, (31+2*11:ℤ)*4 :=
        sum_le_sum fun j hj => (abs_sum_le_sum_abs _ _).trans (sum_le_sum (h j hj))
      _ = _ := by simp only [sum_const, nsmul_eq_mul, Nat.cast_mul]; ring
  exact ⟨bounded x hx, bounded y hy⟩

/--
id: F0473
from: [I0124, F0390, F0472]
keywords: [panel Fold, packed response, accumulation counterexample]

Decoding only after adding 33 packed responses fails on this bounded example.
-/
theorem decodeFirst :
    let part : ℤ := 24*53*4
    |part| ≤ 23744 ∧
      33*first (join part 0) = 167904 ∧ first (33*join part 0) ≠ 167904 := by decide

/--
id: F0474
from: [I0124, F0389, F0470]
keywords: [panel Fold, packed response, slab extent]

The two larger position widths preserve each 24-axis slab and bound all byte offsets.
-/
theorem packedExtent (pos blocks : ℕ)
    (ok : (pos=2048 ∧ blocks=8) ∨ (pos=4096 ∧ blocks=4)) :
    pos*1024*blocks = 2^24 ∧ pos*16*blocks*64 = 2^24 ∧
    (blocks=8 → blocks*64=512) ∧ (blocks=4 → blocks*64=256) ∧
    792*42 < 65536 := by
  rcases ok with ⟨rfl,rfl⟩ | ⟨rfl,rfl⟩ <;> decide

end Akita.PanelFold
