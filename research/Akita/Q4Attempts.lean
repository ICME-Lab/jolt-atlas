import Akita.Q4System
import Akita.WorkLevel

/-! I0803. Count final-verifier work checks under their explicit
conditional pass premise. The cutoff is specific to the 4B plan. -/
namespace Akita.Q4Attempts
open Finset Suffix WorkPasses
noncomputable section
variable {Ω H K : Type*} [Fintype Ω] [DecidableEq Ω]
  [Fintype H] [DecidableEq H] [Fintype K] [DecidableEq K]
variable {P R : ℕ → Finset Ω} {view : ℕ → Ω → H} {later : ℕ → Ω → K}

set_option exponentiation.threshold 2048 in
set_option maxRecDepth 4096 in
/--
id: F6404
from: [I0803, F4071, F4072, E05673]
keywords: [moment, 512 attempts, 324 passes, verifier completion, short prefix]

The short case can use two terms of at most 2⁻¹⁵⁴. The moment
price fits for 512 selected trials. With 323 or fewer passes at
least 77 more are needed for the 400 distinct sites.
-/
theorem numbers : 5^512*2^154 ≤ 2^324*4^512 ∧ 4^77=2^154 ∧ 323+77=400 := by
  decide

set_option exponentiation.threshold 2048 in
set_option maxRecDepth 4096 in
/--
id: F6405
from: [I0803, F4065, F4071, F4072, F6404]
keywords: [adaptive passes, verifier suffix, short attempts, conditional rate]

Pad the first 512 eligible trials by failures after stopping.
Apply the fresh-pass argument to the remaining verifier work.
No independence between these two estimates is used.
-/
theorem scarce (a : Attempts P view 512) (b : Attempts R later 77)
    (s : Finset Ω) (ok : ∀ x ∈ s, ∃ t, 400 ≤ passes P 512 x+t ∧ ∀ i<t, x ∈ R i) :
    bound (2^153) 1 s := by
  let hit := univ.filter fun x => 324 ≤ passes P 512 x
  have h : bound (2^154) 1 hit :=
    LaneBudget.reprice (q:=2^324*4^512) (d:=5^512) hit (by decide)
      (many a 324) (by simpa only [one_mul] using numbers.1)
  have k : bound (2^154) 1 (first R 77) := by
    rw [← numbers.2.1]
    exact uninterrupted b 77 le_rfl
  have u : s ⊆ hit ∪ first R 77 := by
    intro x hx
    obtain ⟨t,w,y⟩ := ok x hx
    by_cases p : 324 ≤ passes P 512 x
    · exact mem_union_left _ (mem_filter.mpr ⟨mem_univ _,p⟩)
    exact mem_union_right _ (mem_filter.mpr ⟨mem_univ _,fun i hi => y i (by omega)⟩)
  have z := Nat.mul_le_mul_right (2^154) ((card_le_card u).trans (card_union_le _ _))
  rw [add_mul] at z
  have v := z.trans (Nat.add_le_add h k)
  rw [show (154:ℕ)=153+1 from rfl,pow_succ,← mul_assoc] at v
  exact Nat.le_of_mul_le_mul_right (by simpa only [mul_two] using v) (by decide : 0<2)

omit [Fintype H] [DecidableEq H] in
/--
id: F6406
from: [I0803, F4072, F6404]
keywords: [smaller cutoff, deterministic coverage, fresh verification, 324 attempts]

If fewer than 324 attempts of the selected kind were made, the
freshness premise alone suffices for the stronger 154-bit tail.
-/
theorem simple (b : Attempts R later 77) (s : Finset Ω)
    (ok : ∀ x ∈ s, ∃ u v, u<324 ∧ 400 ≤ u+v ∧ ∀ i<v, x ∈ R i) :
    bound (2^154) 1 s := by
  have h : s ⊆ first R 77 := by
    intro x hx
    obtain ⟨_,_,_,_,y⟩ := ok x hx
    exact mem_filter.mpr ⟨mem_univ _,fun i hi => y i (by omega)⟩
  rw [← numbers.2.1]
  exact (Nat.mul_le_mul_right _ (card_le_card h)).trans (uninterrupted b 77 le_rfl)

end
end Akita.Q4Attempts
