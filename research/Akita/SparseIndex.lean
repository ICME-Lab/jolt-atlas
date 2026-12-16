import Akita.HeadCover
import Akita.TopSet

/-! I0405. Support sets for a shared-key rectified indexer. -/
namespace Akita.SparseIndex
open Finset HeadCover
noncomputable section
variable {D H I J : Type*} [Fintype D] [Fintype H]

def score (q : H → D → ℤ) (k : D → ℤ) := ∑ h, max 0 (dot k (q h))
def mix (q : H → D → ℤ) (c : H → ℤ) := fun j => ∑ h, c h * q h j

/--
id: F2714
from: [I0405, F0543, E02807]
keywords: [rectified indexer, support function, shared key, coefficient box]

Every choice inside the scaled coefficient box gives a lower
witness for the scaled score. The choice can depend on the key. -/
theorem minor (q : H → D → ℤ) (k : D → ℤ) (c : H → ℤ) (u : ℤ)
    (hc : ∀ i, 0 ≤ c i ∧ c i ≤ u) :
    dot k (mix q c) ≤ u*score q k := by
  have eq : dot k (mix q c) = ∑ i, c i * dot k (q i) := by
    simp only [mix,dot,mul_sum]
    rw [sum_comm]
    exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
  rw [eq,score,mul_sum]
  apply sum_le_sum
  intro i _
  exact (mul_le_mul_of_nonneg_left (le_max_right _ _) (hc i).1).trans
    (mul_le_mul_of_nonneg_right (hc i).2 (le_max_left _ _))

/--
id: F2715
from: [I0405, F2714, E02807]
keywords: [ReLU, subset sum, exact maximum, four heads, index score]

One Boolean subset attains the entire score. -/
theorem attain (q : H → D → ℤ) (k : D → ℤ) :
    ∃ c : H → ℤ, (∀ i, c i = 0 ∨ c i = 1) ∧ dot k (mix q c) = score q k := by
  let c := fun i => if 0 ≤ dot k (q i) then (1:ℤ) else 0
  refine ⟨c,fun i => by unfold c; split <;> simp,?_⟩
  unfold dot mix score
  simp only [mul_sum]
  rw [sum_comm]
  refine sum_congr rfl fun i _ => ?_
  dsimp only [c]
  split
  · simp only [one_mul]
    exact (max_eq_right (by assumption)).symm
  · simp only [zero_mul,mul_zero,sum_const_zero]
    exact (max_eq_left (le_of_not_ge (by assumption))).symm

/--
id: F2716
from: [I0405, F0545, F0546, F2714, F2715, E02807, E02808]
keywords: [representative cover, Qwen Sparse Attention, zonotope, integer score, nonnegative budget]

Transfer an upper bound from one representative to every
target subset. Each subset may use different anchor coefficients. -/
theorem transfer {A : Type*} [Fintype A] (q : H → D → ℤ) (a : A → D → ℤ)
    (k : D → ℤ) (R U T : ℤ) (norm : HeadCover.sq k ≤ R) (anchor : score a k ≤ U)
    (cover : ∀ c : H → ℤ, (∀ i, c i = 0 ∨ c i = 1) →
      ∃ (p h : ℤ) (b : A → ℤ), 0 < p ∧ 0 ≤ h ∧ (∀ i, 0 ≤ b i ∧ b i ≤ h) ∧
        0 ≤ p*T-h*U ∧ R*HeadCover.sq (diff p 1 (mix q c) (mix a b)) ≤ (p*T-h*U)^2) :
    score q k ≤ T := by
  obtain ⟨c,hc,eq⟩ := attain q k
  obtain ⟨p,h,b,hp,hh,hb,sign,cost⟩ := cover c hc
  have bound := (minor a k b h hb).trans (mul_le_mul_of_nonneg_left anchor hh)
  rw [← eq]
  exact HeadCover.transfer k (mix q c) (mix a b) R p 1 (h*U) T norm hp (by norm_num)
    bound (by simpa only [one_mul] using sign) (by simpa only [one_mul] using cost)

/--
id: F2717
from: [I0405, F1913, F2714, F2716, E02808]
keywords: [one-sided scores, top-k, exact membership, tie break, sparse index]

The Q10-style set check on surrogate scores gives an exact
partition if selected scores were underestimated and rejected
scores overestimated. The input list may initially repeat. -/
theorem membership [Fintype I] [LinearOrder I] [Fintype J] {p : ℕ} {B lo : ℤ}
    (s r g : I → ℤ) (a : J → I) (last : J) (v : ZMod p)
    (hB : 0 < B) (size : 2*(B*(2*(Fintype.card J : ℤ)+1)) < (p : ℤ))
    (hk : Fintype.card J ≤ Fintype.card I)
    (hs : ∀ i, lo ≤ r i ∧ r i < lo+B)
    (hw : TopSet.wire r (TopSet.count a) g (a last) B v)
    (lower : ∀ j, r (a j) ≤ s (a j)) (upper : ∀ i, i ∉ Set.range a → s i ≤ r i) :
    Function.Injective a ∧ ∀ j i, i ∉ Set.range a → TopSet.precedes s (a j) i := by
  obtain ⟨inj,pre⟩ := TopSet.sparse r g a last v hB size hk hs hw
  refine ⟨inj,fun j i hi => ?_⟩
  have l := lower j
  have u := upper i hi
  rcases pre j i hi with win | ⟨tie,ord⟩
  · exact Or.inl (by omega)
  by_cases w : s i < s (a j)
  · exact Or.inl w
  exact Or.inr ⟨by omega,ord⟩

/--
id: F2718
from: [I0405, O0132, E02768, E02807]
keywords: [complete groups, index budget, tail, Qwen Sparse Attention]

An unpadded prefix with a full tail policy has at most
512 complete groups exactly through length 2051. -/
theorem short (n : ℕ) : (n/4 ≤ 512 ↔ n ≤ 2051) ∧
    (n ≤ 2051 → 4*min 512 (n/4) + n%4 = n) := by omega

end
end Akita.SparseIndex
