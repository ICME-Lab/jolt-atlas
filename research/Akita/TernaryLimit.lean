import Akita.TrianglePrice

/-! I0689. Per-column signed safety at a common price. -/
namespace Akita.TernaryLimit
open Finset RatioSupport RatioPartials TriangleMask TrianglePrice
variable {I : Type} [Fintype I]

def support (w : I → ℤ) := univ.filter fun i => w i ≠ 0
def positives (w : I → ℤ) := univ.filter fun i => 0 < w i
def excess (P Q M k d : ℤ) := Q*chord d M k-P

/--
id: F4819
from: [I0689, F4811, F4815, F4818, E04867, E04869]
keywords: [signed unit profit, negative endpoint, positive support, capacity test]

It suffices to test an absolute mask at the strict budget and
a positive mask at the closed one. The negative capacity has one
more unit and a subset of the original support.
-/
theorem masks (w : I → ℤ) (P Q M k : ℤ) (tern : ∀ i, -1 ≤ w i ∧ w i ≤ 1)
    (hp : 0 < P) (hq : 0 < Q) (hm : 0 < M) (hk : band P Q M k) :
    safe (fun _ => 1) w P Q M (M-1) ↔
      0 ≤ excess P Q M k (support w).card ∧
      0 < excess P Q M k (positives w).card := by
  classical
  have ma : mag w=mark (support w) := by
    funext i
    simp only [mag,mark,support,mem_filter,mem_univ,true_and]
    have := tern i
    have cases : w i = -1 ∨ w i = 0 ∨ w i = 1 := by omega
    rcases cases with a|a|a <;> norm_num [a]
  have po (v : I → ℤ) (bd : ∀ i, -1 ≤ v i ∧ v i ≤ 1) :
      plus v=mark (positives v) := by
    funext i
    simp only [plus,mark,positives,mem_filter,mem_univ,true_and]
    have := bd i
    split <;> omega
  rw [signed _ _ _ _ _ _ (fun _ => by decide) hp hq hm.le (by omega),min_eq_right (by omega),
    ma,po w tern,po (-w) (by intro i; rw [Pi.neg_apply]; have := tern i; omega),
    exactCap _ P Q M k _ hp hq hm hk (by omega),
    exactCap _ P Q M k _ hp hq hm hk (by omega)]
  unfold excess
  constructor
  · rintro ⟨a,b,_⟩
    omega
  · rintro ⟨a,b⟩
    refine ⟨by omega,by omega,?_⟩
    have sub : positives (-w) ⊆ support w := by
      intro i hi
      simp only [positives,support,mem_filter,mem_univ,true_and,Pi.neg_apply] at hi ⊢
      omega
    have le : ((positives (-w)).card:ℤ) ≤ (support w).card := by
      exact_mod_cast card_le_card sub
    have kp := hk.1
    have strong : P < Q*chord (positives (-w)).card (M+1) k := by
      have l := mul_le_mul_of_nonneg_left le (show 0 ≤ Q*k*(k+1) by positivity)
      unfold chord at a ⊢
      linarith only [a,l,mul_pos hq kp]
    have z := capOfChord _ _ _ _ _ hq kp strong
    rwa [add_sub_cancel_right] at z

/--
id: F4820
from: [I0673, I0689, F4817, F4819, E04863, E04867, E04869]
keywords: [ternary accumulator, one common threshold, exact signed width, tie direction]

Only the number of live coefficients and, at exact capacity,
the existence of a negative coefficient affect universal safety.
-/
theorem criterion (w : I → ℤ) (P Q M k : ℤ) (tern : ∀ i, -1 ≤ w i ∧ w i ≤ 1)
    (hp : 0 < P) (hq : 0 < Q) (hm : 0 < M) (hk : band P Q M k) :
    safe (fun _ => 1) w P Q M (M-1) ↔
      0 < excess P Q M k (support w).card ∨
      (excess P Q M k (support w).card=0 ∧ ∃ i, w i < 0) := by
  rw [masks _ _ _ _ _ tern hp hq hm hk]
  have sub : positives w ⊆ support w := by
    intro i hi
    simp only [positives,support,mem_filter,mem_univ,true_and] at hi ⊢
    omega
  have kp := hk.1
  constructor
  · rintro ⟨a,b⟩
    rcases a.eq_or_lt with eq|lt
    · refine Or.inr ⟨eq.symm,?_⟩
      by_contra! none
      have both : positives w=support w := Subset.antisymm sub (by
        intro i hi
        simp only [positives,support,mem_filter,mem_univ,true_and] at hi ⊢
        have := none i
        omega)
      rw [both,← eq] at b
      exact lt_irrefl _ b
    · exact Or.inl lt
  · rintro (a|⟨a,i,hi⟩)
    · have le : ((positives w).card:ℤ) ≤ (support w).card := by
        exact_mod_cast card_le_card sub
      have l := mul_le_mul_of_nonneg_left le (show 0 ≤ Q*k*(k+1) by positivity)
      refine ⟨a.le,?_⟩
      unfold excess chord at a ⊢
      linarith only [a,l]
    · have proper : positives w ⊂ support w := by
        refine ⟨sub,fun rev => ?_⟩
        have got := rev (show i ∈ support w by simp [support,hi.ne])
        exact absurd (mem_filter.mp got).2 (not_lt.mpr hi.le)
      have lt : ((positives w).card:ℤ) < (support w).card := by
        exact_mod_cast card_lt_card proper
      have l := mul_lt_mul_of_pos_left lt (show 0 < Q*k*(k+1) by positivity)
      refine ⟨a.ge,?_⟩
      unfold excess chord at a ⊢
      linarith only [a,l]

end Akita.TernaryLimit
