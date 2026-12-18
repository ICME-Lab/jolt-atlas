import Akita.TriangleMask

/-! I0689. One chord, selected without the support count, gives the
exact threshold for both the strict and closed budget. -/
namespace Akita.TrianglePrice
open Finset TriangleMask RatioSupport
variable {I : Type} [Fintype I] [DecidableEq I]

def band (P Q M k : ℤ) := 0 < k ∧ (k-1)*Q*M ≤ P ∧ P ≤ k*Q*M

/--
id: F4816
from: [I0545, I0689, F3669, E04869]
keywords: [global price, support-independent threshold, rational energy]

The bracket can always be chosen from the target and register
without looking at the weights.
-/
theorem existsBand (P Q M : ℤ) (hp : 0 < P) (hq : 0 < Q) (hm : 0 < M) :
    ∃ k, band P Q M k := by
  have ne := mul_pos hq hm
  have lim : P < Q*M*(P+1) := by nlinarith only [hp,ne]
  obtain ⟨r,j,hr,hj,eq⟩ := (DirectionCover.split _ (P+1) P ne).mp ⟨hp.le,lim⟩
  exact ⟨j+1,by have := hj.1; omega,by linarith only [hr.1,eq],
    by linarith only [hr.2,eq]⟩

/--
id: F4817
from: [I0689, F4812, E04869]
keywords: [integer chord, normalized excess, price comparison, uniform threshold]

Normalize each chord excess by j(j+1). The support count cancels
when comparing two such expressions by cross multiplication.
-/
theorem compare (d P Q M j k : ℤ) (hq : 0 < Q) (hm : 0 < M)
    (hj : 0 < j) (hk : band P Q M k) :
    k*(k+1)*(Q*chord d M j-P) ≤ j*(j+1)*(Q*chord d M k-P) := by
  have pay : 0 ≤ (j-k)*(2*Q*k*j*M-(k+j+1)*P) := by
    have kp := hk.1
    rcases lt_or_ge j k with h|h
    · apply mul_nonneg_of_nonpos_of_nonpos (by omega)
      have a := mul_le_mul_of_nonneg_left hk.2.1 (show 0 ≤ k+j+1 by omega)
      have b := mul_nonneg (show 0 ≤ k-j-1 by omega)
        (show 0 ≤ (k+1)*Q*M by positivity)
      linarith only [a,b]
    · rcases h.eq_or_lt with eq|lt
      · rw [eq,sub_self,zero_mul]
      · apply mul_nonneg (by omega)
        have a := mul_le_mul_of_nonneg_left hk.2.2 (show 0 ≤ k+j+1 by omega)
        have b := mul_nonneg (show 0 ≤ j-k-1 by omega) (show 0 ≤ k*Q*M by positivity)
        linarith only [a,b]
  unfold chord
  linarith only [pay]

/--
id: F4818
from: [I0688, I0689, F4814, F4815, F4817, E04869, E04870]
keywords: [support capacity, ternary mask, closed budget, strict budget]

The single matrix-wide chord decides whether the cap holds at
either P or P−1, including when the support is empty.
-/
theorem exactCap (s : Finset I) (P Q M k B : ℤ)
    (hp : 0 < P) (hq : 0 < Q) (hm : 0 < M) (hk : band P Q M k)
    (range : P-1 ≤ B ∧ B ≤ P) :
    cap (fun _ => 1) (mark s) Q B (M-1) ↔ B < Q*chord s.card M k := by
  refine ⟨fun bound => ?_,capOfChord _ _ _ _ _ hq hk.1⟩
  by_cases zero : s.card=0
  · rw [zero,Nat.cast_zero,chord]
    linarith only [hk.2.2,range.2,hp]
  obtain ⟨j,nn,a,na,da,ca⟩ := attain s M (by omega) hm
  have pay : B < Q*chord s.card M j := by
    by_contra! h
    have := bound a na (by rw [ca]; exact h)
    omega
  have jpos : 0 < j := by
    by_contra! h
    rw [show j=0 by omega,chord,zero_mul,mul_zero] at pay
    omega
  have cmp := compare s.card P Q M j k hq hm jpos hk
  have kp := hk.1
  by_contra! bad
  rcases range.2.eq_or_lt with eq|lt
  · have pos := mul_pos (show 0 < k*(k+1) by positivity)
      (show 0 < Q*chord s.card M j-P by omega)
    have neg := mul_nonpos_of_nonneg_of_nonpos (show 0 ≤ j*(j+1) by positivity)
      (show Q*chord s.card M k-P ≤ 0 by omega)
    exact (not_le.mpr pos) (cmp.trans neg)
  · have pos := mul_nonneg (show 0 ≤ k*(k+1) by positivity)
      (show 0 ≤ Q*chord s.card M j-P by omega)
    have neg := mul_neg_of_pos_of_neg (show 0 < j*(j+1) by positivity)
      (show Q*chord s.card M k-P < 0 by omega)
    exact (not_le.mpr neg) (pos.trans cmp)

end Akita.TrianglePrice
