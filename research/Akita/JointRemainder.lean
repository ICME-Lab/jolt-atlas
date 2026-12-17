import Akita.DirectQuery
import Akita.IntervalStride

/-! I0609. One short return reconstructs two *upper* digits. In the
larger digit only the excess above one word shares the table. -/
namespace Akita.JointRemainder
open SharedDivisor (low)
open RegisteredRow (Point)

def pair (B K C T r s : ℤ) :=
  ∃ y z, low (512*K) y ∧ low B z ∧
    low 65536 (r-C*(y%512)) ∧ low 65536 (s-T*(z+B*(y/512)))

/--
id: F4116
from: [I0609, F1749]
keywords: [packed upper digits, overlapping intervals, single return, independent remainders]

Given the address y, returning its low nine bits also gives the
quotient (y−(y mod 512))/512. Both shifted remainders have their
full independent ranges.
-/
theorem rectangle (B K C T r s : ℤ) (hb : 0 < B) (hk : 0 < K)
    (hc : 0 < C ∧ C ≤ 65536) (ht : 0 < T ∧ T ≤ 65536) :
    pair B K C T r s ↔ low (65536+C*511) r ∧ low (65536+T*(B*K-1)) s := by
  rw [← IntervalStride.image 65536 511 C r (by decide) hc,
      ← IntervalStride.image 65536 (B*K-1) T s (by have := mul_pos hb hk;omega) ht]
  constructor
  · rintro ⟨y,z,⟨yl,yu⟩,⟨zl,zu⟩,a,b⟩
    have prod := mul_le_mul_of_nonneg_left (show y/512 + 1 ≤ K by omega) hb.le
    rw [mul_add,mul_one] at prod
    have neg := mul_nonneg hb.le (show 0 ≤ y/512 by omega)
    exact ⟨⟨y%512,by omega,by omega,a⟩,⟨z+B*(y/512),by omega,by omega,b⟩⟩
  · rintro ⟨⟨i,il,iu,a⟩,⟨u,ul,uu,b⟩⟩
    have pos := (Int.le_ediv_iff_mul_le hb (a:=0) (b:=u)).mpr (by simpa)
    have lt : u/B < K := (Int.ediv_lt_iff_lt_mul hb).mpr (by rw [mul_comm];omega)
    refine ⟨i+512*(u/B),u%B,⟨by omega,by omega⟩,
      ⟨Int.emod_nonneg _ hb.ne',Int.emod_lt_of_pos _ hb⟩,?_,?_⟩
    · rw [show (i+512*(u/B))%512=i by omega]
      exact a
    · rw [show (i+512*(u/B))/512=u/B by omega,Int.emod_add_mul_ediv]
      exact b

/--
id: F4117
from: [I0609, F4114]
keywords: [word width, recurrent direction, high index, break point]

Every admitted direct-query point has the required two factors.
K is one whenever the upper word already fits.
-/
theorem factors (p : Point) (lo : 65536 < p.d) (hi : p.d ≤ 2^36) :
    ∃ B K : ℤ, 0 < B ∧ B ≤ 65536 ∧ 0 < K ∧ K ≤ 16 ∧ p.m = B*K ∧
      (p.k ≤ 16 → K = 1) := by
  obtain ⟨_,lim,_,_,lowM,_⟩ := DirectQuery.pieces p lo hi
  by_cases short : p.k ≤ 16
  · have sm : p.m ≤ (2:ℤ)^16 := by rw [p.exp];exact pow_le_pow_right₀ (by decide) short
    exact ⟨p.m,1,by omega,by omega,by decide,by decide,(mul_one _).symm,fun _ => rfl⟩
  have top : (2:ℤ)^(p.k-16) ≤ 2^4 := pow_le_pow_right₀ (by decide) (by omega)
  refine ⟨65536,2^(p.k-16),by decide,by decide,by positivity,by omega,?_,by omega⟩
  rw [p.exp,show (65536:ℤ) = 2^16 by decide,← pow_add,Nat.add_sub_of_le (by omega)]

/--
id: F4118
from: [I0609, F4114, F4116, F4117]
keywords: [virtual query, prime innovation, joint index, exact remainder coverage]

One table of size 8192 suffices across all read points if the two
local digit bounds are also checked. This is integer coverage, with
separate obligations to authenticate the digits and derive both lows.
-/
theorem cover (p : Point) (lo : 65536 < p.d) (hi : p.d ≤ 2^36)
    (C : ℤ) (hc : 0 < C ∧ C ≤ 65536) :
    ∃ B K : ℤ, 0 < B ∧ B ≤ 65536 ∧ 0 < 512*K ∧ 512*K ≤ 8192 ∧
      ∀ r s, pair B K C p.c r s ↔ low (65536+C*511) r ∧ low p.d s := by
  obtain ⟨B,K,pos,size,hk,lim,eq,_⟩ := factors p lo hi
  have h := DirectQuery.pieces p lo hi
  refine ⟨B,K,pos,size,by omega,by omega,fun r s => ?_⟩
  rw [rectangle _ _ _ _ _ _ pos hk hc ⟨by omega,by omega⟩,
    ← eq,Point.d,RadiusLadder.valueAt,mul_comm p.c]

end Akita.JointRemainder
