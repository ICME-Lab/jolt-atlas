import Akita
import Inst.Model.All.Addr
import Inst.Model.FF.NoWrapNorm

/- Compatibility checks against the unmodified FlashProve sources. These
examples are outside the stand-alone graph build. The hypotheses are
integer bounds and authenticated range lookups, not just PCS widths. -/
open Akita.Residue Akita.RoundTie Inst.Model Inst.Model.Site

-- O and down use the difference of two successive states.
example (acc x y : ℤ) (ha : |acc| ≤ 2 ^ 52) (hd : |y - x| ≤ 2 ^ 23)
    (r : ℤ) (hr : 0 ≤ r ∧ r < 65536)
    (h : ((64 * (acc + 512 - 1024 * (y-x)) : ℤ) : ZMod P) = r) :
    y - x = (acc + 512) / 1024 := by
  have ok := ssite_sound (p := (P : ℤ)) (k := 10) ha hd (rh := 0) (Rb := 0)
    (by decide) le_rfl (by decide) (by decide)
    ⟨r, hr.1, hr.2, by
      rw [ssite_eq]
      norm_num [dn]
      exact (ZMod.intCast_eq_intCast_iff _ _ P).mp h⟩
  simpa [rhu] using ok.1

-- A Q4 rotation with a signed output also uses a virtual remainder.
example (acc y r : ℤ) (ha : |acc| ≤ 2 ^ 28) (hy : |y| ≤ 2 ^ 23)
    (hr : 0 ≤ r ∧ r < 65536)
    (h : ((4096 * (acc + 8 - 16*y) : ℤ) : ZMod P) = r) :
    y = (acc + 8) / 16 := by
  have ok := ssite_sound (p := (P : ℤ)) (k := 4) ha hy (rh := 0) (Rb := 0)
    (by decide) le_rfl (by decide) (by decide)
    ⟨r, hr.1, hr.2, by
      rw [ssite_eq]
      norm_num [dn]
      exact (ZMod.intCast_eq_intCast_iff _ _ P).mp h⟩
  simpa [rhu] using ok.1

-- Q10 normalization uses a 16-bit upper part a and virtual low byte.
-- The upstream scaled-site lemma applies with a shifted accumulator.
example (x g q y a v : ℤ) (scaled : |x*q| ≤ 2^30) (gain : |g| ≤ 2^18)
    (out : |y| ≤ 2^23) (hi : 0 ≤ a ∧ a < 65536) (lo : 0 ≤ v ∧ v < 65536)
    (eq : (virtualByte x g q y a : ZMod P) = (v : ZMod P)) :
    y = raw x g q / 2^24 ∧ a = raw x g q % 2^24 / 256 ∧ v = 256 * (raw x g q % 256) := by
  have hu : |x*q*g| ≤ 2^48 := by
    rw [abs_mul]
    exact (mul_le_mul scaled gain (abs_nonneg _) (by norm_num)).trans (by norm_num)
  have ha : |raw x g q - 128| ≤ 2^49 := by
    unfold raw
    rw [abs_le] at hu ⊢
    omega
  have hq : |65536*y+a| ≤ 2^40 := by
    rw [abs_le] at out ⊢
    omega
  have key : ssite (raw x g q - 128) (65536*y+a) 0 8 = virtualByte x g q y a := by
    rw [ssite_eq]
    norm_num [virtualByte, dn]
    ring
  have ok := ssite_sound (p := (P : ℤ)) (k := 8) ha hq (rh := 0) (Rb := 0)
    (by decide) le_rfl (by decide) (by decide)
    ⟨v, lo.1, lo.2, by rw [key]; exact (ZMod.intCast_eq_intCast_iff _ _ P).mp eq⟩
  rw [key] at ok
  obtain ⟨q0, hy0, hy1⟩ := ok
  have hv : virtualByte x g q y a = v := by
    have mod := (ZMod.intCast_eq_intCast_iff' _ _ P).mp eq
    rwa [Int.emod_eq_of_lt hy0 (by change _ < (18446744073709551557 : ℤ); omega),
         Int.emod_eq_of_lt lo.1 (by change _ < (18446744073709551557 : ℤ); omega)] at mod
  norm_num [rhu] at q0
  unfold virtualByte at hv
  omega
