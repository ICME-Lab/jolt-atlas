import Akita.WideWords
import Akita.PairCurve

/-! I0635. Two tagged alphabets and the joint product tree. -/
namespace Akita.MergedWords
open Finset PairCurve
open TwoPoints (line)
noncomputable section
variable {F : Type*} [Field F]

/--
id: F4320
from: [I0635, F4269]
keywords: [marked words, repeated upper keys, zero padding, high mass]

Include every padded vocabulary slot. Nine public keys suffice even
when all 149 planes concentrate at a single key.
-/
theorem slots {I : Type*} (s : Finset I) (m : I → ℕ) (n : ℕ)
    (shape : n ≤ 1024) (total : ∑ i ∈ s, m i = 149*1024*n) :
    let H := ∑ i ∈ s, m i/2^24
    2^24*H ≤ 149*1024*n ∧ H ≤ 9 := by
  have a := (CountPlanes.splitMass s m (2^24) (by decide)).1
  rw [total] at a
  exact ⟨a, by omega⟩

/--
id: F4321
from: [I0635, F4268, F4273, F4312, F4320]
keywords: [count degree, typed alphabet, trace capacity, two trials, fixed table]

All powers have a nonnegative dummy remainder. The mixed degree
exceeds the old threshold but retains a 159-bit isolated bound.
-/
theorem budget (n c N H : ℕ)
    (shape : (n,c,N) ∈ ([(256,32,2^28),(512,16,2^29),(1024,8,960*2^20)]
      : List (ℕ × ℕ × ℕ))) (mass : 2^24*H ≤ 149*1024*n) :
    let D := 65536*(2^32-1)+262144*(2^24-1)+H*2^24
    let Q := ((2:ℕ)^64-59)^2
    1024*n*c=65536*128 ∧ 470+c ≤ 512 ∧ N ≤ D ∧
      2^48 < D ∧ D < 2^49 ∧ 2^159*D^2 < Q^2 := by
  simp only [List.mem_cons,List.not_mem_nil,or_false,Prod.mk.injEq] at shape
  have hm : H ≤ 9 := by
    rcases shape with t|t|t <;> obtain ⟨rfl,rfl,rfl⟩ := t <;> omega
  have bound : 2^159*(65536*(2^32-1)+262144*(2^24-1)+H*2^24)^2 <
      (((2:ℕ)^64-59)^2)^2 := by
    interval_cases H <;> decide
  rcases shape with t|t|t <;> obtain ⟨rfl,rfl,rfl⟩ := t <;>
    exact ⟨by decide,by decide,by omega,by omega,by omega,bound⟩

/--
id: F4322
from: [I0635, F4271, F4313]
keywords: [interleaved slabs, high address, count terminal, bit index]

The same physical binary entry determines the low key, high slab
and bit position for all three heights.
-/
theorem slab (i b d : ℕ) (hi : i<65536) (hb : b<4) (hd : d<24) :
    let j := (32+4*d+b)*65536+i
    j < 128*65536 ∧ j/65536=32+4*d+b ∧ j%65536=i ∧
      (j-32*65536)/262144=d ∧ (j-32*65536)%262144=b*65536+i := by
  dsimp only
  omega

/--
id: F4323
from: [I0635, F0879, F2445, F4272, F4322]
keywords: [slab exponents, mixed table, square and multiply, public high keys]

After the ordinary columns use four roots at each new power
of two. Combining them first saves three chains of squarings.
Each public marked key contributes another 2²⁴ copies.
-/
theorem columns {I : Type*} (a : ℕ → F) (w : ℕ → ℕ → F)
    (s : Finset I) (k : I → F) (z κ : F) :
    (∏ d ∈ range 32, a d ^ (2^d : ℕ)) *
      (∏ d ∈ range 24, (∏ b ∈ range 4, w d b) ^ (2^d : ℕ)) *
      (∏ i ∈ s, (z-κ-k i))^(2^24 : ℕ) =
    (∏ d ∈ range 32, a d ^ (2^d : ℕ)) *
      (∏ b ∈ range 4, ∏ d ∈ range 24, w d b ^ (2^d : ℕ)) *
      ∏ i ∈ s, (z-(k i+κ))^(2^24 : ℕ) := by
  simp_rw [← prod_pow, show ∀ i, z-κ-k i=z-(k i+κ) from fun i => by ring]
  rw [prod_comm (s := range 24)]

/--
id: F4324
from: [I0635, F3966, F4314]
keywords: [translated pole, pair curve, marked vocabulary, mixed partial sums]

For one aligned eight-word group subtract its mark from both
poles. Translate the three coefficients before combining chunks
that need different marks.
-/
theorem translate (x z t κ : F) (a b c d : F × F) :
    let A := P a c*P b d
    let B := P a c*S b d + S a c*P b d
    let C := S a c*S b d
    line x (curve (z-κ) a b c d) (curve (t-κ) a b c d) =
      (A+κ*(B+κ*C))-line x z t*(B+2*κ*C)+line x (z*z) (t*t)*C := by
  dsimp only
  rw [moments]
  unfold line
  ring

/--
id: F4325
from: [I0635, F3968, F4314]
keywords: [regenerated parents, shared marker, exact fold, translated pair]

Regenerate parents with the same local mark on both pairs.
The public restore offsets between the poles are unchanged.
-/
theorem parents (w : ℕ → F) (z t κ x r : F) (i j : ℕ) :
    let k := 8*i+2*j
    let a := (w k,w (k+1))
    let c := (w (k+4),w (k+5))
    Checkpoint.pair (z-κ) a + r*(P a c - (z-κ)*S a c) =
      LowProjection.mix r (ProductLeaves.prod (z-κ) a) (ProductLeaves.prod (z-κ) c) ∧
      (z-κ)-line x (z-κ) (t-κ) = z-line x z t ∧
      (t-κ)-line x (z-κ) (t-κ) = t-line x z t := by
  exact ⟨rebuild w (z-κ) r i j, by unfold line;ring, by unfold line;ring⟩

/--
id: F4326
from: [I0635, F0837, F3969]
keywords: [18-bit word, product difference, mixed coefficient, signed range]

Word products and the differences used before the curve remain
signed 64-bit even at the top of the wider alphabet.
-/
theorem small (a b c d : ℤ) (ha : 0 ≤ a ∧ a < 262144) (hb : 0 ≤ b ∧ b < 262144)
    (hc : 0 ≤ c ∧ c < 262144) (hd : 0 ≤ d ∧ d < 262144) :
    |a+b-(c+d)| ≤ 524286 ∧ |a*b-c*d| ≤ 68718952449 ∧ |(a-c)*(b-d)| < 2^36 := by
  have h (u v : ℤ) (hu : 0 ≤ u ∧ u < 262144) (hv : 0 ≤ v ∧ v < 262144) :
      0 ≤ u*v ∧ u*v ≤ 68718952449 :=
    ⟨mul_nonneg hu.1 hv.1, mul_le_mul (show u ≤ 262143 by omega)
      (show v ≤ 262143 by omega) hv.1 (by decide)⟩
  have := h a b ha hb
  have := h c d hc hd
  refine ⟨by rw [abs_le];omega,by rw [abs_le];omega,?_⟩
  rw [abs_mul]
  exact lt_of_le_of_lt (mul_le_mul (show |a-c| ≤ 262143 by rw [abs_le];omega)
    (show |b-d| ≤ 262143 by rw [abs_le];omega) (abs_nonneg _) (by decide)) (by decide)

/--
id: F4327
from: [I0635, F3969, F3970, F4324, F4326]
keywords: [unsigned product, 128-bit multiply, 18-bit range, signed curve]

Only the constant coefficient outgrows the old magnitude.
The extremal word pairs attain a value above two to the 64.
-/
theorem widths (a b u v : ℤ) (ha : |a| ≤ 68718952449) (hb : |b| ≤ 68718952449)
    (hu : |u| ≤ 524286) (hv : |v| ≤ 524286) :
    |a*b| < 2^72 ∧ |a*v+u*b| < 2^56 ∧ |u*v| < 2^38 ∧
      (2:ℤ)^64 < (262143*262143)^2 := by
  refine ⟨?_,?_,?_,by decide⟩
  · rw [abs_mul]
    exact lt_of_le_of_lt (mul_le_mul ha hb (abs_nonneg _) (by decide)) (by decide)
  · have h := abs_add_le (a*v) (u*b)
    rw [abs_mul,abs_mul] at h
    exact lt_of_le_of_lt (h.trans (add_le_add
      (mul_le_mul ha hv (abs_nonneg _) (by decide))
      (mul_le_mul hu hb (abs_nonneg _) (by decide)))) (by decide)
  · rw [abs_mul]
    exact lt_of_le_of_lt (mul_le_mul hu hv (abs_nonneg _) (by decide)) (by decide)

/--
id: F4328
from: [I0635, F3971, F4327]
keywords: [modular reduction, signed product, zero factor, unsigned magnitude]

Reduce the magnitude before restoring the sign. A zero remainder
with opposite input signs must map to field zero.
-/
theorem reduced (a b : ℤ) :
    let m := |a| * |b| % (RoundTie.P:ℤ)
    let z := (m : ZMod RoundTie.P)
    (if (a<0) ≠ (b<0) then -z else z) = (a:ZMod RoundTie.P)*b := by
  have eq : ((|a| * |b| % (RoundTie.P:ℤ) : ℤ) : ZMod RoundTie.P) =
      ((|a| * |b| : ℤ) : ZMod RoundTie.P) := by
    generalize |a| * |b| = x
    rw [Int.emod_def,Int.cast_sub,Int.cast_mul,Int.cast_natCast,ZMod.natCast_self]
    ring
  dsimp only
  rw [eq]
  rcases lt_or_ge a 0 with ha|ha <;> rcases lt_or_ge b 0 with hb|hb
  · simp [ha,hb,abs_of_neg ha,abs_of_neg hb]
  · simp [ha,not_lt.mpr hb,abs_of_neg ha,abs_of_nonneg hb]
  · simp [not_lt.mpr ha,hb,abs_of_nonneg ha,abs_of_neg hb]
  · simp [not_lt.mpr ha,not_lt.mpr hb,abs_of_nonneg ha,abs_of_nonneg hb]

open SquaredRadius

/--
id: F4329
from: [I0635, F4175, F4316, F4318, E04375]
keywords: [Q10 readout, wider query, tangent, displacement bounds, registration]

The registered gain and a checked final tangent suffice for
the cap. Even the permitted row norm 2048 leaves a signed byte.
-/
theorem registered (h g : Vec 1024)
    (pass : energy h - l1 h < 1024*(1024:ℤ)^2)
    (coeff : ∀ i, |g i| ≤ 15680) :
    energy (fun i => g i*h i) ≤ (514068800:ℤ)^2 ∧
    2*2048*(8175+16)+128 < (128:ℤ)*2^18 ∧
    128*2^18 ≤ (2:ℤ)*2048*(8176+16)+128 := by
  have h' := TiedScale.gained h g 15680 32785 (by simpa using pass) (by decide) coeff
  exact ⟨h',by decide,by decide⟩

end
end Akita.MergedWords
