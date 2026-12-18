import Akita.DirectionSlack
import Akita.PrefixProduct

/-! I0730. Lift small integer products before reconstructing the two
large products with epsilon. All range tests below are hypotheses. -/
namespace Akita.PrivateBand
open Finset RegisteredRow DirectionSlack
abbrev M : ℤ := 2^24
abbrev E : ℤ := (2560*4295)*2^48

/--
id: F5500
from: [I0730, E05238]
keywords: [overlapping digits, quotient split, slack words, private band]

The short two-word encoding covers the two quotient pieces.
The third word of the other encoding overlaps twelve bits.
-/
theorem short (x : ℤ) :
    ((0 ≤ x ∧ x ≤ 21990400) →
      ∃ a b : ℤ, (0 ≤ a ∧ a < 65536) ∧ (0 ≤ b ∧ b < 65536) ∧ x=a+511*b) ∧
    ((0 ≤ x ∧ x < 2^36) →
      ∃ a b c : ℤ, (0 ≤ a ∧ a < 65536) ∧ (0 ≤ b ∧ b < 65536) ∧
        (0 ≤ c ∧ c < 65536) ∧ x=a+2^16*b+2^20*c) ∧
    (∀ a b c : ℤ, (0 ≤ a ∧ a < 65536) → (0 ≤ b ∧ b < 65536) →
      (0 ≤ c ∧ c < 65536) → (0 ≤ a+511*b ∧ a+511*b < 2^25) ∧
      (0 ≤ a+2^16*b+2^20*c ∧ a+2^16*b+2^20*c < 2^37)) := by
  refine ⟨fun _ => ⟨x%511,x/511,?_⟩,fun _ => ⟨x%65536,x/65536%16,x/2^20,?_⟩,?_⟩
  all_goals intros; omega

private theorem smallMul (t h : ℤ) (ht : 0 ≤ t ∧ t ≤ 2^36) (hh : 0 ≤ h ∧ h < 2^25) :
    0 ≤ t*h ∧ t*h ≤ 2^61 :=
  ⟨mul_nonneg ht.1 hh.1,(mul_le_mul ht.2 hh.2.le hh.1 (by decide)).trans (by decide)⟩

/--
id: F5501
from: [I0730, F0058, F5500]
keywords: [integer lift, split division, quotient, signed gap, wide epsilon]

The two field equations on either side certify one oriented inequality.
No comparison of a 72-bit integer in the field is required.
-/
theorem splitCut (t h l v r : ℤ) (ht : 0 ≤ t ∧ t ≤ 2^36)
    (hh : 0 ≤ h ∧ h < 2^25) (hl : 0 ≤ l ∧ l < 2^25)
    (hv : 0 ≤ v ∧ v < 2^37) (hr : 0 ≤ r ∧ r < 2^37)
    (top : ((t*h+v:ℤ):Z) = ((E/M:ℤ):Z)) :
    ( ((t*l:ℤ):Z) = ((M*v+r:ℤ):Z) → E ≤ t*(M*h+l) ) ∧
    ( ((M*v:ℤ):Z) = ((t*l+r+1:ℤ):Z) → t*(M*h+l) < E ) := by
  have hm := smallMul t h ht hh
  have lm := smallMul t l ht hl
  have he : E/M = 184468845363200 := by decide
  have hi := Parity.no_wrap (M:=2^62) (by rw [abs_le]; omega) (by rw [abs_le]; omega)
    (by decide) top
  have id : E = t*(M*h)+M*v := by
    calc E = M*(E/M) := by decide
         _ = _ := by rw [← hi]; ring
  rw [id,mul_add t (M*h)]
  constructor <;> intro eq
  · have e := Parity.no_wrap (M:=2^62) (by rw [abs_le]; omega)
      (by unfold M; rw [abs_le]; omega) (by decide) eq
    omega
  · have e := Parity.no_wrap (M:=2^62) (by unfold M; rw [abs_le]; omega)
      (by rw [abs_le]; omega) (by decide) eq
    omega

/--
id: F5502
from: [I0730, F0058, F4228]
keywords: [energy lift, spare digits, signed height, sparse edits, Cauchy Schwarz]

After lifting the energy, the mixed moment has a linear envelope even
when a signed 16-bit height is changed by a signed multiple of 65536.
-/
theorem mixed (x y : Fin 2560 → ℤ) (d cap Q : ℤ) (hd : 0 ≤ d)
    (box : ∀ i, |x i| ≤ 98304) (err : ∀ i, |2*y i| ≤ d)
    (hc : 0 ≤ cap ∧ cap ≤ 2686977279) (hq : 0 ≤ Q ∧ Q ≤ 65535*1025)
    (e : (((∑ i, (x i)^2)+Q:ℤ):Z) = (cap:Z)) :
    (∑ i, (x i)^2)+Q=cap ∧ |∑ i, x i*y i| ≤ 1312000*d := by
  have lo : 0 ≤ ∑ i, (x i)^2 := sum_nonneg fun _ _ => sq_nonneg _
  have hi : (∑ i, (x i)^2) ≤ 2^45 := by
    refine le_trans (b := ∑ _ : Fin 2560, (98304:ℤ)^2) (sum_le_sum ?_) (by norm_num)
    intro i _
    simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) (box i) 2
  have eq := Parity.no_wrap (M:=2^46) (by rw [abs_le]; omega) (by rw [abs_le]; omega) (by decide) e
  have ey : (∑ i, (y i)^2) ≤ 640*d^2 := by
    have b : (∑ i, 4*(y i)^2) ≤ ∑ _ : Fin 2560, d^2 := by
      refine sum_le_sum fun i _ => ?_
      have h := pow_le_pow_left₀ (abs_nonneg _) (err i) 2
      rw [sq_abs] at h
      linarith
    rw [← mul_sum,sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul] at b
    omega
  have s : (∑ i, x i*y i)^2 ≤ (1312000*d)^2 := by
    calc
      _ ≤ _ := sum_mul_sq_le_sq_mul_sq univ x y
      _ ≤ 2686977279 * (640*d^2) :=
        mul_le_mul (by omega) ey (sum_nonneg fun _ _ => sq_nonneg _) (by decide)
      _ ≤ _ := by nlinarith only [sq_nonneg d]
  refine ⟨eq,?_⟩
  rw [abs_le]
  constructor <;> nlinarith only [s,hd]

/--
id: F5503
from: [I0730, F0058, F4225, F5501, F5502]
keywords: [first passing point, strict predecessor, mixed moment, field lift, hidden normalization]

Under the two cut bounds, two field checks imply both exact integer
signs even if the cuts use wider conservative remainders.
-/
theorem signs (a d R N C P G V W : ℤ) (ha : 0 < a ∧ a < d)
    (hd : d ≤ 2^36 ∧ d-a ≤ 2^20) (hr : 0 ≤ R ∧ R ≤ 2686977279)
    (hn : 0 ≤ N ∧ N ≤ 2686977279) (hq : |R-N| ≤ 65535*1025)
    (hc : |C| ≤ 1312000*d) (hp : 0 ≤ P ∧ P ≤ 2^50) (hg : 0 ≤ G ∧ G ≤ 2^50)
    (h : E ≤ d*P ∧ a*G < E) (hv : quad V) (hw : quad W)
    (e : ((d*(R-N)-P-V:ℤ):Z) = ((2*C:ℤ):Z))
    (f : ((V+W:ℤ):Z) = (((d-a)*(N+R)+G-P:ℤ):Z)) :
    d^2*(N-R)+2*d*C+E ≤ 0 ∧ 0 < 2*a*(d*N+C)-a^2*(N+R)+E := by
  have v := (four V).2 hv
  have w := (four W).2 hw
  have u : |d*(R-N)| ≤ 5*2^60 := by
    rw [abs_mul,abs_of_nonneg (by omega : 0 ≤ d)]
    exact (mul_le_mul hd.1 hq (abs_nonneg _) (by decide)).trans (by decide)
  have y : 0 ≤ (d-a)*(N+R) := mul_nonneg (by omega) (by omega)
  have z : (d-a)*(N+R) ≤ 2^54 :=
    (mul_le_mul hd.2 (show N+R ≤ 2*2686977279 by omega) (by omega) (by decide)).trans (by decide)
  rw [abs_le] at u hc
  have b := Parity.no_wrap (M:=15*2^59) (by rw [abs_le]; omega) (by rw [abs_le]; omega) (by decide) e
  have c := Parity.no_wrap (M:=2^62) (by rw [abs_le]; omega) (by rw [abs_le]; omega) (by decide) f
  have wp : (2*d-a)*N+2*C-a*R+G=W := by linarith
  constructor
  · have : 0 ≤ d*V := mul_nonneg (by omega) v.1
    nlinarith only [h.1,this,congrArg (fun t : ℤ => d*t) b]
  · have : 0 ≤ a*W := mul_nonneg ha.1.le w.1
    nlinarith only [h.2,this,congrArg (fun t : ℤ => a*t) wp]

end Akita.PrivateBand
