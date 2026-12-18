import Akita.StrictChain
import Akita.SwitchedTail
import Akita.ScreenProduct

/-! I0779. Recover the actual coarse norm first. Only then is the
residual energy below P. Nothing assumes an honest choice of query. -/
namespace Akita.Q4Screen
open Finset RoundTie HeadCover

abbrev Row := Fin 2560 → ℤ
abbrev Word := Fin 151936
abbrev Z := ZMod P
abbrev Ymax : ℤ := 517540608
abbrev Wmax : ℤ := 6575
abbrev U : ℤ := 4194304
abbrev MaxNorm : ℤ := 2686977279
abbrev lineCap (s : ℤ) := min 32767 ((4294967295-Ymax)/s)

def gained (gain h : Row) : Row := fun i => gain i*h i
def score (v : ℤ) := PolicyPrefix.round U v
def cutoff (v : ℤ) := v*U-U/2-1
def margin (w q : Row) (s R e v : ℤ) := cutoff v / s - R*e - dot w q

structure Header where
  step : ℤ
  e : ℤ
  norm : ℤ
  error : ℤ
  hs : 8192≤step ∧ step≤8192*256
  he : 0≤e ∧ e≤26
  hn : 0≤norm ∧ norm≤(lineCap step)^2
  hr : 0≤error ∧ error≤(step*e)^2

structure Words (q : Row) : Prop where
  signed : ∀ i, -32768≤q i ∧ q i<32768

structure Checks (a : Header) (y q : Row) : Prop where
  norm : (HeadCover.sq q : Z)=a.norm
  error : (HeadCover.sq (diff 1 a.step y q) : Z)=a.error

/--
id: F5826
from: [I0779, F3950, E05504]
keywords: [Q40, gained direction, registered maximum, squared radius]

Only the row norm and the registered gain bound are needed to
cap the entire gained vector.
-/
theorem gain (g h : Row) (bound : ∀ i, |g i|≤9984)
    (energy : HeadCover.sq h≤MaxNorm) :
    HeadCover.sq (gained g h)≤Ymax^2 := by
  calc
    _ ≤ 9984^2*HeadCover.sq h := by
      unfold HeadCover.sq gained
      rw [mul_sum]
      apply sum_le_sum
      intro i _
      have u := pow_le_pow_left₀ (abs_nonneg _) (bound i) 2
      rw [sq_abs] at u
      rw [mul_pow]
      exact mul_le_mul_of_nonneg_right u (sq_nonneg _)
    _ ≤ 9984^2*MaxNorm := mul_le_mul_of_nonneg_left energy (by decide)
    _ ≤ _ := by decide

/--
id: F5827
from: [I0779, F0058, F5783, E05504]
keywords: [coarse query, signed word, unordered query, norm claim]

Lift the word norm prior to using any claimed step-dependent cap.
-/
theorem query (a : Header) (y q : Row) (src : Words q) (check : Checks a y q) :
    HeadCover.sq q=a.norm := by
  have lo : 0≤HeadCover.sq q := sum_nonneg fun _ _ => sq_nonneg _
  have hi : HeadCover.sq q≤2560*32768^2 := by
    have p := sum_le_sum (s:=(univ : Finset (Fin 2560))) (f:=fun i => q i^2)
      (g:=fun _ => (32768:ℤ)^2) fun i _ => by
        have u := src.signed i
        nlinarith [mul_nonneg (show 0≤32768-q i by omega) (show 0≤q i+32768 by omega)]
    simpa only [HeadCover.sq,sum_const,nsmul_eq_mul,card_univ,Fintype.card_fin,
      Int.cast_ofNat, Nat.cast_ofNat] using p
  have up : 0≤lineCap a.step ∧ lineCap a.step≤32767 := by
    have pos := a.hs.1
    exact ⟨le_min (by decide) (Int.ediv_nonneg (by decide) (by omega)),min_le_left _ _⟩
  refine SwitchedTail.lift ⟨lo,hi.trans_lt (by decide)⟩
    ⟨a.hn.1,a.hn.2.trans_lt ?_⟩ check.norm
  exact (pow_le_pow_left₀ up.1 up.2 2).trans_lt (by decide)

/--
id: F5828
from: [I0779, F3950, F1114]
keywords: [integer triangle inequality, energy, coarse error, signed dot product]

The unsigned residual bound uses an integer dot product estimate.
-/
theorem triangle (y q : Row) (s a b : ℤ) (hs : 0≤s) (ha : 0≤a) (hb : 0≤b)
    (hy : HeadCover.sq y≤a^2) (hq : HeadCover.sq q≤b^2) :
    HeadCover.sq (diff 1 s y q)≤(a+s*b)^2 := by
  have e : HeadCover.sq (diff 1 s y q) =
      HeadCover.sq y-2*s*dot y q+s^2*HeadCover.sq q := by
    unfold HeadCover.sq diff dot
    rw [mul_sum,mul_sum,← sum_sub_distrib,← sum_add_distrib]
    exact sum_congr rfl fun _ _ => by ring
  rw [e]
  have d := (ReadoutGrid.twoSided y q a b ha hb hy hq).1
  nlinarith only [hy,mul_le_mul_of_nonneg_left d hs,mul_le_mul_of_nonneg_left hq (sq_nonneg s)]

/--
id: F5829
from: [I0779, F5783, F5826, F5827, F5828, E05504]
keywords: [residual energy, unsigned lift, error radius, adaptive scale]

Even the largest admitted aggregate cannot wrap modulo P. The
reader can supply the step and query adaptively before the test.
-/
theorem liftBoth (a : Header) (y q : Row) (hy : HeadCover.sq y≤Ymax^2)
    (src : Words q) (check : Checks a y q) :
    HeadCover.sq q=a.norm ∧ HeadCover.sq (diff 1 a.step y q)=a.error := by
  have h := query a y q src check
  have hs : 0<a.step := by have := a.hs; omega
  have hb : 0≤lineCap a.step :=
    le_min (by decide) (Int.ediv_nonneg (by decide) hs.le)
  have up := (Int.le_ediv_iff_mul_le hs).mp
    (show lineCap a.step≤(4294967295-Ymax)/a.step from min_le_right _ _)
  have cap : Ymax+a.step*lineCap a.step≤4294967295 := by rw [mul_comm]; omega
  have hi := triangle y q a.step Ymax (lineCap a.step) hs.le (by decide) hb hy
    (h.trans_le a.hn.2)
  have small := hi.trans (pow_le_pow_left₀ (add_nonneg (by decide) (mul_nonneg hs.le hb)) cap 2)
  have er := mul_le_mul a.hs.2 a.he.2 a.he.1 (by decide)
  have rhs := a.hr.2.trans (pow_le_pow_left₀ (mul_nonneg hs.le a.he.1) er 2)
  refine ⟨h,SwitchedTail.lift ⟨?_,small.trans_lt (by decide)⟩
    ⟨a.hr.1,rhs.trans_lt (by decide)⟩ check.error⟩
  exact sum_nonneg fun _ _ => sq_nonneg _


/--
id: F5830
from: [I0779, F0058, F3950, F5826]
keywords: [exact listed logit, signed dot product, score lift, registered norm]

The exact list can be chosen adversarially. Its modular scores must
be genuine at every listed ID.
-/
theorem listed (w y : Row) (raw : ℤ) (hy : HeadCover.sq y≤Ymax^2)
    (hw : HeadCover.sq w≤Wmax^2) (hr : |raw|≤Wmax*Ymax)
    (test : (raw:Z)=(dot w y:Z)) : raw=dot w y := by
  exact Parity.no_wrap hr (abs_le.mpr (ReadoutGrid.twoSided w y Wmax Ymax
    (by decide) (by decide) hw hy)) (by decide) test

/--
id: F5831
from: [I0779, F3777, F5830]
keywords: [signed rounding, public cutoff, exact edges, signed machine width]

The integer score fits the i32 wire sort and the public cutoff
is bounded even when negative.
-/
theorem cutBounds (raw : ℤ) (h : |raw|≤Wmax*Ymax) :
    -2^31≤score raw ∧ score raw<2^31 ∧ |cutoff (score raw)|≤2^42 := by
  have p := (PolicyPrefix.exactCell raw U (score raw) (by decide)).mp rfl
  rw [abs_le] at h
  rw [abs_le]
  unfold Wmax Ymax at h
  unfold cutoff U at *
  omega

/--
id: F5832
from: [I0779, F0058, F3950, F5827, F5831]
keywords: [coarse screen, twenty-bit word, unlisted margin, nonnegative residue]

Lift only the unlisted margin. Listed words use a separate raw
check, so their offset is irrelevant to strict exclusion.
-/
theorem displacement (a : Header) (w q : Row) (R pivot k : ℤ)
    (hr : 0≤R ∧ R≤Wmax) (hw : HeadCover.sq w≤R^2) (hq : HeadCover.sq q=a.norm)
    (pivotBound : |pivot|≤Wmax*Ymax)
    (width : 0≤k ∧ k<2^20)
    (eq : (margin w q a.step R a.e (score pivot):Z)=k) :
    0≤margin w q a.step R a.e (score pivot) := by
  have pos : 0<a.step := by have := a.hs; omega
  have cn : 0≤lineCap a.step :=
    le_min (by decide) (Int.ediv_nonneg (by decide) pos.le)
  have hn : HeadCover.sq q≤32767^2 :=
    hq.trans_le (a.hn.2.trans (pow_le_pow_left₀ cn (min_le_left _ _) 2))
  have b := ReadoutGrid.twoSided w q Wmax 32767 (by decide) (by decide)
    (hw.trans (pow_le_pow_left₀ hr.1 hr.2 2)) hn
  have re := mul_le_mul hr.2 a.he.2 a.he.1 (by decide)
  have re0 := mul_nonneg hr.1 a.he.1
  have h := abs_le.mp (cutBounds pivot pivotBound).2.2
  have u : -(2^42)≤cutoff (score pivot)/a.step := by
    rw [Int.le_ediv_iff_mul_le pos]
    linarith
  have v : cutoff (score pivot)/a.step < 2^42+1 := by
    rw [Int.ediv_lt_iff_lt_mul pos]
    linarith
  have tiny : |margin w q a.step R a.e (score pivot)|≤2^43 := by
    unfold margin
    unfold Wmax at b re
    rw [abs_le]
    omega
  rw [Parity.no_wrap tiny (by rw [abs_le]; omega : |k|≤2^43)
    (p:=P) (by decide) eq]
  exact width.1

/--
id: F5833
from: [I0779, F3776, F3951, F5829, F5832]
keywords: [unlisted score, exclusion, exact shortlist, adaptive approximation]

The last retained exact score strictly beats every unlisted
score. This also excludes an earlier ID tying after rounding.
-/
theorem exclusion (a : Header) (w y q : Row) (R pivot k : ℤ)
    (hr : 0≤R ∧ R≤Wmax) (hw : HeadCover.sq w≤R^2)
    (hy : HeadCover.sq y≤Ymax^2) (src : Words q) (check : Checks a y q)
    (pivotBound : |pivot|≤Wmax*Ymax) (width : 0≤k ∧ k<2^20)
    (eq : (margin w q a.step R a.e (score pivot):Z)=k) :
    score (dot w y)<score pivot := by
  obtain ⟨norm,er⟩ := liftBoth a y q hy src check
  have pos : 0<a.step := by have := a.hs; omega
  have am := displacement a w q R pivot k hr hw norm pivotBound width eq
  have hi := (ReadoutGrid.sandwich w y q a.step R a.e (cutoff (score pivot))
    pos hr.1 a.he.1 hw (er.trans_le a.hr.2)).2
  have p : 0≤(cutoff (score pivot)-dot w y)/a.step := am.trans hi
  rw [Int.le_ediv_iff_mul_le pos,zero_mul] at p
  have h := (PolicyPrefix.atMost (dot w y) U (score pivot-1) (by decide)).mpr
    (by unfold cutoff at p; rw [sub_add_cancel]; omega)
  change PolicyPrefix.round U (dot w y)<score pivot
  omega

end Akita.Q4Screen
