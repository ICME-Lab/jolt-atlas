import Akita.QuotientCorrection

/-! I0683. Two responses on the simplex (7−k,k). -/
namespace Akita.SevenWords

def first (k : ℤ) := 2*k/7
def second (k : ℤ) := 23*k/28
def good (g A a B b : ℤ) :=
  ∀ k : ℤ, 0 ≤ k → k ≤ 7 →
    (A+k*a)/(7*g) = first k ∧ (B+k*b)/(7*g) = second k

/--
id: F4739
from: [I0669, I0683, F4582, F4583, E04825]
keywords: [pointwise phase, two outputs, nonlinear correction, simplex edge]

With a freely chosen common phase, two values, zero and three,
suffice at the ordinary corner scores.
-/
theorem pointwise (k : ℤ) (lo : 0 ≤ k) (hi : k ≤ 7) :
    let p : ℤ := if 4 ≤ k ∧ k ≤ 5 then 3 else 0
    (2*k+p)/7 = first k ∧ (5*k+p)/7 = second k := by
  dsimp only [first,second]
  interval_cases k <;> decide

/--
id: F4740
from: [I0681, I0683, F4577, F4715, E04825]
keywords: [slope bound, affine read, threshold bracket, signed offset]

Just three cuts of the first response and four of the second
restrict the two slopes and both intercepts.
-/
theorem brackets (g A a B b : ℤ) (hg : 0 < g) (ok : good g A a B b) :
    0 ≤ A ∧ A+3*a < 7*g ∧ 14*g ≤ A+7*a ∧
    0 ≤ B ∧ B+b < 7*g ∧ 28*g ≤ B+5*b ∧ B+6*b < 35*g := by
  have p : 0 < 7*g := by omega
  have lo (n v : ℤ) (h : n/(7*g)=v) := (Int.le_ediv_iff_mul_le p).mp h.ge
  have hi (n v : ℤ) (h : n/(7*g)=v) :=
    (Int.ediv_lt_iff_lt_mul p).mp (show n/(7*g)<v+1 by omega)
  have h0 := lo _ _ (ok 0 (by decide) (by decide)).1
  have h3 := hi _ _ (ok 3 (by decide) (by decide)).1
  have h7 := lo _ _ (ok 7 (by decide) (by decide)).1
  have z0 := lo _ _ (ok 0 (by decide) (by decide)).2
  have z1 := hi _ _ (ok 1 (by decide) (by decide)).2
  have z5 := lo _ _ (ok 5 (by decide) (by decide)).2
  have z6 := hi _ _ (ok 6 (by decide) (by decide)).2
  norm_num [first,second] at h0 h3 h7 z0 z1 z5 z6
  omega

/--
id: F4741
from: [I0681, I0683, F4716, F4740, E04825, E04826]
keywords: [integral slope gap, fractional intercept, minimum precision, bias shift]

Matching the differences restricts the slope gap to three or
four units and confines the intercept gap strictly between two
successive units. Denominators one through four and also eight fail.
-/
theorem gaps (g A a B b : ℤ) (hg : 0 < g) (ok : good g A a B b) (align : g ∣ b-a) :
    5 ≤ g ∧ g ≠ 8 ∧
      ((b-a=3*g ∧ g < B-A ∧ B-A < 2*g) ∨ (b-a=4*g ∧ g < A-B ∧ A-B < 2*g)) := by
  obtain ⟨k,hk⟩ := align
  obtain ⟨p,q,r,u,v,w,z⟩ := brackets _ _ _ _ _ hg ok
  have lo : 2 < k := (mul_lt_mul_iff_right₀ hg).mp (by omega)
  have hi : k < 5 := (mul_lt_mul_iff_right₀ hg).mp (by omega)
  rcases (show k=3 ∨ k=4 by omega) with rfl|rfl <;> omega

/--
id: F4742
from: [I0666, I0683, F4559, F4741, E04825]
keywords: [common remainder, all precisions, impossible affine table, two-feature obstruction]

An aligned low word at just the first two inputs already gives
a contradiction. Both affine forms can have arbitrary signed biases.
-/
theorem impossible (g A a B b : ℤ) (hg : 0 < g) (ok : good g A a B b)
    (zero : A%g=B%g) (one : (A+a)%g=(B+b)%g) : False := by
  have z : g ∣ B-A := Int.modEq_iff_dvd.mp zero
  have o : g ∣ (B+b)-(A+a) := Int.modEq_iff_dvd.mp one
  have align : g ∣ b-a := by convert dvd_sub o z using 1; ring
  have no (t : ℤ) (d : g ∣ t) (lo : g < t) (hi : t < 2*g) : False := by
    obtain ⟨v,rfl⟩ := d
    have x : 1 < v := (mul_lt_mul_iff_right₀ hg).mp (by linarith)
    have y : v < 2 := (mul_lt_mul_iff_right₀ hg).mp (by linarith)
    omega
  rcases (gaps _ _ _ _ _ hg ok align).2.2 with ⟨_,l,h⟩|⟨_,l,h⟩
  · exact no _ z l h
  · exact no _ (by rw [← neg_sub B A]; exact dvd_neg.mpr z) l h

/--
id: F4743
from: [I0683, F4741, E04826]
keywords: [aligned differences, smallest dyadic grid, explicit weight choices]

Five and sixteen are attained with matched differences. With the
gap exclusions these are the smallest general and dyadic choices.
-/
theorem witnesses :
    (good 5 7 9 0 29 ∧ (5:ℤ) ∣ 29-9) ∧
      (good 16 21 29 0 93 ∧ (16:ℤ) ∣ 93-29) := by
  unfold good first second
  refine ⟨⟨?_,by decide⟩,⟨?_,by decide⟩⟩ <;> intro k lo hi <;> interval_cases k <;> decide

/--
id: F4744
from: [I0661, I0662, I0683, F4527, F4530, F4743, E04827]
keywords: [quotient correction, exceptional read, no low comparison, indicator]

At the dyadic witness the only extra test needed by the first
read is whether the retained quotient equals twelve.
-/
theorem corrected (k : ℤ) (lo : 0 ≤ k) (hi : k ≤ 7) :
    let q := 29*k/16
    (q+1)/7+(if q=12 then 1 else 0) = first k ∧ (q+4*k)/7 = second k := by
  let q := 29*k/16
  let r := 29*k%16
  have firstRead := QuotientCorrection.threshold (21+r) q 16 7 1 1
    (by decide) (by decide) (by unfold r; omega) (by decide)
  have secondRead := ReadingClasses.coarse (29*k) (4*k) 16 7 (by decide)
  rw [show 21+r+16*q=21+k*29 by unfold q r; omega] at firstRead
  rw [show 29*k+16*(4*k)=0+k*93 by ring] at secondRead
  obtain ⟨one,two⟩ := witnesses.2.1 k lo hi
  change (q+1)/7+(if q=12 then 1 else 0) = _ ∧ _
  refine ⟨?_,secondRead.symm.trans two⟩
  rw [← one,show (7:ℤ)*16=16*7 by decide,firstRead]
  unfold q r
  interval_cases k <;> decide

end Akita.SevenWords
