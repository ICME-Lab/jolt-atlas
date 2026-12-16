import Akita.RotaryRectangle
import Akita.ParityPair

/-! I0494. One range per rounded channel, with shared row scalars. -/
namespace Akita.SparseMean
open RoundTie Quotient Finset
noncomputable section
abbrev B : ℤ := 65536
def word (a : ℤ) := 0 ≤ a ∧ a < B
def scale (d : ℤ) := 65535/d+1

/--
id: F3352
from: [I0494, F1740, F1750, E03516, E03517]
keywords: [row scale, Q10 attention, 16-bit alphabet, two windows]

Every admissible row has a scale with a one-word overlap.
-/
theorem choose (d : ℤ) (hd : 127 ≤ d ∧ d ≤ 130048) :
    1 ≤ scale d ∧ scale d ≤ 517 ∧ word (scale d*d-B) := by
  have pos : 0 < d := by omega
  have sm := Int.emod_lt_of_pos (65535:ℤ) pos
  have nn := Int.emod_nonneg 65535 (ne_of_gt pos)
  have eq := Int.emod_add_mul_ediv 65535 d
  have n := Int.ediv_nonneg (by decide : (0:ℤ) ≤ 65535) pos.le
  have k := mul_le_mul_of_nonneg_right hd.1 n
  unfold scale word B
  rw [add_mul,one_mul,mul_comm (65535/d)]
  by_cases u : d ≤ 65535
  · omega
  · have z := Int.ediv_eq_zero_of_lt (by decide : (0:ℤ) ≤ 65535) (by omega : 65535 < d)
    rw [z,mul_zero]
    omega

/--
id: F3353
from: [I0494, F1739, F1740, E03515, E03516]
keywords: [overlapping intervals, public exception, sparse selector, exact image]

The lower and upper copies can share the same ordinary table.
-/
theorem cover (a t : ℤ) (ha : word a) :
    (∃ b y : ℤ, (b=0 ∨ b=1) ∧ word y ∧ t=y+a*b) ↔ 0 ≤ t ∧ t < B+a := by
  unfold word at *
  constructor
  · rintro ⟨b,y,h,hy,rfl⟩
    rcases h with rfl|rfl <;> simp only [mul_zero,mul_one] <;> omega
  · intro h
    by_cases lt : t < B
    · exact ⟨0,t,Or.inl rfl,by omega,by ring⟩
    · exact ⟨1,t-a,Or.inr rfl,by omega,by ring⟩

/--
id: F3354
from: [I0494, F0648, F1755, F2474, F3352, F3353, E03517]
keywords: [odd scale, parity, integer quotient, negative tie, common offset]

One parity choice works for every correct channel in a row.
-/
theorem complete (n d o : ℤ) (hd : 127 ≤ d ∧ d ≤ 130048)
    (ok : o=(2*n+d)/(2*d)) :
    let s := scale d
    let e := if s%2=1 then d%2 else 0
    ∃ b y : ℤ, (b=0 ∨ b=1) ∧ word y ∧
      s*(lo n d o-e)=2*(y+(s*d-B)*b) := by
  let s := scale d
  let e := if s%2=1 then d%2 else 0
  let H := lo n d o
  have ⟨hs,_,ha⟩ := choose d hd
  change 1 ≤ s at hs
  have r := (rounding n d o 1024 (by omega)).mpr ok
  unfold hi at r
  have hp : H%2=d%2 := by unfold H lo; rw [mul_assoc 2 d o]; omega
  have ev : s*(H-e)%2=0 := by
    rw [Int.mul_emod]
    unfold e
    split
    · have t : (H-d%2)%2=0 := by omega
      rw [t,mul_zero]; decide
    · have t : s%2=0 := by omega
      rw [t,zero_mul]; decide
  have le : 0 ≤ H-e := by unfold e H; split <;> omega
  have lt : H-e < 2*d := by unfold e H; split <;> omega
  have l := mul_nonneg (show 0 ≤ s by omega) le
  have h := mul_lt_mul_of_pos_left lt (show 0 < s by omega)
  rw [mul_left_comm s 2 d] at h
  obtain ⟨b,y,hb,hy,k⟩ := (cover (s*d-B) (s*(H-e)/2) ha).mpr (by omega)
  exact ⟨b,y,hb,hy,show s*(H-e)=2*(y+(s*d-B)*b) by omega⟩

/--
id: F3355
from: [I0494, F0648, F1755, F2474, F3353, E03517]
keywords: [parity guard, upper endpoint, sparse rounding, channel quotient]

An untrusted one-bit subtraction cannot admit the forbidden
upper endpoint when it is zero on even scales.
-/
theorem sound (n d o s e a b y : ℤ) (hd : 0 < d ∧ d ≤ 130048)
    (hs : 0 < s) (he : e=0 ∨ e=1 ∧ s%2=1) (ha : word a)
    (hb : b=0 ∨ b=1) (hy : word y) (row : s*d=B+a)
    (eq : s*(lo n d o-e)=2*(y+a*b)) :
    o=(2*n+d)/(2*d) := by
  have h := (cover a _ ha).mp ⟨b,y,hb,hy,rfl⟩
  have l : 0 ≤ lo n d o-e := (mul_nonneg_iff_of_pos_left hs).mp (by omega)
  have u : lo n d o-e < 2*d := by
    apply (mul_lt_mul_iff_right₀ hs).mp
    rw [mul_left_comm s 2 d,row]
    omega
  have k : lo n d o < 2*d := by
    rcases he with z|⟨z,j⟩
    · omega
    by_contra bad
    have v : (lo n d o-e)%2=1 := by omega
    have q := congrArg (fun a : ℤ => a%2) eq
    change (s*(lo n d o-e))%2=(2*(y+a*b))%2 at q
    rw [Int.mul_emod,j,v] at q
    omega
  apply (rounding n d o 1024 hd).mp
  unfold hi
  omega

/--
id: F3356
from: [I0494, F0058, F3351, F3353, F3355, E03517]
keywords: [field lifting, one scalar range, integer mean, loose output, sparse directory]

Both equalities lift under the same loose initial output
bound as the two-slack control.
-/
theorem checked (n d o s e a b y : ℤ) (hd : 0 < d ∧ d ≤ 130048)
    (hn : |n| ≤ 2^47) (ho : |o| ≤ RotaryRectangle.cap)
    (hs : 0 < s ∧ s ≤ 517) (he : e=0 ∨ e=1 ∧ s%2=1)
    (ha : word a) (hb : b=0 ∨ b=1) (hy : word y)
    (row : ((s*d:ℤ):ZMod P)=((B+a:ℤ):ZMod P))
    (eq : ((s*(lo n d o-e):ℤ):ZMod P)=((2*(y+a*b):ℤ):ZMod P)) :
    o=(2*n+d)/(2*d) := by
  have absS : |s| ≤ 517 := by rw [abs_of_pos hs.1]; exact hs.2
  have absD : |d| ≤ 130048 := by rw [abs_of_pos hd.1]; exact hd.2
  have sd : |s*d| ≤ 517*130048 := by
    rw [abs_mul]
    exact mul_le_mul absS absD (abs_nonneg _) (by decide)
  have do' : |d*o| ≤ 130048*RotaryRectangle.cap := by
    rw [abs_mul]
    exact mul_le_mul absD ho (abs_nonneg _) (by decide)
  have h : |lo n d o-e| ≤ (2:ℤ)^49 := by
    unfold lo
    rw [mul_assoc 2 d o]
    unfold RotaryRectangle.cap at do'
    rw [abs_le] at hn do' ⊢
    omega
  have l : |s*(lo n d o-e)| ≤ (2:ℤ)^59 := by
    rw [abs_mul]
    exact (mul_le_mul absS h (abs_nonneg _) (by decide)).trans (by decide)
  apply sound n d o s e a b y hd hs.1 he ha hb hy
  · unfold word B at ha
    apply Parity.no_wrap (M:=2^27) (sd.trans (by decide)) _ (by decide) row
    unfold B
    rw [abs_le]
    omega
  · have z := (cover a _ ha).mp ⟨b,y,hb,hy,rfl⟩
    apply Parity.no_wrap (M:=2^59) l _ (by decide) eq
    unfold word B at ha
    unfold B at z
    rw [abs_le]
    omega

/--
id: F3357
from: [I0494, F1748, F2477, E03516, E03517]
keywords: [attention projection, value vector, public selector, sparse transpose]

The feature weights on the numerator are unchanged.
-/
theorem projection {F J : Type*} [CommRing F] [Fintype J]
    (w n o b : J → F) (s d e A : F) :
    (∑ j, w j * (s*(2*n j+d-2*d*o j-e)-2*(s*d-A)*b j)) =
      s*(2*(∑ j, w j*n j)+(d-e)*(∑ j, w j)-2*d*(∑ j, w j*(o j+b j))) +
      2*A*(∑ j, w j*b j) := by
  simp only [mul_sum, ← sum_add_distrib, ← sum_sub_distrib]
  exact sum_congr rfl fun _ _ => by ring

end
end Akita.SparseMean
