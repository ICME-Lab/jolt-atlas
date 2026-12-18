import Akita.TagPrice

/-! I0717, I0718. Separate the honest and unconditional radii of a short answer. -/
namespace Akita.AnswerPair
open SharedDivisor (low)

def safe (f : ℤ → ℤ → ℤ) (K : ℤ) :=
  ∀ a b, low 16384 a → low 16384 b → |f a b|≤K
def onto (f : ℤ → ℤ → ℤ) (L : ℤ) :=
  ∀ y, |y|≤L → ∃ a b, low 16384 a ∧ low 16384 b ∧ f a b=y
def plain (t a b : ℤ) := (2*t-1)*a+b-16383*t

/--
id: F5411
from: [I0717, I0718, F5380, F5382, E05137, E05146]
keywords: [direct masks, short encoding, honest radius, endpoint]

The wide map covers a symmetric honest interval one step inside
the unconditional radius.
-/
theorem wide : safe ReplyAddress.direct 67108863 ∧ onto ReplyAddress.direct 67108862 := by
  refine ⟨fun _ _ x y => (ReplyAddress.safe _ _ x y).1,?_⟩
  intro y h
  rw [abs_le] at h
  exact ReplyAddress.encode y (by unfold ReplyAddress.K; omega) (by unfold ReplyAddress.K; omega)

/--
id: F5412
from: [I0717, I0718, F5380, F5383, E05137, E05146]
keywords: [four flips, short encoding, symmetric interval]

The other endpoint map realizes the full radius for four answers.
-/
theorem four : safe ReplyAddress.cross 33554431 ∧ onto ReplyAddress.cross 33554431 :=
  ⟨fun _ _ x y => (ReplyAddress.safe _ _ x y).2.1,ReplyAddress.encodeCross⟩

/--
id: F5413
from: [I0717, I0718, F5380, E05146]
keywords: [plain address, two digits, affine reply, unconditional range]

Any positive integral stride parameter bounds every raw pair.
-/
theorem small (t : ℤ) (pos : 1≤t) : safe (plain t) (16383*t) := by
  intro a b x y
  have p : 0≤2*t-1 := by omega
  have h := mul_nonneg p x.1
  have k := mul_le_mul_of_nonneg_left (show a≤16383 from Int.le_sub_one_of_lt x.2) p
  unfold plain
  rw [abs_le]
  constructor <;> linarith [y.1,y.2]

/--
id: F5414
from: [I0717, I0718, F5382, F5383, F5413, E05146]
keywords: [plain address, saturating quotient, overlapping intervals, preimage]

For stride through 16383 all integers in that interval occur.
Saturate the first word when the quotient is too large.
-/
theorem full (t : ℤ) (pos : 1≤t) (cap : t≤8192) : onto (plain t) (16383*t) := by
  intro y h
  rw [abs_le] at h
  let c := 2*t-1
  let z := y+16383*t
  have cp : 0<c := by unfold c; omega
  have zp : 0≤z := by unfold z; omega
  have e := Int.mul_ediv_add_emod z c
  have rem := Int.emod_lt_of_pos z cp
  have rp := Int.emod_nonneg z cp.ne'
  unfold plain
  by_cases a : z/c<16384
  · refine ⟨z/c,z%c,⟨Int.ediv_nonneg zp cp.le,a⟩,⟨rp,?_⟩,?_⟩
    · exact lt_trans rem (show c < 16384 by unfold c; omega)
    · change c*(z/c)+z%c-16383*t=y
      rw [e]
      unfold z
      ring
  · have ge := mul_le_mul_of_nonneg_left (show 16384≤z/c by omega) cp.le
    refine ⟨16383,z-c*16383,by unfold low; decide,⟨by linarith,?_⟩,?_⟩
    · unfold z c
      omega
    · unfold c z
      ring

end Akita.AnswerPair
