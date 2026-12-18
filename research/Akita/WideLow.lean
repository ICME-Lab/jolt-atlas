import Akita.FinePrefix
import Akita.IntervalStride

/-! I0647. Move the complementary range to the implicit low word. -/
namespace Akita.WideLow
open SharedDivisor IntervalStride
abbrev B : ℤ := 65536
def width (a c : ℤ) := B+(a-1)*c
def denom (a b c : ℤ) := B+(B*a*b-1)*c
def test (a b c W R : ℤ) :=
  ∃ u e : ℤ, low B u ∧ low b e ∧
    low W (R-a*c*(u+B*e)) ∧ low W (R-a*c*(u+B*e)+W-width a c)

/--
id: F4440
from: [I0647, F1749]
keywords: [overlapping remainder, placement, wide low word]

After moving a subdivisions to the low side, the low width covers
the new stride, and the last endpoint still gives the divisor.
-/
theorem geometry (a b c W : ℤ) (pos : 1 ≤ a) (step : 1 ≤ c ∧ c ≤ B)
    (room : a*B ≤ W) :
    0 < a*c ∧ a*c ≤ width a c ∧ width a c ≤ W ∧
    width a c+a*c*(B*b-1) = denom a b c := by
  refine ⟨mul_pos pos step.1,?_,?_,?_⟩
  · unfold width
    linarith only [step.2]
  · unfold width
    linarith only [room,mul_le_mul_of_nonneg_left step.2 (show 0 ≤ a-1 by omega)]
  · unfold width denom
    ring

/--
id: F4441
from: [I0647]
keywords: [range complement, common alphabet, virtual low]

Two queries in the same wide alphabet enforce the shorter width
exactly. The upper limit remains exclusive.
-/
theorem two (W w l : ℤ) (room : w ≤ W) :
    (low W l ∧ low W (l+W-w)) ↔ low w l := by
  unfold low
  omega

/--
id: F4442
from: [I0647, F1749, F4440, F4441]
keywords: [wide band, signed upper word, high bits, exact image]

The word pair and the two wide checks cover precisely the biased
residual interval, including both ends of every overlap.
-/
theorem image (a b c W R : ℤ) (pos : 1 ≤ a) (high : 1 ≤ b)
    (step : 1 ≤ c ∧ c ≤ B) (room : a*B ≤ W) :
    test a b c W R ↔ low (denom a b c) R := by
  obtain ⟨ac,fit,le,atEnd⟩ := geometry a b c W pos step room
  have q : 0 ≤ B*b-1 := by unfold B; omega
  rw [← atEnd, ← IntervalStride.image _ _ _ _ q ⟨ac,fit⟩]
  constructor
  · rintro ⟨u,e,⟨ul,ur⟩,⟨el,er⟩,hl,hr⟩
    refine ⟨u+B*e,?_,?_,(two _ _ _ le).mp ⟨hl,hr⟩⟩ <;> unfold B at * <;> omega
  rintro ⟨k,kl,kr,h⟩
  have d : k%B+B*(k/B)=k := Int.emod_add_mul_ediv _ _
  refine ⟨k%B,k/B,?_,?_,?_⟩
  · unfold low B
    omega
  · unfold low B at *
    omega
  rw [d]
  exact (two _ _ _ le).mpr h

/--
id: F4443
from: [I0647, F1749, F4442]
keywords: [digit reconstruction, joint range, bias, ladder]

A passing new representation has an old one with identical bias.
This equivalence does not require the upper or low digits to be unique.
-/
theorem recover (a b c W R : ℤ) (pos : 1 ≤ a) (high : 1 ≤ b)
    (step : 1 ≤ c ∧ c ≤ B) (room : a*B ≤ W) :
    test a b c W R ↔ ∃ u l, low (B*a*b) u ∧ low B l ∧ R=c*u+l := by
  have prod : 1 ≤ a*b := one_le_mul_of_one_le_of_one_le pos high
  have ub : 0 ≤ B*a*b-1 := by rw [mul_assoc]; unfold B; omega
  rw [image _ _ _ _ _ pos high step room]
  unfold denom
  rw [mul_comm (B*a*b-1),← IntervalStride.image _ _ _ _ ub ⟨step.1,step.2⟩]
  constructor
  · rintro ⟨k,kl,kr,r⟩
    exact ⟨k,R-c*k,⟨kl,by omega⟩,r,by ring⟩
  rintro ⟨u,l,⟨ul,ur⟩,lo,e⟩
  exact ⟨u,ul,by omega,by rwa [e,add_sub_cancel_left]⟩

/--
id: F4444
from: [I0647, F4421, F4443]
keywords: [Q40, normalized direction, bounded local coordinate, rounding]

Even before identifying the modular source with a true residual
update, the reconstructed integer is short and rounds to the given h.
-/
theorem candidate (p : RegisteredRow.Point) (a b W h R : ℤ)
    (pos : 1 ≤ a) (high : 1 ≤ b) (room : a*B ≤ W)
    (prod : p.m=B*a*b) (step : 1 ≤ p.c ∧ p.c ≤ B) (short : |h| ≤ 98304)
    (valid : test a b p.c W R) :
    let x := p.d*h+R-p.d/2
    |x| < 2^57 ∧ |x| ≤ 2^62 ∧ RadiusCrossing.rn x p.d=h := by
  obtain ⟨u,l,hu,hl,e⟩ := (recover a b p.c W R pos high step room).mp valid
  rw [← prod] at hu
  dsimp only
  rw [e,← add_assoc]
  exact FinePrefix.candidate p _ _ _ short hu hl

/--
id: F4445
from: [I0647, F4441]
keywords: [range complement, nonwrapping lift, width, shared histogram]

When both lookups give small representatives, their field relation
implies the exact low interval. No prior integer for a virtual low
is needed. The marked alphabet must already be authenticated.
-/
theorem lift (W w l r : ℤ) (cap : W ≤ 2^24) (span : 1 ≤ w ∧ w ≤ W)
    (hl : low W l) (hr : low W r)
    (eq : (r:WideDirection.Z)=((l+W-w:ℤ):WideDirection.Z)) :
    low w l ∧ r=l+W-w := by
  have bound : |l+W-w| ≤ 2^25 := by unfold low at hl; rw [abs_le]; omega
  have other : |r| ≤ 2^24 := by unfold low at hr; rw [abs_le]; omega
  have same : r=l+W-w := by
    simpa using WeakDivision.integer (P:=RoundTie.P) 1 _ _ _ _
      bound other (by norm_num [RoundTie.P]) (by simpa using eq)
  exact ⟨(two _ _ _ span.2).mp ⟨hl,by rwa [← same]⟩,same⟩

/--
id: F4446
from: [I0647, F4442]
keywords: [direction band, shared vocabulary, bit allocation, virtual remainder]

A 20-bit alphabet consumes four high bits. Only the excess over
twenty can remain outside the upper word, at most four bits here.
-/
theorem split (k : ℕ) (band : 16 ≤ k ∧ k ≤ 24) :
    let a : ℤ := 2^(min k 20-16)
    let b : ℤ := 2^(k-20)
    1 ≤ a ∧ 1 ≤ b ∧ b ≤ 16 ∧ B*a*b=2^k ∧ a*B ≤ 2^20 ∧ (k ≤ 20 → b=1) := by
  obtain ⟨l,r⟩ := band
  interval_cases k <;> decide

/--
id: F4447
from: [I0647, F4339, F4441]
keywords: [implicit residual, range projection, hidden stride, shared weights]

The two virtual queries carry the same low expression. The additional
part is affine in c. It can be charged to the existing stride read.
-/
theorem terminal {K : Type} [CommRing K] (x h u e B' a c m w q f g : K) :
    let d := B'+(m-1)*c
    let l := x+q-d*h-a*c*(u+B'*e)
    f*l+g*(l+w-(B'+(a-1)*c)) =
      (f+g)*(x+q-B'*h)+g*(w-B')-
      c*((f+g)*((m-1)*h+a*(u+B'*e))+g*(a-1)) := by
  dsimp only
  ring

end Akita.WideLow
