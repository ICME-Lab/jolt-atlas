import Akita.DyadicHead
import Akita.FactoredRows

/-! I0619. Contract the 128 lanes before multiplying by a hidden head.
The seven left columns are H, q+1, s, d, c, z and A−4295. -/
namespace Akita.HeadFold
open Finset
variable {F : Type*} [CommRing F] {J : Type*} [Fintype J]

/--
id: F4216
from: [I0619, F4213]
keywords: [field half, range read, double, rotary low, complementary guard]

The channel formulas supply the two doubled relations exactly.
-/
theorem doubled (j d c s z q x o a : F) (half : 2*j=1) :
    2*(x+j*(d-1+s)-d*o-c*a)=2*x+(d-1+s)-2*d*o-2*c*a ∧
    2*(a+65536-q-1+s+s*(x-a)-z*(o+j))=2*(a+65536-q-1+s+s*(x-a))-z*(2*o+1) := by
  constructor
  · linear_combination (d-1+s)*half
  · linear_combination -z*half

/--
id: F4217
from: [I0619, F4213, F4216, E04418]
keywords: [128 lanes, common channel basis, rotation, contraction, low, guard]

Use two time factors and one channel vector. W is its mass, X, Y
and O its contractions with input, high digit and output.
-/
theorem contract (j d c q s z u v : F) (p x a o : J → F) :
    let W := ∑ i, p i
    let X := ∑ i, p i*x i
    let Y := ∑ i, p i*a i
    let O := ∑ i, p i*o i
    (∑ i, p i *
       (u*(x i+j*(d-1+s)-d*o i-c*a i) +
        v*(a i+65536-q-1+s+s*(x i-a i)-z*(o i+j)))) =
      u*X+v*Y+(65536*v-j*u)*W -
      (q+1)*(v*W) + s*(v*(X-Y+W)+j*u*W) +
      d*(u*(j*W-O)) - c*(u*Y) - z*(v*(O+j*W)) := by
  dsimp only
  simp only [mul_sum,← sum_add_distrib,← sum_sub_distrib]
  apply sum_congr rfl
  intros
  ring

/--
id: F4218
from: [I0619, F4211, F4217, E04417]
keywords: [seven products, sumcheck, head moment, energy, direct flag, constant bias]

The contracted rotation share can bind before all seven fresh tags.
Include the original Y square with coefficient −128t₀. Include the two
public constant charges even if q or s vanishes.
-/
theorem moment (j H q s b r z A V S W X Y O u v t₀ t₁ t₂ t₃ t₄ t₅ t₆ : F) :
    let d := 64*H+r
    let c := 2*b+1-s
    H*(t₀*H) + (q+1)*(t₁*V-t₆*c-v*W+t₃*s) +
      s*(v*(X-Y+W)+j*u*W+t₂*(s-1)-t₃+t₄*b-64*t₅*H+65536*t₆) +
      d*(u*(j*W-O)+t₆) + c*(-u*Y+t₆) + z*(-v*(O+j*W)+t₅-t₆) +
      (A-4295)*(4*t₀) - 128*t₀*S =
    (-(q+1)*(v*W)+s*(v*(X-Y+W)+j*u*W)+d*(u*(j*W-O))-c*(u*Y)-z*(v*(O+j*W))) +
      32768*t₁+65536*t₆ +
      t₀*(H^2+4*A-128*S-17180)+t₁*((q+1)*V-32768)+t₂*(s*(s-1))+
      t₃*(s*q)+t₄*(s*b)+t₅*(z-64*s*H)+t₆*(d-65536*(1-s)-z-q*c) := by
  dsimp only
  ring

/--
id: F4219
from: [I0619, F4211, F4218]
keywords: [range transpose, band word, low digit, upper word, complement, offset]

Three implicit low rows have a fixed linear transpose. The left and
right band high words use the full radix. The guard has no high word.
-/
theorem limbs (i j k H q s r L U : F) :
    i*(128*H-((q+1-s)*65535+2*(1-s))-65536*L) +
    j*((q+1)*65535+1-s-64*H-65536*U) + k*(2*q-1+s-r) =
      (128*i-64*j)*H + (65535*(j-i)+2*k)*q + (65537*i-j+k)*s -
      k*r - 65536*(i*L+j*U) - 65537*i+65536*j-k := by ring

/--
id: F4220
from: [I0619, F4217, F4218]
keywords: [moment transpose, linear endpoint, carry coefficients, seven products]

After the product reduction the left and right values get independent
tags. Expose every coefficient that has to return to the original
physical columns. The observer must still mask inactive heads.
-/
theorem terminal (j H q s b r z A V W X Y O u v t₀ t₁ t₂ t₃ t₄ t₅ t₆ : F)
    (a₀ a₁ a₂ a₃ a₄ a₅ a₆ e₀ e₁ e₂ e₃ e₄ e₅ e₆ : F) :
    let d := 64*H+r
    let c := 2*b+1-s
    let m := a₄-e₁*t₆
    a₀*H + e₀*(t₀*H) + a₁*(q+1) + e₁*(t₁*V-t₆*c-v*W+t₃*s) +
      a₂*s + e₂*(v*(X-Y+W)+j*u*W+t₂*(s-1)-t₃+t₄*b-64*t₅*H+65536*t₆) +
      a₃*d + e₃*(u*(j*W-O)+t₆) + a₄*c + e₄*(-u*Y+t₆) +
      a₅*z + e₅*(-v*(O+j*W)+t₅-t₆) + a₆*(A-4295) + e₆*(4*t₀) =
      (a₀+e₀*t₀-64*e₂*t₅+64*a₃)*H + a₆*A + a₁*q + e₁*t₁*V +
      (a₂+e₁*t₃+e₂*t₂-m)*s + a₃*r + a₅*z + (2*m+e₂*t₄)*b +
      e₂*v*X - (e₂*v+e₄*u)*Y - (e₃*u+e₅*v)*O +
      a₁+m-4295*a₆ + W*(-e₁*v+e₂*(v+j*u)+e₃*j*u-e₅*j*v) +
      e₂*(-t₂-t₃+65536*t₆)+e₃*t₆+e₄*t₆+e₅*(t₅-t₆)+4*e₆*t₀ := by
  dsimp only
  ring

/--
id: F4221
from: [I0619, F4217, F4220]
keywords: [physical channel, transpose, shared time, folded basis, lane expansion]

The channel term at the final endpoint is still a single read per
input, output and high digit, after adding the uncontracted part.
-/
theorem route (u v t e₂ e₃ e₄ e₅ : F) (p x a o : J → F) :
    let X := ∑ i, p i*x i
    let Y := ∑ i, p i*a i
    let O := ∑ i, p i*o i
    u*X+v*Y+t*(e₂*v*X-(e₂*v+e₄*u)*Y-(e₃*u+e₅*v)*O) =
      ∑ i, p i*((u+t*e₂*v)*x i+(v-t*(e₂*v+e₄*u))*a i-t*(e₃*u+e₅*v)*o i) := by
  dsimp only
  simp only [mul_sum,← sum_add_distrib,← sum_sub_distrib, mul_sub]
  apply sum_congr rfl
  intros
  ring

/--
id: F4222
from: [I0619, F4167, F4218]
keywords: [shared time tags, matrix projection, disjoint rows, fixed share, joint price]

The direction and head discrepancies may share a time vector when
their row indices are disjoint. A wrong prior scalar is a fixed shift.
-/
theorem charge {K : Type} [Field K] [Fintype K] [DecidableEq K] {a b t : ℕ}
    (x : Fin a → Fin t → K) (y : Fin b → Fin t → K) (z : K)
    (bad : z ≠ 0 ∨ (∃ i j, x i j ≠ 0) ∨ ∃ i j, y i j ≠ 0)
    (s : Finset (Suffix.V K t × Suffix.V K (a+b)))
    (hit : ∀ r ∈ s, z + TwoOwners.matrix (Fin.append x y) r = 0) :
    Suffix.bound (Suffix.Q K) 2 s := by
  refine FactoredRows.shifted (Fin.append x y) z ?_ s hit
  rcases bad with h | ⟨i,j,h⟩ | ⟨i,j,h⟩
  · exact Or.inl h
  · exact Or.inr ⟨Fin.castAdd b i,j,by simpa using h⟩
  · exact Or.inr ⟨Fin.natAdd a i,j,by simpa using h⟩

/--
id: F4223
from: [I0619, F4147, F4148, F4149, E04418]
keywords: [physical alias, honest word, direct divisor, trace width, normalization]

The two additional positive-word tests do not remove an honest row.
Both aliases can use the unsigned physical layout.
-/
theorem small {S A C L U q s b r w : ℤ} (hs : SharedDivisor.low (2^53) S)
    (ok : HeadWitness.checks S A C L U q s b r w) :
    SharedDivisor.low 65536 s ∧ SharedDivisor.low 65536 (64*s*(A+C)) := by
  obtain ⟨h,ph,_,e,m,_⟩ := HeadWitness.sound _ _ _ _ _ _ _ _ _ _ hs ok
  have i := (BandCode.outputs _ _ _ _ _ ph m).2.2
  have p := m.2.2.2.2.2.2.1
  have flag := (HeadWitness.flags _ _ ok.2.2.2.2.2.2.2.1).2.1
  unfold SharedDivisor.low
  rcases flag with a|a
  · rw [a]
    norm_num
  · have u := i.mp a
    rw [a]
    omega

end Akita.HeadFold
