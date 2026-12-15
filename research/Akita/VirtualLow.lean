import Akita.TraceInputs
import Akita.RotatedRead

/-! I0243 and I0244. A single common model point after a lookup on
an uncommitted low digit. The two families can use different integer
scales without changing the quadratic continuation. -/
namespace Akita.VirtualLow
noncomputable section
open Finset Suffix Transcript TraceInputs Tagged RowCheck
variable {F I J : Type*} [Field F] {p : ℕ}

/--
id: F1611
from: [I0244]
keywords: [integer quotient, signed shift, alignment, floor division]

Multiplying the signed numerator and denominator by t before splitting
off a low digit preserves the prescribed quotient, including at ties.
Here a is the unrounded integer plus half the scale. -/
theorem aligned (a t m b w : ℤ) (ht : 0 < t) (hb : 0 < b)
    (scale : t*m = b*w) : t*a/b/w = a/m := by
  rw [Int.ediv_ediv_of_nonneg hb.le, ← scale, Int.mul_ediv_mul_of_pos _ _ ht]

/--
id: F1612
from: [I0244, F1611]
keywords: [virtual low digit, signed quotient, witness construction]

A separate high and low part always exist for the true quotient.
No divisibility condition is required on an untrusted high part. -/
theorem complete (a t m b w : ℤ) (ht : 0 < t) (hb : 0 < b) (hw : 0 < w)
    (scale : t*m = b*w) :
    ∃ l h : ℤ, 0 ≤ l ∧ l < b ∧ 0 ≤ h ∧ h < w ∧
      t*a = l + b*(h+w*(a/m)) := by
  refine ⟨t*a%b, t*a/b%w, Int.emod_nonneg _ hb.ne', Int.emod_lt_of_pos _ hb,
    Int.emod_nonneg _ hw.ne', Int.emod_lt_of_pos _ hw, ?_⟩
  rw [← aligned _ _ _ _ _ ht hb scale, Int.emod_add_mul_ediv, Int.emod_add_mul_ediv]

/--
id: F1613
from: [I0244]
keywords: [modular wraparound, virtual digit, integer lift, signed numerator]

The virtual digit equation has no alias under explicit bounds on
the scaled product and the packed key, for characteristic above 2^61. -/
theorem lift [CharP F p] (hp : 2^61 < p) (t z h b g l : ℤ)
    (prod : |t*z| ≤ 2^60) (offset : 0 ≤ t*h ∧ t*h ≤ 2^27)
    (key : |b*g| ≤ 2^58) (low : 0 ≤ l ∧ l < b) (limit : b ≤ 2^28)
    (eq : (t:F)*(z+h) = l+(b:F)*g) :
    t*(z+h) = l+b*g := by
  have cast : ((t*(z+h)-(l+b*g) : ℤ):F) = 0 := by
    push_cast
    exact sub_eq_zero.mpr eq
  have dvd := (CharP.intCast_eq_zero_iff _ p _).mp cast
  have small : |t*(z+h)-(l+b*g)| < (p:ℤ) := by
    rw [mul_add]
    rw [abs_le] at prod key
    exact abs_lt.mpr ⟨by omega, by omega⟩
  have zero := Int.eq_zero_of_dvd_of_nonneg_of_lt (abs_nonneg _) small ((dvd_abs _ _).mpr dvd)
  exact sub_eq_zero.mp (abs_eq_zero.mp zero)

/--
id: F1614
from: [I0244, F1611, F1613]
keywords: [virtual low digit, packed quotient, integer shift, field equality]

A range-checked virtual digit and a bounded packed integer g suffice.
The special case w = 1 needs only the original signed quotient. -/
theorem recover [CharP F p] (hp : 2^61 < p) (t z h b w g l : ℤ)
    (ht : 0 < t) (scale : t*(2*h) = b*w)
    (prod : |t*z| ≤ 2^60) (offset : 0 ≤ t*h ∧ t*h ≤ 2^27)
    (key : |b*g| ≤ 2^58) (low : 0 ≤ l ∧ l < b) (limit : b ≤ 2^28)
    (eq : (t:F)*(z+h) = l+(b:F)*g) :
    (z+h)/(2*h) = g/w := by
  have e := lift hp _ _ _ _ _ _ prod offset key low limit eq
  rw [← aligned (z+h) _ _ _ _ ht (by omega) scale, e, mul_comm b g,
    Int.add_mul_ediv_right _ _ (by omega), Int.ediv_eq_zero_of_lt low.1 low.2, zero_add]

/--
id: F1615
from: [I0244]
keywords: [packed clamp, signed lookup, integer quotient, interval]

Checking this half-open interval for the packed key imposes exactly
the reference wide range on its quotient. -/
theorem interval (g w : ℤ) (hw : 0 < w) :
    (-32768*w ≤ g ∧ g < 32640*w) ↔ (-32768 ≤ g/w ∧ g/w ≤ 32639) := by
  rw [← Int.le_ediv_iff_mul_le hw, ← Int.ediv_lt_iff_lt_mul hw]
  omega

/--
id: F1616
from: [I0243]
keywords: [rotary embedding, transpose, adjacent features, public coefficient]

Moving the forward rotation to the output weights only requires
an exchange of the two adjacent coefficients and the indicated signs. -/
theorem pair (c s a d u v : F) :
    a*(c*u-s*v) + d*(s*u+c*v) = (c*a+s*d)*u + (c*d-s*a)*v := by
  ring

variable [Fintype I] [Fintype J]
def mix (w : I → F) (x : I → J → F) (j : J) := ∑ i, w i*x i j
def read (q x : J → F) : F := ∑ j, q j*x j

/--
id: F1617
from: [I0243]
keywords: [common model point, row projection, tag absorption, multilinear evaluation]

At one terminal, two different class multipliers can both enter the
original tags. The three fixed high row bits can be among the old
weights. Neither multiplier needs to be nonzero. -/
theorem combine (a d : F) (w v : I → F) (q : J → F) (x : I → J → F) :
    a*read q (mix w x) + d*read q (mix v x) =
      ∑ i, (a*w i+d*v i)*read q (x i) := by
  unfold read mix
  simp only [mul_sum, ← sum_add_distrib]
  rw [sum_comm]
  apply sum_congr rfl
  intro i _
  apply sum_congr rfl
  intro j _
  ring

variable [Fintype F] [DecidableEq F]

/--
id: F1618
from: [I0243, F0745, F1599]
keywords: [quadratic sumcheck, lookup continuation, adaptive soundness, common model point]

For a fixed nonzero error entering the public transpose, the four
successive difference trees cost at most 204 field units. This
assumes authentic final factors. The initial lookup error and model
binding are separate. Each later tree can depend on the whole prefix. -/
theorem risk (q : Good F 1) (c : Good F 2) (u : Good F 9)
    (z : F) (nz : z ≠ 0) (s : Messages F 1 17)
    (col : V F 17 → Messages F 1 20)
    (feat : V F 17 → V F 20 → Messages F 2 10)
    (time : V F 17 → V F 20 → V F 10 → Messages F 9 10)
    (a : Finset (V F 17 × V F 20 × V F 10 × V F 10))
    (ok : ∀ r ∈ a, run (time r.1 r.2.1 r.2.2.1)
       (run (feat r.1 r.2.1) (run (col r.1) (run s z r.1) r.2.1) r.2.2.1) r.2.2.2 = 0) :
    bound (Q F) 204 a := by
  refine appendRisk (d:=170) q s _ nz _ ?_
  intro r nr
  refine appendRisk (d:=130) q (col r) _ nr _ ?_
  intro v nv
  refine appendRisk (d:=100) c (feat r v) _ nv _ ?_
  intro x nx
  refine EmbeddingLink.transcript u (time r v x) _ nx _ ?_
  intro y hy
  exact ok (r,v,x,y) (by simpa only [sectionAt, mem_filter, mem_univ, true_and] using hy)
end
end Akita.VirtualLow
