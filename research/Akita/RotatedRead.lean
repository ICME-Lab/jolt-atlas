import Akita.Rotated
import Mathlib.Tactic.FieldSimp

/-! I0242. The public dual of a rotation on the integer product trace.
Here h is half the division scale, including layers that only rescale. -/
namespace Akita.RotatedRead

variable {F : Type*} [Field F] {p : ℕ}

def read (c s u v a b : F) : F :=
  (c*a-s*b)/(c^2+s^2)*u + (s*a+c*b)/(c^2+s^2)*v

/--
id: F1605
from: [I0242]
keywords: [rotary embedding, inverse transpose, output projection]

Transporting the public coefficients preserves every linear read of
the two products on the Boolean trace. -/
theorem transport (c s x y a b : F) (h : c^2+s^2 ≠ 0) :
    read c s (c*x-s*y) (s*x+c*y) a b = a*x+b*y := by
  unfold read
  field_simp
  ring

/--
id: F1606
from: [I0242, F1605]
keywords: [rotary embedding, linear read, separation, determinant]

For any nondegenerate public pair, agreement for all projections
characterizes the two equations. This statement quantifies over all
coefficients, without assuming soundness for a particular draw. -/
theorem characterize (c s x y u v : F) (h : c^2+s^2 ≠ 0) :
    (∀ a b, read c s u v a b = a*x+b*y) ↔ u=c*x-s*y ∧ v=s*x+c*y := by
  constructor
  · intro e
    have first := e c (-s)
    have second := e s c
    unfold read at first second
    rw [show c*c-s*(-s)=c^2+s^2 by ring, show s*c+c*(-s)=0 by ring,
      div_self h, zero_div, one_mul, zero_mul, add_zero] at first
    rw [show c*s-s*c=0 by ring, show s*s+c*c=c^2+s^2 by ring,
      div_self h, zero_div, one_mul, zero_mul, zero_add] at second
    exact ⟨by rw [first]; ring, second⟩
  · rintro ⟨rfl,rfl⟩ a b
    exact transport _ _ _ _ _ _ h

/--
id: F1607
from: [I0242]
keywords: [Maverick, query projection, W13, activation bound, dot product]

A raw projection fits the integer range used below before either
rounding or rotation. The signed bound includes the low W13 endpoint. -/
theorem row (w x : Fin 5120 → ℤ) (hw : ∀ i, |w i| ≤ 4096)
    (hx : ∀ i, |x i| ≤ 2047) :
    |∑ i, w i*x i| ≤ 42928701440 := by
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  calc
    _ ≤ ∑ _ : Fin 5120, (4096:ℤ)*2047 := by
      exact Finset.sum_le_sum fun i _ => by
        rw [abs_mul]
        exact mul_le_mul (hw i) (hx i) (abs_nonneg _) (by decide)
    _ = _ := by norm_num

def unshift (h y r : ℤ) : ℤ := y*(2*h)+r-h

/--
id: F1608
from: [I0242]
keywords: [rounded quotient, signed remainder, ties up, Euclidean division]

The interval for the remainder recovers the exact integer quotient,
including negative inputs and ties. -/
theorem quotient (h y r : ℤ) (hr : 0 ≤ r ∧ r < 2*h) :
    (unshift h y r+h)/(2*h) = y := by
  rw [show unshift h y r+h=r+y*(2*h) by unfold unshift; ring,
    Int.add_mul_ediv_right _ _ (by omega), Int.ediv_eq_zero_of_lt hr.1 hr.2, zero_add]

/--
id: F1609
from: [I0242]
keywords: [integer lifting, rotary embedding, bounded residual, modular wraparound]

One rotation component lifts under bounds on its factors and shifted
output. This includes every applied query and key shift through 28. -/
theorem lift [CharP F p] (hp : 2^49 < p) (c s x y h z r : ℤ)
    (hc : |c| ≤ 4096) (hs : |s| ≤ 4096)
    (hx : |x| ≤ 42928701440) (hy : |y| ≤ 42928701440)
    (hh : h ≤ 134217728) (hz : -32768 ≤ z ∧ z ≤ 32639) (hr : 0 ≤ r ∧ r < 2*h)
    (e : (unshift h z r : F) = (c:F)*x+(s:F)*y) :
    unshift h z r = c*x+s*y := by
  have term := mul_le_mul hc hx (abs_nonneg _) (by decide)
  have term' := mul_le_mul hs hy (abs_nonneg _) (by decide)
  have prod : |z*(2*h)| ≤ 32768*268435456 := by
    rw [abs_mul]
    exact mul_le_mul (abs_le.mpr ⟨by omega, by omega⟩)
      (abs_le.mpr ⟨by omega, by omega⟩) (abs_nonneg _) (by decide)
  rw [← abs_mul, abs_le] at term term'
  rw [abs_le] at prod
  have cast : ((unshift h z r-(c*x+s*y) : ℤ):F)=0 := by
    rw [Int.cast_sub, Int.cast_add, Int.cast_mul, Int.cast_mul]
    exact sub_eq_zero.mpr e
  have dvd := (CharP.intCast_eq_zero_iff _ p _).mp cast
  have small : |unshift h z r-(c*x+s*y)| < (p:ℤ) := by
    unfold unshift
    exact abs_lt.mpr ⟨by omega, by omega⟩
  have zero := Int.eq_zero_of_dvd_of_nonneg_of_lt (abs_nonneg _) small ((dvd_abs _ _).mpr dvd)
  exact sub_eq_zero.mp (abs_eq_zero.mp zero)

/--
id: F1610
from: [I0242, F1606, F1608, F1609]
keywords: [rotary embedding, integer projection, quotient reconstruction, trace verification]

If all transported reads agree under the stated bounds, both wide
values equal the prescribed rounded rotated products as integers. -/
theorem recover [CharP F p] (hp : 2^49 < p) (c s x y h u v r t : ℤ)
    (hc : |c| ≤ 4096) (hs : |s| ≤ 4096)
    (hx : |x| ≤ 42928701440) (hy : |y| ≤ 42928701440)
    (hh : h ≤ 134217728) (hu : -32768 ≤ u ∧ u ≤ 32639) (hv : -32768 ≤ v ∧ v ≤ 32639)
    (hr : 0 ≤ r ∧ r < 2*h) (ht : 0 ≤ t ∧ t < 2*h)
    (det : (c:F)^2+(s:F)^2 ≠ 0)
    (agree : ∀ a b, read (c:F) s (unshift h u r) (unshift h v t) a b = a*x+b*y) :
    (c*x-s*y+h)/(2*h)=u ∧ (s*x+c*y+h)/(2*h)=v := by
  obtain ⟨a,b⟩ := (characterize _ _ _ _ _ _ det).mp agree
  have first := lift (F:=F) hp c (-s) x y h u r hc (by rwa [abs_neg]) hx hy hh hu hr
    (by rw [Int.cast_neg, neg_mul, ← sub_eq_add_neg]; exact a)
  have second := lift (F:=F) hp s c x y h v t hs hc hx hy hh hv ht b
  rw [neg_mul, ← sub_eq_add_neg] at first
  rw [← first, ← second]
  exact ⟨quotient _ _ _ hr, quotient _ _ _ ht⟩

end Akita.RotatedRead
