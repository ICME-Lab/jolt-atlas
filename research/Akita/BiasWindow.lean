import Akita.MassAxes

/-! I0679. Admission under an offline additive correction to a
public product. Every bound concerns integer coefficients. -/
namespace Akita.BiasWindow
open Finset
variable {I : Type*} [Fintype I]

def low (c a : ℤ) := if a < 0 then c-1 else -c
def high (c a : ℤ) := if a < 0 then -c else c-1
def start (c L : ℤ) (w : I → ℤ) := L - ∑ i, w i * low c (w i)
def span (c : ℤ) (w : I → ℤ) := (2*c-1) * ∑ i, |w i|
def fits (c L U : ℤ) (w : I → ℤ) (b : ℤ) :=
  ∀ x : I → ℤ, (∀ i, -c ≤ x i ∧ x i < c) →
    L ≤ (∑ i, w i*x i)+b ∧ (∑ i, w i*x i)+b ≤ U

/--
id: F4668
from: [I0679, F2127, F2732, E04782]
keywords: [signed endpoint, fixed bias, asymmetric input, rectangular range]

An independent signed digit box gives a full interval of feasible
biases. Necessity requires only the two endpoint inputs.
-/
theorem interval (c L U : ℤ) (w : I → ℤ) (b : ℤ) (hc : 1 ≤ c) :
    fits c L U w b ↔ start c L w ≤ b ∧ b ≤ start c L w + (U-L-span c w) := by
  let l (i : I) := low c (w i)
  let h (i : I) := high c (w i)
  have ok (i : I) (t : ℤ) (ht : -c ≤ t ∧ t < c) :
      w i*l i ≤ w i*t ∧ w i*t ≤ w i*h i := by
    unfold l h low high
    split_ifs with neg
    · exact ⟨mul_le_mul_of_nonpos_left (by omega) neg.le,
        mul_le_mul_of_nonpos_left ht.1 neg.le⟩
    · exact ⟨mul_le_mul_of_nonneg_left ht.1 (by omega),
        mul_le_mul_of_nonneg_left (by omega) (by omega)⟩
  have eq := DerivedCommitment.extrema (fun _ : I => fun t => -c ≤ t ∧ t < c)
    (fun i t => w i*t) l h (fun i => by unfold l low; split <;> omega)
    (fun i => by unfold h high; split <;> omega) ok (L-b) (U-b)
  have gap : ∑ i, w i*h i = (∑ i, w i*l i) + span c w := by
    unfold span
    rw [mul_sum,← sum_add_distrib]
    refine sum_congr rfl fun i _ => ?_
    unfold l h low high
    split_ifs with neg
    · rw [abs_of_neg neg]
      ring
    · rw [abs_of_nonneg (le_of_not_gt neg)]
      ring
  unfold fits start
  simp only [← sub_le_iff_le_add,← le_sub_iff_add_le]
  rw [eq,gap]
  unfold l
  omega

/--
id: F4669
from: [I0679, F4668, F2727, F2732, E04782]
keywords: [capacity, signed 16-bit, radix 24, fixed shift, sharp budget]

For one coefficient, even a symmetric limit of 32767 permits
exactly the same maximum mass with a free origin as signed i16.
-/
theorem capacity (w : I → ℤ) (L : ℤ) (hl : L = -32768 ∨ L = -32767) :
    (∃ b, fits 12 L 32767 w b) ↔ ∑ i, |w i| ≤ 2849 := by
  constructor
  · rintro ⟨b,h⟩
    have v := (interval _ _ _ _ _ (by decide)).mp h
    unfold span at v
    omega
  · intro h
    refine ⟨start 12 L w,(interval _ _ _ _ _ (by decide)).mpr ⟨le_rfl,?_⟩⟩
    unfold span
    omega

/--
id: F4670
from: [I0679, F2732, F4668, E04782]
keywords: [biased origin, signed imbalance, input span, midpoint]

Twice the lower allowable correction depends on the signed
sum and the span. No product input is needed to compute it.
-/
theorem midpoint (c L : ℤ) (w : I → ℤ) :
    2 * start c L w = 2*L + span c w + ∑ i, w i := by
  unfold start span
  rw [mul_sub,add_assoc]
  have e : -(2 * ∑ i, w i * low c (w i)) = (2*c-1) * ∑ i, |w i| + ∑ i, w i := by
    rw [mul_sum,mul_sum,← sum_neg_distrib,← sum_add_distrib]
    refine sum_congr rfl fun i _ => ?_
    unfold low
    split
    · next lt => rw [abs_of_neg lt]; ring
    · next ge => rw [abs_of_nonneg (le_of_not_gt ge)]; ring
  rw [← e,sub_eq_add_neg]

/--
id: F4671
from: [I0679, F4668, F4670, E04782]
keywords: [signed response origin, eight-unit grid, common correction, partial degree]

One bias computed from the full signed sum handles every submask
when omitted multipliers can be zero.
-/
theorem rounded (w : I → ℤ) (hw : ∑ i, |w i| ≤ 2849) :
    fits 12 (-32768) 32767 w (8 * (((∑ i, w i)+7)/16)) := by
  rw [interval _ _ _ _ _ (by decide)]
  have h := midpoint 12 (-32768) w
  unfold span at *
  omega

/--
id: F4672
from: [I0679, F2130, F2131, E04783]
keywords: [static image, aligned action, additive correction, ordinary outer map]

One extra fixed inner image suffices for a given correction table,
independent of the public selector. The outer map is arbitrary.
-/
theorem registered {R X Y C : Type*} [CommRing R] [AddCommGroup X] [Module R X]
    [AddCommGroup Y] [Module R Y] (A : X →ₗ[R] Y) (outer : Y → C)
    (w : I → X) (s : I → R) (b : X) :
    outer ((∑ i, s i • A (w i)) + A b) = outer (A ((∑ i, s i • w i) + b)) := by
  rw [map_add]
  exact DerivedCommitment.ringImage A (fun y => outer (y + A b)) w s

end Akita.BiasWindow
