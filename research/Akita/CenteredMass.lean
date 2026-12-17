import Akita.JointColumn

/-! I0611. Internalize a mass crossing without multiplying the
unknown deficit by a value projection at the terminal. -/
namespace Akita.CenteredMass
open Finset RoundTie
variable {J : Type*} [Fintype J]

/--
id: F4132
from: [I0611, F3800, E04327]
keywords: [mass crossing, signed slack, derivative bound, causal keys]

A local constraint on every adjacent pair controls both slacks
even when all keys have the same score.
-/
theorem triangle (e f : J → ℤ)
    (edge : ∀ i, 1949*(f i-e i-1) ≤ e i)
    (pass : ∑ i, e i ≤ 4096) (fail : 4096 < ∑ i, f i) :
    0 ≤ 4096-∑ i, e i ∧ 0 ≤ ∑ i, f i-4097 ∧
    (4096-∑ i, e i)+(∑ i, f i-4097) ≤ (Fintype.card J:ℤ)+1 := by
  have n := sum_le_sum (s:=univ) fun i _ => edge i
  rw [← mul_sum,sum_sub_distrib,sum_sub_distrib,sum_const,card_univ,nsmul_eq_mul] at n
  omega

/--
id: F4133
from: [I0611, F4132, E04327]
keywords: [mass deficit, predecessor excess, unsigned word, complete certificate]

The two sums need only two nonnegative words for all supported
contexts. An observed empirical limit is unnecessary.
-/
theorem short (e f : J → ℤ) (width : Fintype.card J ≤ 65534)
    (edge : ∀ i, 1949*(f i-e i-1) ≤ e i) :
    (∑ i, e i ≤ 4096 ∧ 4096 < ∑ i, f i) ↔
      ∃ u v : ℤ, 0 ≤ u ∧ u < 65536 ∧ 0 ≤ v ∧ v < 65536 ∧
        ∑ i, e i = 4096-u ∧ ∑ i, f i = 4097+v := by
  constructor
  · rintro ⟨p,q⟩
    have g := triangle e f edge p q
    exact ⟨4096-∑ i, e i,∑ i, f i-4097,by omega⟩
  · rintro ⟨u,v,h⟩
    omega

/--
id: F4134
from: [I0611, F0058, F4133, E04323]
keywords: [integer lift, common mass, crossing test, modular equality]

A word for each slack suffices for the converse using only ordinary
mass bounds and the common projection equations.
-/
theorem recover (e f : J → ℤ) (u v : ℤ) (width : Fintype.card J ≤ 65534)
    (he : ∀ i, 0 ≤ e i ∧ e i ≤ 4097) (hf : ∀ i, 0 ≤ f i ∧ f i ≤ 4097)
    (hu : 0 ≤ u ∧ u < 65536) (hv : 0 ≤ v ∧ v < 65536)
    (a : ((∑ i, e i:ℤ) : ZMod P) = ((4096-u:ℤ) : ZMod P))
    (b : ((∑ i, f i:ℤ) : ZMod P) = ((4097+v:ℤ) : ZMod P)) :
    ∑ i, e i = 4096-u ∧ ∑ i, f i = 4097+v ∧
    ∑ i, e i ≤ 4096 ∧ 4096 < ∑ i, f i := by
  have cap (x : J → ℤ) (hx : ∀ i, 0 ≤ x i ∧ x i ≤ 4097) : |∑ i, x i| ≤ 2^29 := by
    have h := sum_le_sum (s:=univ) fun i _ => (hx i).2
    rw [sum_const,card_univ,nsmul_eq_mul] at h
    rw [abs_of_nonneg (sum_nonneg fun i _ => (hx i).1)]
    omega
  have i := Parity.no_wrap (cap e he) (by rw [abs_le]; omega) (by decide) a
  have j := Parity.no_wrap (cap f hf) (by rw [abs_le]; omega) (by decide) b
  omega

/--
id: F4135
from: [I0611, I0580, E04323, E04325]
keywords: [common mass, centered attention, diagonal fill, exact integer output]

The replacement is an integer identity before any reduction to the
field. A subsequent rounding sees the very same numerator.
-/
theorem diagonal (e y : J → ℤ) (d m : ℤ) :
    (∑ i, e i*y i)+(m-∑ i, e i)*d = m*d+∑ i, e i*(y i-d) := by
  simp only [mul_sub,sub_mul,sum_sub_distrib,sum_mul]
  ring

/--
id: F4136
from: [I0611, I0580, F3882, F4135, E04323, E04325]
keywords: [guarded lookup, coefficient two, slack target, value difference]

The missing coefficient restores the centered output and the two
tagged row sums. The diagonal term has known mass m. No slack
is multiplied by an unknown output in the new target.
-/
theorem coefficient {F : Type*} [Field F] (e f y : J → F) (d t u v m : F) :
    t*m*d+∑ i, (JointColumn.gap (t*(y i-d)+u) v * JointColumn.line (f i) (e i)).coeff 2 =
    t*((∑ i, y i*e i)+(m-∑ i, e i)*d)+u*(∑ i, e i)+v*(∑ i, f i) := by
  have point (i : J) :
      (JointColumn.gap (t*(y i-d)+u) v * JointColumn.line (f i) (e i)).coeff 2 =
        t*(y i*e i) - (t*d)*e i + u*e i + v*f i := by
    rw [(JointColumn.address _ _ _ _ (0:F)).1]
    ring
  simp_rw [point]
  rw [sum_add_distrib,sum_add_distrib,sum_sub_distrib,← mul_sum,← mul_sum,← mul_sum,← mul_sum]
  ring

/--
id: F4137
from: [I0611, I0149, I0433, F2953, F4135, E04323, E04325]
keywords: [reflected attention, row sums, transpose, prefix, suffix]

A masked linear read of centered values needs the original weighted
column sums and the original row sums, for any coefficient matrix.
-/
theorem transpose {F : Type*} [CommRing F] (w : J → J → F) (t y : J → F) :
    (∑ i, ∑ j, w i j*t i*(y j-y i)) =
      ∑ j, ((∑ i, w i j*t i)-t j*(∑ k, w j k))*y j := by
  simp only [mul_sub,sub_mul,sum_sub_distrib]
  congr 1
  · rw [sum_comm]
    exact sum_congr rfl fun j _ => (sum_mul _ _ _).symm
  · apply sum_congr rfl
    intro i _
    rw [← sum_mul,← sum_mul,mul_comm (∑ k, w i k)]

end Akita.CenteredMass
