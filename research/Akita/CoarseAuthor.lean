import Akita.CoarseCells
import Akita.BalancedDigits

/-! I0692. The high word approximates a rational residual. Its
weighted rounding error is the short moment checked by the reader. -/
namespace Akita.CoarseAuthor
open Finset RatioDirection CoarseMoment CoarseCells
variable {I : Type} [Fintype I]

def top (x h : I → ℤ) (p q K : ℤ) (i : I) := 2*K*(q*x i-p*h i)

def witness (x h u l : I → ℤ) (A c B K U V T : ℤ) :=
  cells x h u l c B ∧ (∀ i, |u i| ≤ U) ∧ (∀ i, |l i| ≤ V) ∧ |moment h u K A| ≤ T

/--
id: F4844
from: [I0446, I0692, F3039, E04887]
keywords: [nearest integer, signed rounding, endpoint inclusion, stride error]

The closed error bound includes the allowed negative half tie.
-/
theorem half (x p z : ℤ) (hp : 0 < p) (eq : RadiusCrossing.rn x p=z) :
    |2*(x-p*z)| ≤ p := by
  obtain ⟨a,b⟩ := (RadiusCrossing.nearest _ _ _ hp).mp eq
  exact abs_le.mpr ⟨a,b.le⟩

/--
id: F4845
from: [I0684, I0690, I0692, F4768, F4844, E04879, E04887]
keywords: [ideal projection, exact balance, rational scale, signed high digit]

Before rounding, the weighted projection of the ideal digits is
integral. The whole closed alphabet suffices even at equality.
-/
theorem ideal (x h : I → ℤ) (A p q K : ℤ) (ok : valid x h A p q) (hk : 0 < K) :
    p*(K*(A-RatioDirection.norm h))=∑ i, h i*top x h p q K i ∧
      ∀ i, |top x h p q K i| ≤ p*K := by
  constructor
  · have eq : (∑ i, h i*top x h p q K i)=K*(q*num x h-2*p*RatioDirection.norm h) := by
      simp only [num,RatioDirection.norm,mul_sum,← sum_sub_distrib]
      exact sum_congr rfl fun i _ => by unfold top; ring
    rw [eq,ok.2.2.1]
    unfold D
    ring
  · intro i
    have bd := half (q*x i) p (h i) ok.1 (congrFun ok.2.2.2 i)
    rw [top,mul_comm 2 K,mul_assoc,abs_mul,abs_of_pos hk,mul_comm p K]
    exact mul_le_mul_of_nonneg_left bd hk.le

/--
id: F4846
from: [I0691, I0692, E04879, E04887]
keywords: [low digit, centered decomposition, product error, integer cancellation]

Only the center error, stride product error and one high step
remain after scaling the exact low word by twice p q.
-/
theorem low (x h u p q c B K H C V : ℤ)
    (hp : 0 < p) (hq : 0 < q) (hb : 0 < B) (cap : |h| ≤ H)
    (cell : |2*(q*x-p*h)| ≤ p) (center : |2*(p-c*q)| ≤ q)
    (stride : |p-2*B*K*q| ≤ C*q) (near : |p*u-2*K*(q*x-p*h)| ≤ p)
    (room : H+C+2*B ≤ 2*V) :
    |x-c*h-B*u| ≤ V := by
  have a := mul_le_mul (mul_le_mul_of_nonneg_left center hp.le) cap (abs_nonneg _)
    (mul_nonneg hp.le hq.le)
  have b := mul_le_mul stride cell (abs_nonneg _) ((abs_nonneg _).trans stride)
  have d := mul_le_mul_of_nonneg_left near (show 0 ≤ 2*B*q by positivity)
  have id : 2*p*q*(x-c*h-B*u)=p*(2*(p-c*q))*h+
      (p-2*B*K*q)*(2*(q*x-p*h))-2*B*q*(p*u-2*K*(q*x-p*h)) := by ring
  apply le_of_mul_le_mul_left _ (show 0 < 2*p*q by positivity)
  rw [← abs_of_pos (show 0 < 2*p*q by positivity),← abs_mul,abs_of_pos (show 0 < 2*p*q by positivity),id]
  apply (abs_sub _ _).trans
  apply (add_le_add (abs_add_le _ _) le_rfl).trans
  rw [abs_mul,abs_mul p,abs_of_pos hp,abs_mul (p-2*B*K*q),abs_mul (2*B*q),
    abs_of_pos (show 0 < 2*B*q by positivity)]
  linarith only [a,b,d,mul_le_mul_of_nonneg_left room (mul_pos hp hq).le]

/--
id: F4847
from: [I0690, I0691, I0692, F4829, F4844, F4845, F4846, E04887]
keywords: [honest generation, short moment, balanced high digit, redundant low word]

For any smaller high range, it suffices that every ideal digit fit
there. The same construction works with a zero moment if the
magnitude gaps allow exact weighted rounding.
-/
theorem produce (x h : I → ℤ) (A p q c B K H C U V T : ℤ) (ok : valid x h A p q)
    (hk : 0 < K) (hb : 0 < B) (hu : 0 < U) (ht : 0 ≤ T)
    (cap : ∀ i, |h i| ≤ H) (center : |2*(p-c*q)| ≤ q)
    (stride : |p-2*B*K*q| ≤ C*q) (room : H+C+2*B ≤ 2*V)
    (fit : ∀ i, |top x h p q K i| ≤ p*U) (gap : BalancedDigits.enough h T) :
    ∃ u l, witness x h u l A c B K U V T := by
  obtain ⟨u,near,mt⟩ := BalancedDigits.round h _ p _ U T ok.1 hu ht gap fit
    (ideal x h A p q K ok hk).1
  refine ⟨u,fun i => x i-c*h i-B*u i,fun i => by ring,fun i => (near i).1,?_,?_⟩
  · intro i
    exact low _ _ _ _ _ _ _ _ _ _ _ ok.1 ok.2.1 hb (cap i)
      (half _ _ _ ok.1 (congrFun ok.2.2.2 i)) center stride (near i).2 room
  · have eq : moment h u K A = -(K*(A-RatioDirection.norm h)-∑ i, h i*u i) := by
      unfold moment
      simp_rw [mul_comm (u _) (h _)]
      ring
    rw [eq,abs_neg]
    exact mt

/--
id: F4848
from: [I0690, I0692, F4828, F4845, F4847, E04845, E04887]
keywords: [full alphabet, unconditional rounding, honest coverage, half tie]

Including both endpoints and allowing half the largest direction
word rounded down requires no assumptions on the distribution.
-/
theorem full (x h : I → ℤ) (A p q c B K H C V : ℤ) (ok : valid x h A p q)
    (hk : 0 < K) (hb : 0 < B) (nn : 0 ≤ H)
    (cap : ∀ i, |h i| ≤ H) (center : |2*(p-c*q)| ≤ q)
    (stride : |p-2*B*K*q| ≤ C*q) (room : H+C+2*B ≤ 2*V) :
    ∃ u l, witness x h u l A c B K K V (H/2) :=
  produce x h A p q c B K H C K V (H/2) ok hk hb hk (by omega) cap center stride room
    (ideal x h A p q K ok hk).2 (BalancedDigits.uniform h H cap)

end Akita.CoarseAuthor
