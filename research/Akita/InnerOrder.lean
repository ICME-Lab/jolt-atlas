import Akita.InnerEnds
import Akita.NearRatio

/-! I0698. The exact order for the short ratio comparisons.
The inputs have arbitrary dimension, signs and integer scale. -/
namespace Akita.InnerOrder
open InnerScore InnerEnds
open RatioDirection (cert code den num)
variable {I : Type} [Fintype I]

def order (R : ℤ) := max (R+1) (2*R-1)

/--
id: F4978
from: [I0684, I0696, I0698, F4754, F4971, F4976, F4977, E04943, E04945, E04946]
keywords: [short to exact, no initial box, automatic outer cut, positive scale]

The short cells enforce the exact code. No direction cap or
preliminary comparison with the rounded answer is required.
-/
theorem accepted (x h : I → ℤ) (a b R E : ℤ) (hr : 0<R)
    (ha : 0<a) (hb : 0<b) (hn : 0<num x h)
    (eq : E=b*num x h-a*den R h) (fit : order R*|E|<den R h)
    (all : cells x h a b E) : cert x h R (num x h) (den R h) := by
  have first := lt_of_le_of_lt (mul_le_mul_of_nonneg_right
    (le_max_left (R+1) (2*R-1)) (abs_nonneg E)) fit
  have second := lt_of_le_of_lt (mul_le_mul_of_nonneg_right
    (le_max_right (R+1) (2*R-1)) (abs_nonneg E)) fit
  have cap := bound x h a b R E ha hr eq all first
  refine ⟨hn,RatioDirection.positive R h hr,mul_comm _ _,funext fun i => ?_⟩
  exact (transfer _ _ _ _ a _ _ _ hn hb hr eq (cap i) second
    (raw x h a b R E hn ha hb hr eq all i)).mpr (all i)

/--
id: F4979
from: [I0684, I0696, I0698, F4756, F4760, F4761, F4899, F4973, F4977, E04945, E04946]
keywords: [exact to short, honest row, nearest output, inner order]

The honest direction already has a radius bound. Only the inner
threshold order is needed for this direction of the implication.
-/
theorem covered (x h : I → ℤ) (a b R E p q : ℤ) (hr : 0<R) (ha : 0<a) (hb : 0<b)
    (eq : E=b*num x h-a*den R h) (fit : (2*R-1)*|E|<den R h)
    (ok : cert x h R p q) : cells x h a b E := by
  have full := NearRatio.full _ _ _ _ _ hr ok
  have up := fun z (_ : RatioBox.bounded z R) => RatioDirection.upper _ _ _ _ _ full z
  have cap := RatioBox.closed x R _ _ hr full.1 up
  rw [full.2.2.2] at cap
  intro i
  have room := axis _ _ _ _ _ _ _ full.1 full.2.1 ha hb hr eq fit
    (RatioBox.axis x _ _ _ hr up i)
  exact (transfer _ _ _ _ a _ _ _ full.1 hb hr eq (cap i) fit
    (fun _ => room)).mp (congrFun full.2.2.2 i)

/--
id: F4980
from: [I0684, I0696, I0698, F4894, F4978, F4979, E04946]
keywords: [exact equivalence, ratio normalization, interior thresholds, unrestricted dimension]

At R≥2 the common order is exactly 2R−1. The original
numerator and denominator are those of the candidate row.
-/
theorem inner (x h : I → ℤ) (a b R E : ℤ) (hr : 2≤R)
    (ha : 0<a) (hb : 0<b) (hn : 0<num x h)
    (eq : E=b*num x h-a*den R h) (fit : (2*R-1)*|E|<den R h) :
    cells x h a b E ↔ ∃ p q, cert x h R p q := by
  constructor
  · intro all
    have same : order R=2*R-1 := by unfold order; omega
    exact ⟨_,_,accepted x h a b R E (by omega) ha hb hn eq (by rw [same]; exact fit) all⟩
  · rintro ⟨p,q,ok⟩
    exact covered x h a b R E p q (by omega) ha hb eq fit ok

/--
id: F4981
from: [I0684, I0696, I0698, F4761, F4972, F4978, E04943, E04946]
keywords: [unit radius, scalar obstruction, direction overflow, sharp order]

At radius one, order one cannot ensure either the direction cap
or rounding equivalence. Order two suffices by the general theorem.
-/
theorem unit :
    let x := fun _ : Unit => (2:ℤ)
    let E := num x x-den 1 x
    cells x x 1 1 E ∧ |E| < den 1 x ∧ ¬∃ p q, cert x x 1 p q := by
  intro x E
  have t := sharp 1 (by decide)
  refine ⟨t.1,by simpa only [one_mul] using t.2.1,?_⟩
  rintro ⟨p,q,ok⟩
  have cap := RatioBox.closed x 1 p q (by decide) ok.1
    (fun z _ => RatioDirection.upper _ _ _ _ _ ok z)
  rw [ok.2.2.2] at cap
  exact t.2.2 cap

end Akita.InnerOrder
