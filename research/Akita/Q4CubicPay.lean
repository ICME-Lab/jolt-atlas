import Akita.Q4ProjectPay

/-! I0810. Substitute the low histogram values and remove the
untransmitted coefficient without assuming the polynomial check. -/
namespace Akita.Q4CubicPay
open Q4Field Q4Raw Q4Payable Q4ReadPlanes Q4Coefficients Q4Bags Q4Histogram
  Q4InnerPay Q4Column Q4Limbs Polynomial Finset RowCheck
open scoped Q4Field
noncomputable section
set_option maxRecDepth 4096
variable {Ω : Type*} {n : ℕ} {I : Type} [Fintype I] (s : Q4Bill.Lane n Ω I) (w : Ω)

def slopes : Lines := fun i =>
  -alpha (s.q.hist w) (s.b.r.b.a.e.symm i).1 *
    eqWeight (s.b.r.b.a.x w) (s.b.r.b.a.e.symm i).2

omit [Fintype I] in
/--
id: F6674
from: [I0810, F6226, F6560]
keywords: [histogram limb reads, projected slope, column weight, public projections]

Use equality of low projections, without assuming validity
of any histogram or any late column message.
-/
theorem low (e : Q4End.hist s w) (h : Q4Signed.Low s.q w) :
    coeff s.b.r.b.a w=slopes s w := by
  funext i
  rw [Q4Bags.coeff,spread,slopes,e.2,Q4Limbs.readout _ _ h.1,neg_neg,e.1]

def constant (m : E[X]) (z : E) := m.coeff 0+m.coeff 1*z+m.coeff 3*z^3

/--
id: F6675
from: [I0810, F6043, F6661]
keywords: [posted state, missing coefficient, cubic evaluation, cancellation]

The correction uses the three outer coefficients, not the
private coefficient. It works even at the zero challenge.
-/
theorem remove (v : Input) (z g t d : E) (h : v.m.coeff 2=t-d) :
    g-v.m.eval z+z^2*t=g-constant v.m z+z^2*d := by
  have c : v.m.natDegree<4 := Nat.lt_succ_of_le v.cubic
  simp only [eval_eq_sum_range' c,sum_range_succ,sum_range_zero,h,constant]
  ring

def paid (x : Raw) :=
  let b := s.b.r.b.a
  let z := b.z.get w
  b.g w-constant (b.v w).m z+
    z^2*adjust (s.b.r.a w) (s.b.r.p w) (s.b.r.q.get w) x

def column (x : Raw) :=
  let b := s.b.r.b.a
  labels (Q4State.book (vary (s.b.r.a w) x)) (slopes s w) (b.z.get w)-b.t w-
    b.y.get w*HistogramColumn.unit (Q4Carry.theta (b.x w))*
      ∑ j, Q4Rational.div (s.b.r.b.q w j)

omit [Fintype I] in
/--
id: F6676
from: [I0810, F6661, F6663, F6674, F6675]
keywords: [two late residuals, public entries, cubic adjustment, rational roots]

All divisions in these two affine payments are on the
reported fraction pairs. A column message can be arbitrary.
-/
theorem affine : Fits (column s w) ∧ Fits (paid s w) := by
  exact ⟨(((Q4SlotPay.physicalRows (s.b.r.a w) (s.b.r.b.a.z.get w)
      (slopes s w)).2.minus (basic.1 _)).minus (basic.1 _)),
    (basic.1 _).plus ((change (s.b.r.a w) (s.b.r.p w) (s.b.r.q.get w)).times _).1⟩

omit [Fintype I] in
/--
id: F6677
from: [I0810, F6043, F6674, F6675, F6676]
keywords: [late scalar, cubic correction, residual substitution, exact equality]

The public payments recover both residuals with the exact
added multiple of the posted state in the second one.
-/
theorem atEnd (l : Q4Body.Links s.b w) (e : Q4End.hist s w) (h : Q4Signed.Low s.q w) :
    Q4Late.kernel s.b.r.b w=column s w (s.b.r.a w).x ∧
    Q4Late.poly s.b.r.b w+(s.b.r.b.a.z.get w)^2*Q4Implicit.posted s.b.pr w=
      paid s w (s.b.r.a w).x := by
  constructor
  · rw [Q4Late.kernel,low s w e h,l.auth.2.1.1]
    rfl
  simp only [Q4Late.poly,paid]
  apply remove
  rw [l.auth.2.2.2,l.state,adjust,show vary (s.b.r.a w) (s.b.r.a w).x=s.b.r.a w from rfl]
  ring

end
end Akita.Q4CubicPay
