import Akita.Q4MaskFlow

/-! I0821. Two public blocks for the two masses and missing
coefficient. The second block is one scalar. -/
namespace Akita.Q4AuthFlow
open Q4Field Q4Question Q4Program Q4State Q4Coefficients Q4Prefix
  Q4Histogram Polynomial Finset
open scoped Q4Field
noncomputable section
variable {n k : ℕ} {W : Type} {b : Book} {w : W}

abbrev Outer := E × E × E
structure Data (k : ℕ) where
  a : Candidate k
  p : Probe
  s : E
structure Out where
  q : Test
  m : Outer
  z : E

def polynomial (m : Outer) (x : E) : E[X] :=
  monomial 0 m.1+monomial 1 m.2.1+monomial 2 x+monomial 3 m.2.2

/--
id: F6940
from: [I0821, F6043, F6675]
keywords: [outer coefficients, missing claim, cubic degree, analytical value]

The missing coefficient is the only one needed from the candidate.
The other three are exactly the inputs used by the public payment.
-/
theorem four (m : Outer) (x : E) :
    (polynomial m x).natDegree≤3 ∧ (polynomial m x).coeff 2=x ∧
    ∀ z, Q4CubicPay.constant (polynomial m x) z=m.1+m.2.1*z+m.2.2*z^3 := by
  constructor
  · unfold polynomial
    repeat' apply natDegree_add_le_of_degree_le
    all_goals exact (natDegree_monomial_le _).trans (by decide)
  simp [polynomial,Q4CubicPay.constant,coeff_monomial]

def hidden (d : Data k) (q : Test) :=
  d.s-Q4Readout.fixed d.a d.p+Q4Bilinear.mix (target d.a) q
def input (d : Data k) (q : Test) (m : Outer) : Input :=
  ⟨book d.a,univ,key d.a,weights d.a d.p q ∘ Q4Packing.locate.symm,
   polynomial m (hidden d q),(four _ _).1⟩
def table (d : Data k) (y : Out) := input d y.q y.m

/--
id: F6941
from: [I0821, F6042, F6043, F6940]
keywords: [all occurrences, physical packing, quadratic coefficient, exact inputs]

The authenticated layout including every key, every weight and
the entire support is a consequence of the table definition.
-/
theorem auth (d : Data k) (y : Out) : Auth d.a d.p y.q d.s (table d y) :=
  ⟨⟨rfl,rfl,rfl⟩,rfl,(four _ _).2.1⟩

abbrev Forecast (W : Type) (n : ℕ) := W → Test → Outer → Q4Masks.Forecast n
def script (n : ℕ) := [draw Test 2,post Outer,draw E (3*n)]
def run (d : W → Data k) (f : Forecast W n) : Flow W Out (script n) :=
  ask 2 (fun w => projected (d w).a (d w).p-(d w).s=0 ∧ ∀ i j, errors (d w).a i j=0)
    (fun w q => projected (d w).a (d w).p-(d w).s+Q4Bilinear.mix (errors (d w).a) q=0)
    fun q =>
  send fun m : Outer =>
  liftOut (Out.mk q m)
    (Q4MaskFlow.run (fun w => input (d w) q m) (fun w => f w q m))

structure Path (b : Book) (d : Data k) (f : Q4Masks.Forecast n) (y : Out) : Prop where
  mass : Q4LocalTests.Rectangle b (projected d.a d.p-d.s) (errors d.a) y.q
  column : Seen b 3 (Q4Lookup.stable (table d y) → Valid (table d y))
    (Q4Bridge.Boundary (table d y)) y.z
  clean : Safe b → ¬(Q4Masks.test (table d y) f).bad y.z

variable {d : W → Data k} {f : Forecast W n} {y : Out}

/--
id: F6942
from: [I0821, F6873, F6874, F6875, F6938, F6941]
keywords: [mass block, column order, posted cubic, forecast before response]

The choice of forecast may depend on the mass vectors and all
three posted coefficients. It cannot read the column response.
-/
theorem path (r : Gives b w (run d f) y) : Path b (d w) (f w y.q y.m) y := by
  obtain ⟨q,u,t⟩ := asked r
  obtain ⟨m,j⟩ := sent t
  obtain ⟨z,h,rfl⟩ := output j
  have a := Q4MaskFlow.read h
  exact ⟨u,a.1,a.2⟩

/--
id: F6943
from: [I0821, F6043, F6044, F6530, F6540, F6941, F6942]
keywords: [histogram free boundary, stable labels, mass equations, actual state]

From a stable dictionary use the boundary to recover the
left report and both mass identities at all positions.
-/
theorem restore (r : Gives b w (run d f) y) (safe : Safe b)
    (st : Q4Early.Stable (d w).a.m.activation (Q4Raw.ext (d w).a.x))
    (t : Q4Bridge.Boundary (table (d w) y) y.z) :
    Valid (table (d w) y) ∧ Q4Even.Mass (d w).a ∧ projected (d w).a (d w).p=(d w).s := by
  have h := path r
  have u := Q4Bridge.recover _ _ safe h.column t st
  have e := Q4LocalTests.rectangle safe h.mass (equation _ _ _ (auth _ _) u)
  exact ⟨u,allMass _ e.2,sub_eq_zero.mp e.1⟩

/--
id: F6944
from: [I0821, F6939, F6942]
keywords: [two blocks, mass price, forecast cap, posted message]

The one-mask case costs five units including the mass draw.
-/
theorem debit (h : n≤77) : bill (script n)=2+3*n := by
  rw [script,bill,bill,Q4MaskFlow.debit h]
  change 2+(0+3*n)=_
  rw [zero_add]

end
end Akita.Q4AuthFlow
