import Akita.Q4Index

/-! I0792. Both terminal values and the initial goal of the
prefix product for the exact order of the 29 coordinates. -/
namespace Akita.Q4Contraction
open Q4Scatter Q4Sheet Q4Field Q4Pairing Q4Prefix Q4Bank Q4Index
  RowCheck Suffix EntryPrices Finset
open Q4State (Candidate)
open scoped Q4Field
noncomputable section

def table (f : Place → Q4Raw.Channel → E) :=
  fill univ pos (fun i => f i.1 i.2)
variable {k : ℕ} (a : Candidate k) (d : Plan) (r : Prices) (c : Seed)
  (p : Probe) (x : Point)
def first := table (left a d c)
def second := table (right a d r c)
def delta := ∑ u, ∑ i, correction a d c p u i
def rhs := ∑ u, ∑ i, Q4Pairing.read p u i*right a d r c u i
def lhs := projected a p-delta a d c p
def unpaid := ∑ u, ∑ i, fee a d r u i
def err := ∑ u, Q4RowFold.err a d c u
def total := ∑ u, ∑ i, left a d c u i*right a d r c u i

/--
id: F6168
from: [I0792, F6053, F6164]
keywords: [implicit product, full sum, active coordinates, unused slots]

The full scalar sum is over the physical cells only, even
when both terminal inputs have nontrivial padding.
-/
theorem inner :
    (∑ i, first a d c i*second a d r c i)=total a d r c := by
  rw [first,second,table,table,product _ _ _ _ Q4Index.injective.injOn,
    Fintype.sum_prod_type]
  rfl

/--
id: F6169
from: [I0792, F6054, F6166]
keywords: [terminal product, both factors, scattered tables, 29 coordinates]

Any of the two evaluations uses the true lane, time and level.
-/
theorem coef (f : Place → Q4Raw.Channel → E) :
    project (table f) x=∑ u, ∑ i, Q4Pairing.read (probe x) u i*f u i := by
  rw [table,atPoint,Fintype.sum_prod_type]
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by rw [Q4Index.weight,mul_comm]

/--
id: F6170
from: [I0792, F6031, F6166]
keywords: [prefix projection, finite stage, transpose, left factor]

All 73 levels of the original prefix read are used at the same
point that fixes the model and lookup weights.
-/
theorem state :
    (∑ u, ∑ i, Q4Pairing.read p u i*inc (X a u i))=projected a p := by
  rw [Fintype.sum_prod_type,sum_comm]
  apply sum_congr rfl
  intro t _
  rw [sum_comm]
  apply sum_congr rfl
  intro i _
  rw [← Fin.sum_univ_eq_sum_range,mul_sum]
  exact sum_congr rfl fun s _ => by simp only [Q4Pairing.read,axis,X]; ring

/--
id: F6171
from: [I0792, F6169, F6170, F6043]
keywords: [posted state, left factor, right factor, separate corrections]

Add back the direction correction when defining the posted
state to be used in the lookup coefficient.
-/
theorem ends : project (first a d c) x=lhs a d c (probe x) ∧
    project (second a d r c) x=rhs a d r c (probe x) := by
  refine ⟨?_,coef _ _⟩
  rw [first,coef,lhs,← state,delta,← sum_sub_distrib]
  apply sum_congr rfl
  intro u _
  rw [← sum_sub_distrib]
  exact sum_congr rfl fun i _ => by rw [left,correction]; ring

/--
id: F6172
from: [I0792, F6158, F6168, F6171]
keywords: [global contraction, virtual word fee, 73 stages, two endpoint claims]

The complete row contribution includes the scalar terms outside
the 17-round packet. Preserve the sign of each outstanding term.
-/
theorem sum (rho eta : E) :
    Q4Stage.contribution (Q4RowFold.terms a d r c p rho) (z c) rho eta+
    (∑ u, Q4RowFold.extra a d r c p rho u)=
      total a d r c-unpaid a d r+err a d c-rho*rhs a d r c p-eta*delta a d c p := by
  rw [Q4Stage.contribution,← sum_add_distrib]
  simp only [Q4RowFold.row,sum_sub_distrib,sum_add_distrib,← mul_sum,
    total,unpaid,err,rhs,delta]

end
end Akita.Q4Contraction
