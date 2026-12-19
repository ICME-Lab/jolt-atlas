import Akita.Q4ChannelPrice

/-! I0806. The three grids and the packed words together
supply the actual 32 projection errors. -/
namespace Akita.Q4RowPrice
open Q4Cubic Q4State Q4Bank Q4Field Q4Sheet Q4Charge Q4Stage
  Q4SheetPrice Q4Formula Q4Remit Q4Unpack Finset RowCheck EntryPrices
open scoped Q4Field
noncomputable section

variable (q : Point) (w : Words)

/--
id: F6498
from: [I0806, F6143, F6146, F6489]
keywords: [active row projections, sum over padded cube, stage and time, 17 bits]

Any function zero off the active rectangle has the displayed
projection. The live set contains all 1024 times for every stage.
-/
theorem active (f : Site → E) (h : ∀ i, i ∉ Set.range position → f i=0) :
    project f q=∑ u, weight q u*f (position u) := by
  rw [project,← sum_subset (show univ.image position ⊆ univ from subset_univ _) ?_,
    sum_image Q4Stage.injective.injOn]
  · exact sum_congr rfl fun u _ => by rw [Q4SheetPrice.eq,mul_comm]
  intro i _ e
  rw [h _ (by simpa using e),zero_mul]

/--
id: F6499
from: [I0806, F6146, F6488, F6498]
keywords: [32 claims, joint tags, transpose, active stages, projection]

The total for all tagged claims moves through the row projection
as a single scalar, before any individual claim is authenticated.
-/
theorem reportSum (b : Table) (v : Place → Terms) (y : Point) (l : Q4Stage.Layout b v y) :
    Q4Unpack.value w (report b q)=∑ u, weight q u*Q4Unpack.value w (Q4Stage.terms (v u)) := by
  have e (i) : report b q i=∑ u, weight q u*Q4Stage.terms (v u) i := by
    rw [report,active q _ (fun j h => congrFun (l.pad j h).1 i)]
    exact sum_congr rfl fun u _ => by rw [l.first]
  simp only [Q4Unpack.value,e,mul_sum]
  rw [sum_comm]
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

variable {k : ℕ} (a : Candidate k) (d : Plan) (r : Q4WordPlane.Prices)
  (c : Q4Pairing.Seed) (p : Q4Prefix.Probe) (rho : E)
def calls := headers q w+∑ s, Q4ChannelPrice.entry r p q w s a.δ

/--
id: F6500
from: [I0806, F6483, F6484, F6488, F6492, F6497, F6499]
keywords: [full row transpose, 32 claims, physical charge, projection, correction]

All physical calls for the row projections together pay the
negative projection. No claim value has entered these weights.
-/
theorem transpose (b : Table) (y : Point)
    (l : Q4Stage.Layout b (Q4RowFold.terms a d (Q4Wide.reads r) c p rho) y) :
    part a.x (calls q w a r p)= -Q4Unpack.value w (report b q) := by
  rw [reportSum q w b _ y l,calls,plus,price,batch]
  simp only [Q4ChannelPrice.stage,sum_neg_distrib,Fintype.sum_prod_type]
  rw [← neg_add,← sum_add_distrib]
  refine congrArg Neg.neg (sum_congr rfl fun s _ => ?_)
  rw [← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  rw [Q4Stage.terms,Q4RowFold.terms,fields]
  dsimp only
  rw [Q4Unpack.unpack,mul_add]
  rfl

/--
id: F6501
from: [I0806, F6142, F6483, F6485, F6500]
keywords: [dot product, posted claims, physical price, cubic signed errors]

The reader adds the tagged reports to its public goal. With
the physical debit this gives exactly the signed error vector.
-/
theorem errors (b : Table) (y : Point)
    (l : Q4Stage.Layout b (Q4RowFold.terms a d (Q4Wide.reads r) c p rho) y) (u : Words) :
    part a.x (publicTerm (Q4Unpack.value w u)+calls q w a r p)=
      AffineBatch.form (u-report b q) w := by
  rw [plus,(scalar _ _ 0).1,transpose q w a d r c p rho b y l,← sub_eq_add_neg]
  change _=∑ i, w i*(u i-report b q i)
  simp only [mul_sub,sum_sub_distrib,Q4Unpack.value]

end
end Akita.Q4RowPrice
