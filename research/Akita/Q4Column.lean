import Akita.Q4Carry
import Akita.Q4Rational

/-! I0786. Eighteen low histogram variables. Lift the deferred
occurrence sum through the column check and recover both comparisons. -/
namespace Akita.Q4Column
open Q4Field Q4Labels Q4Histogram Q4Rational Q4Carry Q4Cube Q4Tape
open Finset RowCheck Suffix EntryPrices
open scoped Q4Field
noncomputable section

abbrev Block := Fin 32
abbrev Layout := (Block × Row 18) ≃ Line
abbrev Point := V E 18

def read (e : Layout) (h : Lines) (x : Point) (j : Block) :=
  project (fun i => h (e (j,i))) x

def spread (e : Layout) (h : Lines) (x : Point) (i : Line) :=
  read e h x (e.symm i).1 * eqWeight x (e.symm i).2

def second (v : Input) (z p η : E) (i : Line) :=
  physical v.b z (unpack i) + η/(p-keys v.b i)

def operand (e : Layout) (v : Input) (z p η : E) (h : Lines) (x : Point) :=
  ∑ j, read e h x j * read e (second v z p η) x j

/--
id: F5960
from: [I0786, F5920, F5926, F5948]
keywords: [32 blocks, eighteen coordinates, flat table, equality transpose]

Any bijective low/high indexing with these sizes suffices, provided
the same bijection is used on the slots and the evaluations.
-/
theorem flat (e : Layout) (h : Lines) :
    (∑ j ∈ rows, h j)=∑ b : Block, ∑ i : Row 18, h (e (b,i)) := by
  have a : rows=univ := Classical.choose_spec
    (show ∃ s : Finset Line, s=univ from ⟨univ,rfl⟩)
  rw [a,← Equiv.sum_comp e,Fintype.sum_prod_type]

/--
id: F5961
from: [I0786, F5946, F5949]
keywords: [quadratic operand, label, reciprocal, signed histogram]

For fixed histogram and pole the whole joined operand remains
quadratic in each of the eighteen coordinates.
-/
theorem degree (e : Layout) (v : Input) (z p η : E) (h : Lines) :
    Low 2 18 (operand e v z p η h) :=
  sumLow univ (fun j x => read e h x j * read e (second v z p η) x j)
    (fun _ _ => (mle _).mul (mle _))

/--
id: F5962
from: [I0786, F5948, F5960]
keywords: [column product, original sum, reciprocal, linear combination]

On the Boolean cube the operand sums to the two original targets.
-/
theorem original (e : Layout) (v : Input) (z p η : E) (h : Lines) :
    total (operand e v z p η h)=Q4Histogram.labels v.b h z+η*query v.b h p := by
  simp only [total,operand,read,vertex]
  rw [sum_comm,Q4Histogram.labels,query,flat e,flat e,mul_sum,← sum_add_distrib]
  refine sum_congr rfl fun j _ => ?_
  rw [mul_sum,← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  unfold second
  simp only [div_eq_mul_inv]
  ring

/--
id: F5963
from: [I0786, F5960, F4417]
keywords: [column endpoint, projected histogram, equality weight, linear transpose]

At the actual challenge the same formula uses the spread vector.
Its block coefficient is the positive evaluation, opposite to alpha
in the reader.
-/
theorem endpoint (e : Layout) (v : Input) (z p η : E) (h : Lines) (x : Point) :
    operand e v z p η h x =
      Q4Histogram.labels v.b (spread e h x) z+η*query v.b (spread e h x) p := by
  rw [operand,Q4Histogram.labels,query,flat e,flat e,mul_sum,← sum_add_distrib]
  refine sum_congr rfl fun j _ => ?_
  change read e h x j * (∑ i : Row 18, second v z p η (e (j,i)) * eqWeight x i)=_
  rw [mul_sum,mul_sum,← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  simp only [spread,Equiv.symm_apply_apply,second,div_eq_mul_inv]
  ring

def EndCheck (e : Layout) (v : Input) (z p η : E) (h : Lines) (x : Point) (goal : E) :=
  let a := spread e h x
  ∃ t : Slabs, (∑ j, leaves (t j))=coverage v ∧
    (∀ j, (PairedTrees.reduce (entry v z p (theta x) a) (t j)).2≠0) ∧
    Q4Histogram.labels v.b a z-goal =
      η * HistogramColumn.unit (theta x) * Q4Rational.kernel v z p (theta x) a t

/--
id: F5964
from: [I0786, F5940, F5941, F5963, F5957]
keywords: [column end, lifted equation, nonzero denominators, zero corner]

Genuine accepted roots and the actual combined terminal suffice
for the lifted equation, including the branch with zero corner.
-/
theorem lift (e : Layout) (v : Input) (z p η : E) (h : Lines) (x : Point) (g : E)
    (a : EndCheck e v z p η h x g) :
    p ∉ LateResidues.poles v.s v.u (domain v.b) ∧
    g+theta x*(η*numerator v z p)=operand e v z p η h x := by
  obtain ⟨t,l,n,b⟩ := a
  refine ⟨(off v z p _ _ t l n).2,?_⟩
  rw [endpoint]
  rw [mul_assoc,scaled _ _ _ _ _ _ l n] at b
  linear_combination -b

variable {Ω : Type*} [Fintype Ω]

/--
id: F5965
from: [I0786, F5894, F5895, F5958, F5959, F5961, F5962, F5964]
keywords: [adaptive histogram, true tree, implicit residual, column soundness, single pole]

An actual deferred run of eighteen quadratic packets certifies both
the submitted label total and the rational identity with 37 units.
The pole, histogram, earlier scalar and total precede the affine draw.
-/
theorem certified (e : Layout) (v : Ω → Input) (z p g : Ω → E) (h : Ω → Lines)
    (y : Draw Ω E) (x : Ω → Point) (t : Ω → E)
    (cv : Fixed y v) (cz : Fixed y z) (cp : Fixed y p) (cg : Fixed y g) (ch : Fixed y h)
    (run : Deferred 2 (fun w => operand e (v w) (z w) (p w) (y.get w) (h w))
      g (fun w => y.get w*numerator (v w) (z w) (p w)) x t) :
    Cost (Q E) 37
      (fun w => EndCheck e (v w) (z w) (p w) (y.get w) (h w) (x w) (t w))
      (fun w => g w=Q4Histogram.labels (v w).b (h w) (z w) ∧ Pole (v w) (z w) (h w) (p w)) := by
  let S (w : Ω) := p w ∉ LateResidues.poles (v w).s (v w).u (domain (v w).b)
  let b (w : Ω) := numerator (v w) (z w) (p w)
  let c (w : Ω) := Q4Histogram.labels (v w).b (h w) (z w)
  let d (w : Ω) := query (v w).b (h w) (p w)
  have first := run.cost fun w => degree _ _ _ _ _ _
  have second := affine y g b c d cg
    (fun w a => by simp only [b,cv w a,cz w a,cp w a]) (fun w a => by simp only [c,cv w a,ch w a,cz w a])
    (fun w a => by simp only [d,cv w a,ch w a,cp w a])
  let mid (w : Ω) := S w ∧ g w+y.get w*b w=c w+y.get w*d w
  refine (first.map (t:=mid) ?_).chain (second.map ?_)
  · intro w passed bad
    have r := lift _ _ _ _ _ _ _ _ passed
    refine ⟨r.2,fun u => bad ⟨r.1,?_⟩⟩
    exact u.trans (original _ _ _ _ _ _)
  · exact fun _ a f => ⟨a.2,fun u => f ⟨u.1,a.1,u.2⟩⟩

end
end Akita.Q4Column
