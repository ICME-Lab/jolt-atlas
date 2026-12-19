import Akita.Q4PriceStart

/-! I0810. Actual screen endpoints, using the private coarse
slice and public shortlist. The posted cross does not enter. -/
namespace Akita.Q4ScorePay
open Q4Field Q4State Q4Payable Q4ReadPlanes Q4ListProduct
  Q4ListValues Q4Raw Q4Scatter EntryPrices RowCheck Suffix Finset
set_option maxRecDepth 4096
open scoped Q4Field
noncomputable section

variable {Ω : Type*} {n : ℕ} (m : Q4Merge.End Ω E n) (w : Ω)
def endAt (f g : Raw → Row n → E) (x : Raw) :=
  0+m.r.get w 0*(m.u w-project (f x) (m.x w))+
    m.r.get w 1*(m.v w-project (g x) (m.x w))

/--
id: F6646
from: [I0810, F6057, F6345, F6346, F6347, F6349]
keywords: [terminal signs, physical charge, two factors, shared point]

Each final operand is projected as its own signed charge.
The product at that point remains a separate public test.
-/
theorem endPrice (f g : Raw → Row n → E)
    (a : ∀ i, Fits (fun x => f x i)) (b : ∀ i, Fits (fun x => g x i)) :
    Fits (endAt m w f g) :=
  ((basic.1 _).plus (((basic.1 _).minus (probe _ _ a)).times _).1).plus
    (((basic.1 _).minus (probe _ _ b)).times _).1

variable {k : ℕ} (a : Candidate k) (u : List Q4List.Item) (tags : Seed) (b z : E)
def coarse (x : Raw) (c : Cell) : E := Q4List.coarse (vary a x) c.1 c.2
def first (x : Raw) (c : Cell) := Y (vary a x) c.1 c.2+z*coarse a x c
def second (x : Raw) (c : Cell) :=
  P a u tags c.1 c.2+
  b*tags.2 c.1*(Y (vary a x) c.1 c.2-(2*S a c.1+z)*coarse a x c)
def l (x : Raw) := fill (cells a) address (first a z x)
def r (x : Raw) := fill (cells a) address (second a u tags b z x)

/--
id: F6647
from: [I0810, F6619, F6620, F6633]
keywords: [coarse query, edited height, tied weights, gain]

Neither the winning token nor the asserted moment identities
are needed to express both operands on the raw trace.
-/
theorem factors (c : Cell) :
    Fits (fun x => first a z x c) ∧ Fits (fun x => second a u tags b z x c) := by
  have q : Fits (fun x => coarse a x c) :=
    (Q4Affine.reads (1930+c.2.val/512) c.1.val c.2.val).2.2.2
  have y : Fits (fun x => Y (vary a x) c.1 c.2) := by
    simp only [Y,Q4List.out,Q4Screen.gained,h,vary,Int.cast_mul]
    exact (((Q4Affine.channel a.δ 72 c.1.val c.2 0).1).times _).1
  exact ⟨y.plus (q.times _).1,(basic.1 _).plus (((y.minus (q.times _).1).times _).1)⟩

/--
id: F6648
from: [I0810, F6061, F6634, F6647]
keywords: [active pages, tied readout, screen placement, exact endpoint]

Only active positions require the equality of the query and
the coarse table. Arbitrary private data outside it are ignored.
-/
theorem endpoint (s : Q4Words.Source) (e : Q4List.Layout a s) :
    l a z a.x=left a z ∧ r a u tags b z a.x=right a u tags b z := by
  have q (c : Cell) (hc : c ∈ cells a) : coarse a a.x c=Q4ListProduct.Q a c.1 c.2 := by
    rw [Q4ListProduct.Q,e.query _ (mem_product.mp hc).1]
    rfl
  constructor <;> funext i <;> simp only [l,r,left,right,fill] <;> apply sum_congr rfl <;> intro c hc
  · rw [first,q c hc]
    rfl
  rw [second,q c hc]
  rfl

variable {I : Type} [Fintype I] (v : Q4Bill.Lane k Ω I)
def price :=
  endAt v.b.v.m w (l (v.b.r.a w) (v.b.v.r.get w).2)
    (r (v.b.r.a w) (v.b.v.u w) (v.b.v.x.get w) (v.b.v.r.get w).1 (v.b.v.r.get w).2)

omit [Fintype I] in
/--
id: F6649
from: [I0810, F6617, F6618, F6646, F6647, F6648]
keywords: [screen payment, sparse cube, complete signed term, public message]

Recover exactly the additive screen payment at the 22-axis
endpoint, keeping both submitted factors untrusted.
-/
theorem matchAt (e : Q4List.Layout (v.b.r.a w) (v.b.r.b.z w)) :
    Q4Bill.screen v w=Q4Remit.part (v.b.r.a w).x (Q4Affine.sample (price w v)) := by
  have t : Fits (price w v) := by
    apply endPrice
    · intro i
      apply Q4Affine.scatter
      exact fun j => (factors _ [] (v.b.v.x.get w) 0 _ j).1
    intro i
    apply Q4Affine.scatter
    exact fun j => (factors _ _ _ _ _ j).2
  rw [(Q4Affine.recover _).2.mp t,price,endAt]
  obtain ⟨a,b⟩ := endpoint _ (v.b.v.u w) (v.b.v.x.get w) (v.b.v.r.get w).1
    (v.b.v.r.get w).2 _ e
  rw [a,b]
  rfl

end
end Akita.Q4ScorePay
