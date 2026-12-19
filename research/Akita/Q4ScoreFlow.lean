import Akita.Q4ScoreView

/-! I0821. Score, two moments, adaptive cross and a product. -/
namespace Akita.Q4ScoreFlow
open Q4Field Q4Question Q4Program Q4ScoreView Q4List Q4ListProduct Q4ListValues
  Q4State Q4Bilinear Q4ListFault Q4Packing
open scoped Q4Field
noncomputable section
variable {k : ℕ} {W : Type} {b : Book} {w : W}

structure Data (k : ℕ) where
  a : Candidate k
  old : E
abbrev Block := Seed × E
structure Out where
  x : Block
  cross : E
  z : E
  product : Q4MergeFlow.Out 22

def D (v : Public) (d : Data k) := problem d.a v.order
def a0 (v : Public) (d : Data k) (x : Block) :=
  mix (D v d).score x.1.1+x.2*AffineBatch.form (D v d).err x.1.2
def a1 (v : Public) (d : Data k) (x : Block) (c : E) := nuisance d.a v.order x.1 x.2 c
def a2 (v : Public) (d : Data k) (x : Block) :=
  -(x.2*AffineBatch.form (D v d).norm x.1.2)
def operands (v : Public) (d : Data k) (x : Block) (z : E) : Q4MergeFlow.Data 22 :=
  ⟨left d.a z,right d.a v.order x.1 x.2 z,d.old⟩
def value (v : Public) (d : Data k) (y : Out) :=
  Q4MergeFlow.value (operands v d y.x y.z) y.product
def script := draw Block 3 :: post E :: draw E 2 :: Q4MergeFlow.script 22

def run (v : Public) (d : W → Data k) : Flow W Out script :=
  .gate (listed v) <|
  ask 3 (fun w => Exact (D v (d w))) (fun w => Q4AtScore.pre (D v (d w))) fun x =>
  send fun c : E =>
  ask 2 (fun w => a0 v (d w) x=0 ∧ a1 v (d w) x c=0 ∧ a2 v (d w) x=0)
    (fun w z => a0 v (d w) x+z*(a1 v (d w) x c+z*a2 v (d w) x)=0) fun z =>
  liftOut (Out.mk x c z) <|
    Q4MergeFlow.run (fun w => operands v (d w) x z) (start v x.1 x.2 z c)

variable {d : W → Data k} {v : Public} {y : Out}

structure Path (b : Book) (w : W) (v : Public) (d : W → Data k) (y : Out) : Prop where
  list : listed v
  block : Seen b 3 (Exact (D v (d w))) (Q4AtScore.pre (D v (d w))) y.x
  cross : Q4LocalTests.Quad b (a0 v (d w) y.x) (a1 v (d w) y.x y.cross)
    (a2 v (d w) y.x) y.z
  product : Gives b w (Q4MergeFlow.run (fun u => operands v (d u) y.x y.z)
    (start v y.x.1 y.x.2 y.z y.cross)) y.product

/--
id: F6934
from: [I0821, F6544, F6545, F6873, F6874, F6875, F6924, F6933]
keywords: [score block, adaptive cross, public list, ordered product]

No part of the first test uses the cross total. Its value can
be arbitrary after the block but precedes the next scalar.
-/
theorem path (r : Gives b w (run v d) y) : Path b w v d y := by
  unfold run at r
  obtain ⟨x,t,k⟩ := asked r.2
  obtain ⟨c,u⟩ := sent k
  obtain ⟨z,m,q⟩ := asked u
  obtain ⟨j,h,rfl⟩ := output q
  exact ⟨r.1,t,m,h⟩

/--
id: F6935
from: [I0821, F6066, F6073, F6542, F6544, F6925, F6932, F6933, F6934]
keywords: [chronological shortlist, two exact moments, active rows, original scalar]

The score and moment tables, all active rows and the prior
scalar follow from a zero residual at the product endpoint.
-/
theorem restore (r : Gives b w (run v d) y) (safe : Safe b) (m : Matches v (d w).a)
    (z : value v (d w) y=0) :
    (d w).old=0 ∧ Moments (d w).a ∧ Scores (d w).a := by
  have p := path r
  obtain ⟨u,g⟩ := Q4MergeFlow.restore p.product safe z
  rw [claim m] at g
  have eq := Q4ListProduct.reduce _ _ _ _ _ _ g
  unfold Equation at eq
  have t := Q4LocalTests.quad safe p.cross (by
    unfold a0 a1 a2 D
    linear_combination eq)
  exact ⟨u,discharge _ _ (ordered m p.list)
    (safe.read p.block ⟨t.1,neg_eq_zero.mp t.2.2⟩ (by decide) (Q4AtScore.before _))⟩

/--
id: F6936
from: [I0821, F6926, F6934]
keywords: [joint score test, quadratic, product price, 22 rounds]

The block, cross question and 22-variable product use 50 units.
-/
theorem debit : bill script=50 := by
  rw [script,bill,bill,bill,Q4MergeFlow.debit]
  rfl

end
end Akita.Q4ScoreFlow
