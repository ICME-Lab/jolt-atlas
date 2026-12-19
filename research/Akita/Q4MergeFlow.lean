import Akita.Q4LookupRead

/-! I0821. One terminal product reader for score and rotary contractions. -/
namespace Akita.Q4MergeFlow
open Q4Field Q4Question Q4Program RowCheck EntryPrices Suffix
open scoped Q4Field
noncomputable section
variable {n : ℕ} {W : Type} {b : Book} {w : W}

structure Data (n : ℕ) where
  l : Row n → E
  h : Row n → E
  old : E
structure Out (n : ℕ) where
  u : Q4Ordinary.Out n
  report : E × E
  tag : V E 2

def errors (d : Data n) (x : V E n) (v : E × E) : V E 2 :=
  ![v.1-project d.l x,v.2-project d.h x]
def value (d : Data n) (y : Out n) :=
  d.old+y.tag 0*(y.report.1-project d.l y.u.1)+y.tag 1*(y.report.2-project d.h y.u.1)
def script (n : ℕ) := Q4Ordinary.script 2 n ++ [post (E × E),draw (V E 2) 1]

def run (d : W → Data n) (g : E) : Flow W (Out n) (script n) :=
  bind (Q4Ordinary.run 2 n (fun w x => project (d w).l x*project (d w).h x)
    g (fun _ => 0)) fun u =>
  send fun v : E × E =>
  .gate (u.2=v.1*v.2) <|
  liftOut (Out.mk u v) (Q4TagFlow.tags (fun w => (d w).old) (fun w => errors (d w) u.1 v))

structure Path (b : Book) (d : Data n) (g : E) (y : Out n) : Prop where
  packet : Q4Rounds.Run b 2 (fun x => project d.l x*project d.h x) g y.u.1 y.u.2
  product : y.u.2=y.report.1*y.report.2
  tag : Seen b 1 (d.old=0 ∧ errors d y.u.1 y.report=0)
    (fun a => d.old+AffineBatch.form (errors d y.u.1 y.report) a=0) y.tag

variable {d : W → Data n} {g : E} {y : Out n}

/--
id: F6924
from: [I0821, F6872, F6873, F6874, F6880, F6900]
keywords: [terminal product, two reports, prior scalar, public check]

The two reported evaluations must multiply to the observed
terminal scalar. Their tags follow this public check.
-/
theorem path (r : Gives b w (run d g) y) : Path b (d w) g y := by
  obtain ⟨u,m,v⟩ := cut r
  obtain ⟨a,t⟩ := sent v
  obtain ⟨x,h,rfl⟩ := output t.2
  have p := Q4Ordinary.plain m
  have q := Q4TagFlow.affine h
  exact ⟨p,t.1,q⟩

/--
id: F6925
from: [I0821, F6510, F6515, F6516, F6924]
keywords: [chronological product, two factors, restored scalar]

Zero final value on a clean path identifies the initial sum and
clears the earlier scalar.
-/
theorem restore (r : Gives b w (run d g) y) (safe : Safe b) (z : value (d w) y=0) :
    (d w).old=0 ∧ g=∑ i, (d w).l i*(d w).h i := by
  have t := path r
  have a := safe.tags t.tag (by
    change (d w).old+(∑ i, y.tag i*errors (d w) y.u.1 y.report i)=0
    rw [Fin.sum_univ_two,← add_assoc]
    exact z)
  have l : y.report.1=project (d w).l y.u.1 := sub_eq_zero.mp (congrFun a.2 0)
  have h : y.report.2=project (d w).h y.u.1 := sub_eq_zero.mp (congrFun a.2 1)
  exact ⟨a.1,Q4Rounds.inner safe _ _ t.packet (by rw [t.product,l,h])⟩

/--
id: F6926
from: [I0821, F6871, F6881, F6924]
keywords: [quadratic rounds, two tags, total fee]

Both endpoints cost one additional unit together.
-/
theorem debit (n : ℕ) : bill (script n)=n*2+1 := by
  rw [script,Q4Program.add,Q4Ordinary.debit,bill,bill,bill]
  rfl

variable {Ω : Type*} (m : Q4Merge.End Ω E n) (a : Ω)
def Fields := m.x a=y.u.1 ∧ m.t a=y.u.2 ∧ m.u a=y.report.1 ∧
  m.v a=y.report.2 ∧ m.r.get a=y.tag

/--
id: F6927
from: [I0821, F6516, F6924]
keywords: [product attachment, actual reports, equation reader]

Pointwise field identities suffice to read the product stage
in the earlier deterministic cut.
-/
theorem attach (r : Gives b w (run d g) y) (l h : Ω → Row n → E) (start old : Ω → E)
    (f : Fields (y:=y) m a) (f₁ : l a=(d w).l) (f₂ : h a=(d w).h)
    (f₃ : start a=g) (f₄ : old a=(d w).old) :
    Q4Rounds.Merged m l h start old a b ∧ m.t a=m.u a*m.v a ∧
    Q4Merge.folded m l h old a=value (d w) y := by
  obtain ⟨x,t,u,v,j⟩ := f
  have p := path r
  refine ⟨⟨?_,?_⟩,?_,?_⟩
  · rw [f₁,f₂,f₃,x,t]
    exact p.packet
  · simp only [Q4Merge.errors,x,f₁,f₂,u,v,j,f₄]
    exact p.tag
  · rw [t,u,v]
    exact p.product
  rw [Q4Merge.folded,x,j,f₁,f₂,u,v,f₄]
  rfl

end
end Akita.Q4MergeFlow
