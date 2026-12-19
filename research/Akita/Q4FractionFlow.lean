import Akita.Q4ProductFlow

/-! I0819. Fractions. Only the last shift uses a cross report. -/
namespace Akita.Q4FractionFlow
open Q4Program Q4Field Q4Question Q4Fraction Q4Tags
  TreeEndpoints RowCheck EntryPrices Suffix
open Q4Siblings (Sides Mixed)
open Q4Interval (nat forest growOne)
open Q4Branches (values)
open scoped Q4Field
noncomputable section
variable {W I : Type} {b : Book} {w : W} {n k : ℕ}

abbrev width (n k : ℕ) := Q4ProductFlow.width (n+1) k
structure End (m : ℕ) where
  x : V E m
  line : E
  shift : E

def script : ℕ → ℕ → Script
  | n, 0 => post (Sides E) :: draw E 2 ::
      (Q4LayerFlow.script n ++ [post (Sides E),draw E 1])
  | n, k+1 => draw E 1 :: (Q4LayerFlow.script n ++ (post (Twins E) :: script (n+1) k))

def run (e : W → I → E × E) (p : ℕ → I) : (n k : ℕ) → V E n → Twins E →
    Flow W (End (width n k)) (script n k)
  | n, 0, s, u =>
    let f : W → Pair E (n+2) := fun w => e w ∘ p ∘ nat
    send fun d : Sides E =>
    ask 2 (fun w => u=children (prior (f w)) s)
      (fun w t => ∀ i, form (u i).swap (d i) t=form (children (prior (f w)) s i).swap
        (Q4Siblings.read (cross (f w)) s i) t) fun r =>
    bind (Q4LayerFlow.layer (fun w => Q4Siblings.operand (shifted (f w) r)) s
      (fun i => form (u i).swap (d i) r)) fun y =>
    send fun v : Sides E =>
    .gate (y.l=y.h*(v false*v true)) <|
      ask 1 (fun w => v=Q4Siblings.read (shifted (f w) r) y.x)
        (fun w i => Mixed i v=project (shifted (f w) r) (Fin.cons i y.x)) fun c =>
      .stop ⟨(Fin.cons c y.x : V E (n+2)),Mixed c v,r⟩
  | n, k+1, s, u =>
    let f := fun w => values (e w) (forest (n+2) (k+1) p)
    ask 1 (fun w => u=children (prior (f w)) s)
      (fun w t => ∀ i, proj t (u i)=proj t (children (prior (f w)) s i)) fun r =>
    bind (Q4LayerFlow.layer (fun w => operand (f w) r) s
      (fun i => proj r (u i))) fun y =>
    send fun v : Twins E =>
    .gate (y.l=y.h*proj r (merge v)) (run e p (n+1) k y.x v)

def tree (e : W → I → E × E) (p : ℕ → I) (k : ℕ) (v : E × E) :
    Flow W (End (width 0 k)) (draw E 1 :: post (Twins E) :: script 0 k) :=
  let target := fun w => PairedTrees.reduce (e w) (Q4Path.root (forest 1 (k+1) p))
  ask 1 (fun w => v.1=(target w).1 ∧ v.2=(target w).2)
    (fun w i => proj i v=proj i (target w)) fun r =>
  send fun u : Twins E =>
  .gate (proj r v=proj r (merge u)) (run e p 0 k 0 u)

/--
id: F6888
from: [I0819, F6268, F6269, F6524, F6525, F6526, F6872, F6874, F6875, F6883]
keywords: [fraction layers, terminal shift, earlier cross reports, chronological descent]

Interior tags precede the paired reports used at the next layer.
The terminal tag follows its cross reports. Both operate on the
same fixed interval and the previous challenge point.
-/
theorem path {e : W → I → E × E} {p : ℕ → I} {s : V E n} {u : Twins E}
    {y : End (width n k)} (r : Gives b w (run e p n k s u) y) :
    Q4RationalWalk.Path b (e w) n (forest (n+1) (k+1) p) s u (p ∘ nat)
      y.x y.line y.shift := by
  induction k generalizing n u with
  | zero =>
    rw [run] at r
    obtain ⟨d,t⟩ := sent r
    obtain ⟨a,tag,l⟩ := asked t
    obtain ⟨x,h,q⟩ := cut l
    obtain ⟨v,j⟩ := sent q
    obtain ⟨c,z,hc⟩ := asked j.2
    change y=⟨Fin.cons c x.x,Mixed c v,a⟩ at hc
    subst y
    have layer := Q4LayerFlow.ran h
    rw [← growOne,(Q4Interval.first (n:=n+2) p 0).2]
    exact .last (p ∘ nat) s u d v x.x x.l x.h a c tag layer j.1 z
  | succ k ih =>
    rw [run] at r
    obtain ⟨a,tag,l⟩ := asked r
    obtain ⟨x,h,q⟩ := cut l
    obtain ⟨v,j⟩ := sent q
    have layer := Q4LayerFlow.ran h
    have next := ih j.2
    rw [← growOne]
    exact .up _ s u v x.x x.l x.h a tag layer j.1 next

/--
id: F6889
from: [I0819, F6527, F6874, F6875, F6888]
keywords: [root projection, merged children, rational tree, full chronology]

The first pair is posted only after the root projection.
-/
theorem full {e : W → I → E × E} {p : ℕ → I} {v : E × E}
    {y : End (width 0 k)} (r : Gives b w (tree e p k v) y) :
    Q4RationalWalk.Tree b (e w) (forest 1 (k+1) p) v (p ∘ nat)
      y.x y.line y.shift := by
  obtain ⟨a,t,h⟩ := asked r
  obtain ⟨u,j⟩ := sent h
  have walk := path j.2
  exact ⟨a,u,0,t,j.1,walk⟩

/--
id: F6890
from: [I0819, F6871, F6884, F6888]
keywords: [fraction price, prior tags, quadratic shift, final line]

After the root projection each layer has a tag. The final
layer costs one extra for the shift and one for its final line.
-/
theorem debit (n k : ℕ) : bill (script n k)=(k+1)*(2*n+k+3)+2 := by
  induction k generalizing n with
  | zero =>
    rw [script,bill,bill,Q4Program.add,Q4LayerFlow.debit,bill,bill,bill]
    change 0+(2+(2*(n+1)+(0+(1+0))))=_
    ring
  | succ k ih =>
    rw [script,bill,Q4Program.add,Q4LayerFlow.debit,bill,ih]
    change 1+(2*(n+1)+(0+_))=_
    ring

end
end Akita.Q4FractionFlow
