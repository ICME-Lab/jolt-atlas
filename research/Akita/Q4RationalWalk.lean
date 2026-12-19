import Akita.Q4ProductWalk

/-! I0807. On the last layer, shift before the product. At
interior nodes, take the linear projection after merging. -/
namespace Akita.Q4RationalWalk
open Q4Field Q4Question Q4Weighted Q4Fraction Q4Tags
  TreeEndpoints RowCheck EntryPrices Suffix
open Q4Siblings (Sides Mixed)
open Q4Path (Forest grow single)
open Q4Branches (values)
open scoped Q4Field
noncomputable section
variable {I : Type} {n m : ℕ} {b : Book} {s : V E n} {x : V E (n+1)}
  {l h : E} {u : Twins E}

def low (b : Book) (f : Pair E (n+2)) (s : V E n) (u : Twins E) (k : Sides E) (r : E) :=
  Seen b 2 (u=children (prior f) s) (fun t => ∀ i,
    form (u i).swap (k i) t=form (children (prior f) s i).swap
      (Q4Siblings.read (cross f) s i) t) r
def high (b : Book) (f : Pair E (n+2)) (s : V E n) (u : Twins E) (r : E) :=
  Seen b 1 (u=children (prior f) s)
    (fun t => ∀ i, proj t (u i)=proj t (children (prior f) s i)) r

/--
id: F6524
from: [I0807, F5978, F5980, F5983, F6509, F6519]
keywords: [fraction leaf, scalar shift, posted cross, last layer]

The two primary components are recovered even though the cross
can be arbitrary when the quadratic tag is drawn.
-/
theorem leaf (safe : Safe b) (f : Pair E (n+2)) (k v : Sides E) (r : E)
    (t : low b f s u k r)
    (p : Layer b (Q4Siblings.operand (shifted f r)) s (fun i => form (u i).swap (k i) r) x l h)
    (ok : l=h*(v false*v true)) (right : v=Q4Siblings.read (shifted f r) x) :
    u=children (prior f) s := by
  have eq := product safe _ v p ok right
  exact safe.localCost t (fun i => (congrFun eq i).trans (edge f r s i)) (by decide)
    (Q4Tags.last (self _) (fun _ => u) (fun _ => children (prior f) s) (fun _ => k)
      (fun _ => Q4Siblings.read (cross f) s)
      (fun _ _ => rfl) (fun _ _ => rfl) (fun _ _ => rfl) (fun _ _ => rfl))

/--
id: F6525
from: [I0807, F5977, F5979, F5982, F6509, F6518]
keywords: [fraction layer, projection after merge, both siblings]

A single linear question recovers both pairs when their
projected claims have survived the weighted layer.
-/
theorem lift (safe : Safe b) (f : Pair E (n+2)) (v : Twins E) (r : E)
    (t : high b f s u r)
    (p : Layer b (operand f r) s (fun i => proj r (u i)) x l h)
    (ok : l=h*proj r (merge v)) (right : v=children f x) :
    u=children (prior f) s := by
  have eq := p.sound safe (interior f r s).1 (by rw [ok,right]; rfl)
  exact safe.localCost t (fun i => (congrFun eq i).trans ((interior f r s).2 i)) (by decide)
    (ordinary (self _) (fun _ => u) (fun _ => children (prior f) s)
      (fun _ _ => rfl) (fun _ _ => rfl))

variable (b) (e : I → E × E)
inductive Path : (n : ℕ) → Forest I (n+1) → V E n → Twins E →
    {m : ℕ} → (Row m → I) → V E m → E → E → Prop
  | last {n : ℕ} (p : Row (n+2) → I) (s : V E n) (u : Twins E)
      (k v : Sides E) (x : V E (n+1)) (l h r c : E)
      (tag : low b (e ∘ p) s u k r)
      (wire : Layer b (Q4Siblings.operand (shifted (e ∘ p) r)) s
        (fun i => form (u i).swap (k i) r) x l h)
      (check : l=h*(v false*v true))
      (line : Seen b 1 (v=Q4Siblings.read (shifted (e ∘ p) r) x)
        (fun i => Mixed i v=project (shifted (e ∘ p) r) (Fin.cons i x)) c) :
      Path n (grow (single p)) s u p (Fin.cons c x) (Mixed c v) r
  | up {n m : ℕ} {p : Row m → I} {y : V E m} {g z : E}
      (a : Forest I (n+2)) (s : V E n) (u v : Twins E) (x : V E (n+1)) (l h r : E)
      (tag : high b (values e a) s u r)
      (wire : Layer b (operand (values e a) r) s (fun i => proj r (u i)) x l h)
      (check : l=h*proj r (merge v))
      (tail : Path (n+1) a x v p y g z) :
      Path n (grow a) s u p y g z

variable {b e} {p : Row m → I} {y : V E m} {g z : E}

/--
id: F6526
from: [I0807, F5993, F5995, F6520, F6524, F6525]
keywords: [rational tree, all layers, one reported line, consistent answer]

The terminal projection and each transmitted equation imply
the initial pairs outside local loss sets, at arbitrary depth.
-/
theorem Path.sound {a : Forest I (n+1)}
    (q : Path b e n a s u p y g z) (safe : Safe b)
    (ok : project (shifted (e ∘ p) z) y=g) : u=children (values e a) s := by
  induction q with
  | last p s u k v x l h r c tag wire check line =>
    rw [show values e (grow (single p))=prior (e ∘ p) from rfl]
    have z0 := endPair safe (shifted (e ∘ p) r) c line ok.symm
    exact leaf safe (e ∘ p) k v r tag wire check z0
  | up a s u v x l h r tag wire check tail ih =>
    rw [← Q4Branches.combine]
    exact lift safe (values e a) v r tag wire check (ih ok)

def Tree (b : Book) (e : I → E × E) (a : Forest I 1) (v : E × E)
    (p : Row m → I) (y : V E m) (g z : E) :=
  let goal := PairedTrees.reduce e (Q4Path.root a)
  ∃ (r : E) (u : Twins E) (s : V E 0),
    Seen b 1 (v.1=goal.1 ∧ v.2=goal.2) (fun i => proj i v=proj i goal) r ∧
    proj r v=proj r (merge u) ∧ Path b e 0 a s u p y g z

/--
id: F6527
from: [I0807, F5994, F5996, F6511, F6526]
keywords: [root pair, denominator, linear tag, rational reconstruction]

The first tag uses the claimed and the true root. Later reports
are absent from this question, including the two child pairs.
-/
theorem Tree.sound {a : Forest I 1} {v : E × E}
    (t : Tree b e a v p y g z) (safe : Safe b)
    (ok : project (shifted (e ∘ p) z) y=g) : v=PairedTrees.reduce e (Q4Path.root a) := by
  obtain ⟨r,u,s,d,h,q⟩ := t
  rw [q.sound safe ok,Q4Branches.node] at h
  have e := safe.affine d h
  exact Prod.ext e.1 e.2

end
end Akita.Q4RationalWalk
