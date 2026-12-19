import Akita.Q4Weighted

/-! I0807. A complete product descent with no use of a
conditional distribution on a selected subtree. -/
namespace Akita.Q4ProductWalk
open Q4Field Q4Question Q4Weighted Q4Siblings Q4Rational
  RowCheck EntryPrices Suffix
open Q4Path (Forest reduce grow single root)
open scoped Q4Field
noncomputable section
variable {I : Type} (b : Book) (e : I → E)

inductive Path : (n : ℕ) → Forest I (n+1) → V E n → Sides E →
    {m : ℕ} → (Row m → I) → V E m → E → Prop
  | last {n : ℕ} (p : Row (n+1) → I) (s : V E n) (u : Sides E) (c : E)
      (t : Seen b 1 (u=read (e ∘ p) s)
        (fun i => Mixed i u=project (e ∘ p) (Fin.cons i s)) c) :
      Path n (single p) s u p (Fin.cons c s) (Mixed c u)
  | up {n m : ℕ} {p : Row m → I} {y : V E m} {g : E}
      (a : Forest I (n+2)) (s : V E n) (u v : Sides E) (x : V E (n+1)) (l h : E)
      (wire : Layer b (operand (reduce e a)) s u x l h)
      (check : l=h*(v false*v true))
      (tail : Path (n+1) a x v p y g) :
      Path n (grow a) s u p y g

variable {b e} {m n : ℕ} {p : Row m → I} {y : V E m} {g : E}

/--
id: F6521
from: [I0807, F5984, F5988, F6519, F6520]
keywords: [product descent, complete path, line, retained roots]

Once the transmitted last line equals its true projection,
a clean path recovers the entire initial sibling pair.
-/
theorem Path.sound {s : V E n} {a : Forest I (n+1)} {u : Sides E}
    (r : Path b e n a s u p y g) (safe : Safe b)
    (ok : g=project (e ∘ p) y) : u=read (reduce e a) s := by
  induction r with
  | last p s u c t =>
    have eq : reduce e (single p)=e ∘ p := by funext i; simp [reduce,single,leaves]
    rw [eq]
    exact endPair safe _ c t ok
  | up a s u v x l h wire check tail ih =>
    rw [← Q4Path.fold]
    exact product safe _ v wire check (ih ok)

/--
id: F6522
from: [I0807, F5985, F5989, F6521]
keywords: [word product, true leaves, complete source, scalar prefix]

The two initial siblings give the product with all multiplicities.
-/
theorem words {s : V E 0} {a : Forest I 1} {u : Sides E}
    (r : Path b e 0 a s u p y g) (safe : Safe b)
    (ok : g=project (e ∘ p) y) :
    u false*u true=((leaves (root a)).map e).prod := by
  rw [r.sound safe ok,Q4Path.empty,Q4Path.empty,root,grow,leaves,
    Multiset.map_add,Multiset.prod_add]
  rfl

def Count (b : Book) (e : I → E) (a : Forest I 6) (z : Scalar E 6)
    (p : Row m → I) (y : V E m) (g : E) :=
  ∃ x : V E 5, Seen b 5 (z=reduce e a) (fun i => read z i=read (reduce e a) i) x ∧
    Path b e 5 a x (read z x) p y g

/--
id: F6523
from: [I0807, F5991, F5992, F6509, F6521]
keywords: [64 roots, five high coordinates, common siblings, count table]

All advertised count roots are fixed before the five high
coordinates, irrespective of how their leaves are interpreted.
-/
theorem Count.sound {a : Forest I 6} {z : Scalar E 6}
    (r : Count b e a z p y g) (safe : Safe b)
    (ok : g=project (e ∘ p) y) : z=reduce e a := by
  obtain ⟨x,t,k⟩ := r
  exact safe.localCost t (k.sound safe ok) (by decide)
    (Q4Split.recover (self _) (fun _ => z) (fun _ => reduce e a)
      (fun _ _ => rfl) (fun _ _ => rfl))

end
end Akita.Q4ProductWalk
