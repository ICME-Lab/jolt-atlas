import Akita.Q4Rounds

/-! I0807. The inherited pair at the first question and the
nondividing weighted steps each use their own local annotation. -/
namespace Akita.Q4Weighted
open Q4Field Q4Question Q4Cube Q4Trees WeightedDevice TreeEndpoints
  Q4Siblings RowCheck EntryPrices Suffix
open scoped Q4Field
noncomputable section
variable {n : ℕ} {b : Book}

inductive Sweep (b : Book) : {n : ℕ} → Fn E n → V E n → E → E →
    V E n → E → E → Prop
  | done (f : Fn E 0) (s x : V E 0) (a d : E) : Sweep b f s a d x a d
  | next {n : ℕ} {f : Fn E (n+1)} {s x : V E n} {a d y l h : E} (u z r : E)
      (seen : Seen b 2 (a=d*weighted (Fin.cons y s) f)
        (fun v => top y a d u z v=step y*d*weighted s (fix f v)) r)
      (tail : Sweep b (fix f r) s (top y a d u z r) (step y*d) x l h) :
      Sweep b f (Fin.cons y s) a d (Fin.cons r x) l h

/--
id: F6517
from: [I0807, F5904, F5969, F5970, F6509]
keywords: [weighted packet, zero coordinate, nonzero scale, local price]

Each comparison has its own quadratic price. The homogeneous
denominator remains nonzero at all points.
-/
theorem Sweep.sound {f : Fn E n} {s x : V E n} {a d l h : E}
    (q : Sweep b f s a d x l h) (safe : Safe b) (low : Low 2 n f)
    (nz : d≠0) (ok : l=h*f x) : a=d*weighted s f := by
  induction q with
  | done f s x a d =>
    rw [weighted,Fintype.sum_unique]
    simp only [eqWeight,Fin.prod_univ_zero,one_mul]
    exact ok.trans (congrArg (fun y => d*f y) (Subsingleton.elim _ _))
  | @next n f s x a d y l h u z r seen tail ih =>
    let m : Q4Sweep.Update E E :=
      ⟨self _,fun _ => u,fun _ => z,fun _ _ => rfl,fun _ _ => rfl⟩
    have one := Q4Sweep.localStep (s:=fun _ => s) (y:=fun _ => y)
      (f:=fun _ => f) (a:=fun _ => a) (b:=fun _ => d) m
      (fun _ _ => rfl) (fun _ _ => rfl) (fun _ _ => rfl) (fun _ _ => rfl)
      (fun _ _ => rfl) (fun _ => nz) (fun _ => low)
    have small := low
    rw [Low] at small
    exact safe.localCost seen (ih (small.2 r) (nonzero y d nz) ok) (by decide) one.cost

def Layer (b : Book) (f : Fn E (n+1)) (s : V E n) (u : Sides E)
    (x : V E (n+1)) (l h : E) :=
  ∃ (r z : E) (v : V E n), x=(Fin.cons r v : V E (n+1)) ∧
    Seen b 2 (u=halves f s)
      (fun i => quad i (u false) (u true) z=weighted s (fix f i)) r ∧
    Sweep b (fix f r) s (quad r (u false) (u true) z) 1 v l h

variable {f : Fn E (n+1)} {s : V E n} {u : Sides E} {x : V E (n+1)} {l h : E}

/--
id: F6518
from: [I0807, F5903, F5952, F5971, F6509, F6517]
keywords: [retained pair, inherited endpoints, quadratic slice, weighted layer]

The first question costs two for both endpoints together.
No extra projection or nonzero-coordinate condition is needed.
-/
theorem Layer.sound (q : Layer b f s u x l h) (safe : Safe b) (low : Low 2 (n+1) f)
    (ok : l=h*f x) : u=halves f s := by
  obtain ⟨r,z,v,rfl,t,g⟩ := q
  have e : First E (fun i => quad i (u false) (u true) z=weighted s (fix f i))
      (fun _ => u=halves f s) := by
    refine ⟨self _,fun _ => ?_⟩
    obtain ⟨p,d,j⟩ := slice low (eqWeight s)
    have a (i : E) : p.eval i=weighted s (fix f i) := j i
    refine ⟨u false,u true,z,p,d,fun i => ⟨fun eq => eq.trans (a i).symm,?_⟩⟩
    intro p0 p1
    funext i
    cases i
    · exact p0.trans (a 0)
    exact p1.trans (a 1)
  rw [Low] at low
  have z0 := g.sound safe (low.2 r) one_ne_zero ok
  rw [one_mul] at z0
  exact safe.localCost t z0 (by decide) e.cost

/--
id: F6519
from: [I0807, F5973, F5975, F6518]
keywords: [product tree, two true siblings, Boolean identity, local implication]

At a true child pair the checked scalar product recovers both
parent projections on a history avoiding the layer losses.
-/
theorem product (safe : Safe b) (a : Scalar E (n+2)) (v : Sides E)
    (q : Layer b (operand a) s u x l h) (ok : l=h*(v false*v true)) (right : v=read a x) :
    u=read (parent a) s := by
  rw [← (products a s).2]
  exact q.sound safe (products a s).1 (by rw [ok,right]; rfl)

/--
id: F6520
from: [I0807, F5974, F6509]
keywords: [terminal line, last projection, prescribed leaf, fixed high point]

The last scalar question binds the two child projections at
the prescribed high point, before any later use of the answer.
-/
theorem endPair (safe : Safe b) (a : Scalar E (n+1)) (c : E)
    (t : Seen b 1 (u=read a s) (fun i => Mixed i u=project a (Fin.cons i s)) c)
    (ok : Mixed c u=project a (Fin.cons c s)) : u=read a s :=
  safe.localCost t ok (by decide)
    (Q4Siblings.line (self _) (fun _ => a) (fun _ => s) (fun _ => u)
      (fun _ _ => rfl) (fun _ _ => rfl) (fun _ _ => rfl))

end
end Akita.Q4Weighted
