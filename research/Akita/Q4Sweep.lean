import Akita.Q4Run
import Akita.Q4Trees

/-! I0786. Weighted wire steps on a genuine low degree operand.
Each layer starts from two claims and discards the dummy old low bit.
Use the actual projective numerator and denominator of gkr.rs. -/
namespace Akita.Q4Sweep
open Q4Tape Q4Trees Q4Cube Q4Run Suffix WeightedDevice TreeEndpoints Finset
  RowCheck EntryPrices
noncomputable section
variable {F : Type} [Field F] {Ω : Type*} {n : ℕ}

structure Update (Ω : Type*) (F : Type) where
  coin : Draw Ω F
  u : Ω → F
  z : Ω → F
  oldU : Fixed coin u
  oldZ : Fixed coin z

def num (m : Update Ω F) (y a b : Ω → F) (w : Ω) :=
  top (y w) (a w) (b w) (m.u w) (m.z w) (m.coin.get w)
def den (y b : Ω → F) (w : Ω) := step (y w)*b w
def old (y : Ω → F) (s : Ω → V F n) (w : Ω) : V F (n+1) :=
  Fin.cons (y w) (s w)

inductive Sweep : {n : ℕ} → (Ω → Fn F n) → (Ω → V F n) → (Ω → F) → (Ω → F) →
    (Ω → V F n) → (Ω → F) → (Ω → F) → Prop
  | done (f : Ω → Fn F 0) (s x : Ω → V F 0) (a b : Ω → F) : Sweep f s a b x a b
  | more {k : ℕ} {f : Ω → Fn F (k+1)} {s x : Ω → V F k} {a b y l h : Ω → F}
      (m : Update Ω F) (data : Fixed m.coin f) (tailPt : Fixed m.coin s)
      (headPt : Fixed m.coin y) (oldA : Fixed m.coin a) (oldB : Fixed m.coin b)
      (tail : Sweep (rest m.coin f) s (num m y a b) (den y b) x l h) :
      Sweep f (old y s) a b (push m.coin x) l h

def start (c : Draw Ω F) (u v z : Ω → F) (w : Ω) :=
  quad (c.get w) (u w) (v w) (z w)

def Ends (f : Ω → Fn F (n+1)) (s : Ω → V F n) (u v : Ω → F) (w : Ω) :=
  u w=weighted (s w) (fix (f w) 0) ∧ v w=weighted (s w) (fix (f w) 1)

def Wire (f : Ω → Fn F (n+1)) (s : Ω → V F n) (u v : Ω → F)
    (x : Ω → V F (n+1)) (a b : Ω → F) : Prop :=
  ∃ (c : Draw Ω F) (z : Ω → F) (r : Ω → V F n),
    Fixed c f ∧ Fixed c s ∧ Fixed c u ∧ Fixed c v ∧ Fixed c z ∧ x=push c r ∧
    Sweep (rest c f) s (start c u v z) (fun _ => 1) r a b

/--
id: F5969
from: [I0786, F5951, F5952, F4368]
keywords: [weighted sumcheck, ratio, numerator, denominator, true operands]

On every exterior the true weighted slice has degree at most two.
Only the proof of soundness uses a quotient of the old coordinates.
-/
theorem localStep {f : Ω → Fn F (n+1)} {s : Ω → V F n} {a b y : Ω → F}
    (m : Update Ω F) (data : Fixed m.coin f) (tailPt : Fixed m.coin s)
    (headPt : Fixed m.coin y) (oldA : Fixed m.coin a) (oldB : Fixed m.coin b)
    (nz : ∀ w, b w≠0) (deg : ∀ w, Low 2 (n+1) (f w)) :
    Next F (fun w => num m y a b w=den y b w * weighted (s w) (rest m.coin f w))
      (fun w => a w=b w * weighted (old y s w) (f w)) := by
  refine ⟨m.coin,fun w => ?_⟩
  obtain ⟨p,d,e⟩ := slice (deg w) (eqWeight (s w))
  have term (r : F) : p.eval r=weighted (s w) (fix (f w) r) := e r
  have ha : b w*(a w/b w)=a w := mul_div_cancel₀ _ (nz w)
  refine ⟨b w,a w/b w,y w,m.u w,m.z w,p,d,nz w,fun r => ⟨?_,?_⟩⟩
  · intro h
    rw [ha,term]
    rw [num,den,rest,headPt,oldA,oldB,m.oldU,m.oldZ,m.coin.read,tailPt,data] at h
    exact h
  · intro h
    rw [oldA,oldB,old,headPt,tailPt,data,sides,← term,← term,← h,ha]

variable [Fintype Ω] [Fintype F] [DecidableEq F]

/--
id: F5970
from: [I0786, F5893, F5895, F5904, F5969, F4365]
keywords: [weighted suffix, true partial polynomial, denominator, whole run]

Every projective update uses fresh fields relative to the old
operand and the two transmitted coefficients.
-/
theorem Sweep.cost {f : Ω → Fn F n} {s x : Ω → V F n} {a b l h : Ω → F}
    (r : Sweep f s a b x l h) (nz : ∀ w, b w≠0) (deg : ∀ w, Low 2 n (f w)) :
    Cost (Q F) (n*2) (fun w => l w=h w * f w (x w))
      (fun w => a w=b w * weighted (s w) (f w)) := by
  induction r with
  | done f s x a b =>
    rw [zero_mul]
    refine sure fun w e => ?_
    rw [weighted,Fintype.sum_unique]
    simp only [eqWeight,Fin.prod_univ_zero,one_mul]
    exact e.trans (congrArg (fun y => b w * f w y) (Subsingleton.elim _ _))
  | @more k f s x a b y l h m data st yt atime bt tail ih =>
    rw [Nat.succ_mul]
    have low (w : Ω) : Low 2 k (rest m.coin f w) := by
      have t := deg w
      rw [Low] at t
      exact t.2 _
    exact (ih (fun w => nonzero _ _ (nz w)) low).chain
      (localStep m data st yt atime bt nz deg).cost

/--
id: F5971
from: [I0786, F5952, F5903, F5970, F5895]
keywords: [weighted layer, two endpoints, curvature, equality weights, genuine polynomial]

Starting with the retained endpoints and one curvature, a genuine
terminal check certifies both weighted sums. There is no charge
for projecting the old pair onto a separate line.
-/
theorem Wire.cost {f : Ω → Fn F (n+1)} {s : Ω → V F n} {u v a b : Ω → F}
    {x : Ω → V F (n+1)} (wire : Wire f s u v x a b)
    (deg : ∀ w, Low 2 (n+1) (f w)) :
    Cost (Q F) ((n+1)*2) (fun w => a w=b w*f w (x w)) (Ends f s u v) := by
  obtain ⟨c,z,r,data,st,ut,vt,zt,rfl,tail⟩ := wire
  have lo (w : Ω) : Low 2 n (rest c f w) := by
    have h := deg w
    rw [Low] at h
    exact h.2 _
  have h : First F (fun w => start c u v z w=1*weighted (s w) (rest c f w))
      (Ends f s u v) := by
    refine ⟨c,fun w => ?_⟩
    obtain ⟨p,d,e⟩ := slice (deg w) (eqWeight (s w))
    have term (t : F) : p.eval t=weighted (s w) (fix (f w) t) := e t
    refine ⟨u w,v w,z w,p,d,fun t => ⟨?_,?_⟩⟩
    · intro ok
      rw [start,rest,ut,vt,zt,c.read,st,data,one_mul] at ok
      exact ok.trans (term _).symm
    · intro l h
      rw [Ends,ut,vt,data,st,l,h,term,term]
      exact ⟨rfl,rfl⟩
  rw [Nat.succ_mul]
  exact (tail.cost (fun _ => one_ne_zero) lo).chain h.cost

end
end Akita.Q4Sweep
