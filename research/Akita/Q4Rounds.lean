import Akita.Q4Question

/-! I0807. One ordered path of ordinary sumcheck. At each step the
annotation uses only the restricted true operand, the old claim
and the supplied message. -/
namespace Akita.Q4Rounds
open Q4Field Q4Question Q4Cube Q4Checks Q4Carry Suffix FirstFault
  Finset RowCheck EntryPrices
open scoped Q4Field
noncomputable section
variable {n d : ℕ} {b : Book}

inductive Run (b : Book) (d : ℕ) : {n : ℕ} → Fn E n → E → V E n → E → Prop
  | done (f : Fn E 0) (g : E) (x : V E 0) : Run b d f g x g
  | more {k : ℕ} {f : Fn E (k+1)} {g t : E} {x : V E k}
      (a u v h : E) (shape : d=2 ∧ h=0 ∨ d=3)
      (seen : Seen b d (g=total f) (fun r => message g u v h r=total (fix f r)) a)
      (tail : Run b d (fix f a) (message g u v h a) x t) :
      Run b d f g (Fin.cons a x) t

variable {f : Fn E n} {g t : E} {x : V E n}

/--
id: F6512
from: [I0807, F5898, F5899, F5952, F5953, F6509]
keywords: [ordinary packet, true slice, chronological, quadratic, cubic]

Take a true slice at the present prefix and the announced message.
The local loss uses no terminal claim or later message.
-/
theorem one {f : Fn E (n+1)} {a u v h : E} (safe : Safe b)
    (shape : d=2 ∧ h=0 ∨ d=3) (low : Low d (n+1) f)
    (seen : Seen b d (g=total f) (fun r => message g u v h r=total (fix f r)) a)
    (ok : message g u v h a=total (fix f a)) : g=total f := by
  let m : Q4Run.Packet E E d := ⟨self _,fun _ => u,fun _ => v,fun _ => h,
    fun _ _ => rfl,fun _ _ => rfl,fun _ _ => rfl,fun _ => shape⟩
  have localTest := Q4Run.localRound (f:=fun _ => f) (g:=fun _ => g)
    m (fun _ _ => rfl) (fun _ _ => rfl) (fun _ => low)
  exact safe.localCost seen ok (by omega) localTest.test.cost

/--
id: F6513
from: [I0807, F5954, F6512]
keywords: [adaptive path, sumcheck, complete trajectory, true value]

A clean path recovers the Boolean sum. Every round has a
separate question even if the degree and the old claim recur.
-/
theorem Run.sound (r : Run b d f g x t) (safe : Safe b)
    (low : Low d n f) (ok : t=f x) : g=total f := by
  induction r with
  | done f g x =>
    rw [total,Fintype.sum_unique]
    exact ok.trans (congrArg f (Subsingleton.elim _ _))
  | more a u v h shape seen tail ih =>
    have l := low
    rw [Low] at l
    exact one safe shape low seen (ih (l.2 a) ok)

def Deferred (b : Book) (d : ℕ) (f : Fn E n) (g k : E) (x : V E n) (t : E) :=
  Run b d f (g+k) x (t+theta x*k)

/--
id: F6514
from: [I0807, F5957, F6512, F6513]
keywords: [pending scalar, omitted coefficient, starting claim, projected shift]

The annotated next goal equals the public next goal plus
the propagated scalar. The prover sends the same coefficients.
-/
theorem move (k u v h a : E) :
    message (g+k) u v h a=message g u v h a+a*k ∧
    theta (Fin.cons a x)*k=theta x*(a*k) := by
  simp only [message,theta,Fin.prod_univ_succ,Fin.cons_zero,Fin.cons_succ]
  constructor <;> ring

/--
id: F6515
from: [I0807, F5949, F6513]
keywords: [product sumcheck, modular operands, scalar opening, general dimension]

A terminal product of genuine evaluations recovers the complete
inner product in any dimension.
-/
theorem inner (safe : Safe b) (u v : Row n → E)
    (r : Run b 2 (fun y => project u y*project v y) g x t)
    (ok : t=project u x*project v x) : g=∑ i, u i*v i :=
  (r.sound safe (Q4Cube.dot u v).1 ok).trans (Q4Cube.dot u v).2

variable {Ω : Type*} (m : Q4Merge.End Ω E n) (l h : Ω → Row n → E) (start old : Ω → E)
  (w : Ω)

def Merged (b : Book) :=
  Run b 2 (fun y => project (l w) y*project (h w) y) (start w) (m.x w) (m.t w) ∧
  Seen b 1 (old w=0 ∧ Q4Merge.errors m l h w=0)
    (fun a => old w+AffineBatch.form (Q4Merge.errors m l h w) a=0) (m.r.get w)

/--
id: F6516
from: [I0807, F6057, F6510, F6515]
keywords: [terminal tags, both factors, signed residual, score, head]

Discharge both reports against the same source and keep
the incoming accumulator. Only the final local tag checks them.
-/
theorem two (safe : Safe b) (r : Merged m l h start old w b)
    (prod : m.t w=m.u w*m.v w) (e : Q4Merge.folded m l h old w=0) :
    old w=0 ∧ start w=∑ i, l w i*h w i := by
  have k := safe.tags r.2 (by
    change old w+(∑ i, m.r.get w i*Q4Merge.errors m l h w i)=0
    rw [Fin.sum_univ_two,← add_assoc]
    exact e)
  have u : m.u w=project (l w) (m.x w) := sub_eq_zero.mp (congrFun k.2 0)
  have v : m.v w=project (h w) (m.x w) := sub_eq_zero.mp (congrFun k.2 1)
  exact ⟨k.1,inner safe _ _ r.1 (by rw [prod,u,v])⟩

end
end Akita.Q4Rounds
