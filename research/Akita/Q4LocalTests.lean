import Akita.Q4AtRange

/-! I0807. Tests for joint blocks and one quadratic reply. -/
namespace Akita.Q4LocalTests
open Q4Field Q4Question Q4Bilinear Suffix RowCheck Polynomial
open scoped Q4Field
noncomputable section
variable {b : Book} {I J : Type} [Fintype I] [Fintype J]
  [DecidableEq I] [DecidableEq J] {c : E}

def Rectangle (b : Book) (c : E) (e : I → J → E) (x : Coins I J E) :=
  Seen b 2 (c=0 ∧ ∀ i j, e i j=0) (fun a => c+mix e a=0) x

/--
id: F6540
from: [I0807, F6038, F6509]
keywords: [bilinear tags, fixed matrix, joint answer, scalar residual]

Both vectors are part of one fresh question.
-/
theorem rectangle {e : I → J → E} {x : Coins I J E} (safe : Safe b)
    (r : Rectangle b c e x) (ok : c+mix e x=0) : c=0 ∧ ∀ i j, e i j=0 :=
  safe.localCost r ok (by decide)
    (Q4Bilinear.recover (self _) (fun _ => c) (fun _ => e)
      (fun _ _ => rfl) (fun _ _ => rfl) (fun _ h => h))

variable {n : ℕ}
def Probe (b : Book) (c : E) (e : I → Row n → E) (x : V E n × (I → E)) :=
  Seen b (n+1) (c=0 ∧ ∀ i j, e i j=0)
    (fun a => Q4Projection.mix (fun _ => c) e a.1 a.2=0) x

/--
id: F6541
from: [I0807, F5883, F6508]
keywords: [joint answer, table family, affine offset, full block]

A common multilinear point and the independent labels are one
reply. The number of labels does not enter the price.
-/
theorem probe {e : I → Row n → E} {x : V E n × (I → E)} (safe : Safe b)
    (r : Probe b c e x) (cap : n+1≤232)
    (ok : Q4Projection.mix (fun _ => c) e x.1 x.2=0) :
    c=0 ∧ ∀ i j, e i j=0 := by
  apply safe.read r ok cap
  intro bad
  apply Q4Projection.cost
  by_cases z : c=0
  · push Not at bad
    exact .inr (bad z)
  exact .inl fun _ => z

def Quad (b : Book) (a d e x : E) :=
  Seen b 2 (a=0 ∧ d=0 ∧ e=0) (fun t => a+t*(d+t*e)=0) x

/--
id: F6542
from: [I0807, F5899, F5976, F6509]
keywords: [three openings, degree two, middle coefficient, fixed batch]

After the three coefficients have been fixed, one scalar
recovers all three, including the leading coefficient.
-/
theorem quad {a d e x : E} (safe : Safe b)
    (r : Quad b a d e x) (h : a+x*(d+x*e)=0) : a=0 ∧ d=0 ∧ e=0 := by
  apply safe.localCost r h (by decide)
  apply Q4Checks.Test.cost
  let p : E[X] := C a+X*(C d+X*C e)
  refine ⟨self _,fun _ => ⟨p,by unfold p; compute_degree!,fun t => ⟨?_,?_⟩⟩⟩
  · intro eq
    simpa only [p,eval_add,eval_mul,eval_C,eval_X] using eq
  · intro eq
    have u := congrArg (fun f : E[X] => f.coeff 0) eq
    have v := congrArg (fun f : E[X] => f.coeff 1) eq
    have w := congrArg (fun f : E[X] => f.coeff 2) eq
    simp [p,coeff_X_mul] at u v w
    exact ⟨u,v,w⟩

end
end Akita.Q4LocalTests
