import Akita.Q4Unused

/-! I0792. Literal slots of the cubic test. The verifier obtains the
first 32 claims together and constructs the remaining 15 locally. -/
namespace Akita.Q4Formula
open Q4Clauses Q4Field Finset
open scoped Q4Field
noncomputable section
abbrev Words := Fin 32 → E
abbrev Known := Fin 15 → E
abbrev Tags := Fin 24 → E

def parts (u : Data) (ch lh lc : E) : Words :=
  Fin.append u.a ![u.j,u.gap,u.q,u.d,u.inv,u.slack,u.v,u.w,
    u.h,u.l,u.y,u.r,u.h1,u.l1,u.y1,u.r1,ch,lh,lc]
def aux (u : Data) (out half ta tr sc dc add b axis probe : E) : Known :=
  ![u.regular,u.fixed,out,half,ta,tr,sc,dc,add,b,axis,probe,u.target,u.cap,u.live]
def decode (x : Words) (y : Known) : Data :=
  ⟨fun i => x (Fin.castAdd 19 i),x 13,x 14,x 15,x 16,x 17,x 18,x 19,x 20,
    x 21,x 22,x 23,x 24,x 25,x 26,x 27,x 28,y 0,y 1,y 12,y 13,y 14⟩

def body (z rho eta : E) (w : Tags) (u : Data)
    (ch lh lc out half ta tr sc dc add b axis probe : E) :=
  probe*AffineBatch.form (vec u) w + b*(cross u+z*N u)+add*M u+
    u.inv*(tr*z*lh+ta*lc-sc*(floor u+half)-dc)-
    axis*(rho*b+eta*(u.d+out-z))*ch

def eval (z rho eta : E) (w : Tags) (x : Words) (y : Known) :=
  body z rho eta w (decode x y) (x 29) (x 30) (x 31)
    (y 2) (y 3) (y 4) (y 5) (y 6) (y 7) (y 8) (y 9) (y 10) (y 11)

/--
id: F6133
from: [I0792, F6125, F6126, F6127]
keywords: [32 words, 15 public terms, coordinate slots, row polynomial]

Restore the full structured input from precisely the 47 positions
in the reader, including the three shared channel reads.
-/
theorem unpack (z rho eta : E) (w : Tags) (u : Data)
    (ch lh lc out half ta tr sc dc add b axis probe : E) :
    eval z rho eta w (parts u ch lh lc) (aux u out half ta tr sc dc add b axis probe) =
    body z rho eta w u ch lh lc out half ta tr sc dc add b axis probe := by
  have h : decode (parts u ch lh lc) (aux u out half ta tr sc dc add b axis probe)=u := by
    have a : (fun i => parts u ch lh lc (Fin.castAdd 19 i))=u.a := by
      funext i
      exact Fin.append_left _ _ i
    unfold decode
    rw [a]
    rfl
  rw [eval,h]
  rfl

/--
id: F6134
from: [I0792, F6133]
keywords: [zero padding, unused stage, public probe, virtual zero]

The equality probe may be nonzero on a padded stage. It cannot
supply any contribution by itself when the live mask vanishes.
-/
theorem empty (z rho eta : E) (w : Tags) (probe : E) :
    eval z rho eta w 0 (fun i => if i=11 then probe else 0)=0 := by
  let a : Data := ⟨0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0⟩
  have d : decode 0 (fun i => if i=11 then probe else 0)=a := by rfl
  have t : tests a=0 := by
    funext i
    fin_cases i <;> simp [a,tests,total,F,step,M,bit,C,pre,N,U,L,Z]
  have g : vec a=0 := by
    funext i
    refine Fin.addCases (m:=13) (n:=11) (motive:=fun j => vec a j=0) ?_ ?_ i
    · intro j
      simp [vec,a]
    intro j
    rw [vec,Fin.append_right,t]
    rfl
  rw [eval,d,body,g]
  have h : AffineBatch.form (0:Tags) w=0 := by
    change (∑ i, w i*0)=0
    simp
  simp [a,M,h]

end
end Akita.Q4Formula
