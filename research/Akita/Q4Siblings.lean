import Akita.Q4Sweep
import Akita.Q4Carry

/-! I0786. Weighted layer semantics for a low-bit-first product tree. -/
namespace Akita.Q4Siblings
open Q4Tape Q4Sweep Q4Cube Q4Carry Suffix RowCheck EntryPrices
  Finset
open CommonSquares (plane)
noncomputable section
variable {F : Type} [Field F] {Ω : Type*} {n : ℕ}

abbrev Scalar (F : Type) (n : ℕ) := Row n → F
abbrev Sides (F : Type) := Bool → F

def read (a : Scalar F (n+1)) (x : V F n) : Sides F :=
  fun i => project (plane a i) x
def parent (a : Scalar F (n+1)) : Scalar F n :=
  fun i => plane a false i * plane a true i
def operand (a : Scalar F (n+1)) : Fn F n :=
  fun x => read a x false * read a x true
def halves (f : Fn F (n+1)) (s : V F n) : Sides F :=
  fun i => weighted s (fix f (if i then 1 else 0))
def Mixed (q : F) (r : Sides F) := LowProjection.mix q (r false) (r true)

/--
id: F5972
from: [I0786, F5948, F5951, F2493]
keywords: [weighted sum, Boolean restriction, sibling projection, low bit]

If the operand agrees with the parent table at Boolean addresses,
the two true weighted sums are the projected parent siblings.
This does not require the operand to be multilinear.
-/
theorem halves_eq (f : Fn F (n+1)) (a : Scalar F (n+1))
    (h : ∀ i, f (Q4Cube.corner i)=a i) (s : V F n) : halves f s=read a s := by
  funext b
  unfold halves weighted read project
  refine sum_congr rfl fun i _ => ?_
  have e : Q4Cube.corner (F:=F) (Fin.cons b i) =
      Fin.cons (if b then 1 else 0) (Q4Cube.corner i) := by
    funext j
    cases j using Fin.cases <;> simp [Q4Cube.corner]
  rw [fix,← e,h,mul_comm]
  rfl

/--
id: F5973
from: [I0786, F5947, F5948, F5949, F5972]
keywords: [binary product tree, sibling operands, Boolean product, multilinear extensions]

The degree-two operand uses separately extended children.
Only its Boolean restriction is used to recover the parent.
-/
theorem products (a : Scalar F (n+2)) (s : V F n) :
    Low 2 (n+1) (operand a) ∧ halves (operand a) s=read (parent a) s := by
  refine ⟨(Q4Cube.dot (plane a false) (plane a true)).1,halves_eq _ _ ?_ _⟩
  intro i
  simp only [operand,read,vertex,parent]

variable [Fintype Ω] [Fintype F] [DecidableEq F]

/--
id: F5974
from: [I0786, F5959, F2493]
keywords: [terminal line, inherited children, fixed discrepancy, scalar leaf]

The low-bit line uses both already fixed siblings. At cost one it
recovers them from a single genuine opening at the new point.
-/
theorem line (c : Draw Ω F) (a : Ω → Scalar F (n+1)) (x : Ω → V F n)
    (u : Ω → Sides F) (fa : Fixed c a) (fx : Fixed c x) (fu : Fixed c u) :
    Cost (Q F) 1 (fun w => Mixed (c.get w) (u w)=project (a w) (Fin.cons (c.get w) (x w)))
      (fun w => u w=read (a w) (x w)) := by
  let v w := read (a w) (x w)
  apply (affine c (fun w => u w false) (fun w => u w true-u w false)
    (fun w => v w false) (fun w => v w true-v w false)
    (by intro w r; dsimp only; rw [fu w r]) (by intro w r; dsimp only; rw [fu w r])
    (by intro w r; dsimp only [v]; rw [fa w r,fx w r]) (by intro w r; dsimp only [v]; rw [fa w r,fx w r])).map
  intro w h bad
  rw [CommonSquares.point] at h
  refine ⟨h,fun t => bad ?_⟩
  funext i
  cases i
  · exact t.1
  · have eq := t.2
    rw [t.1] at eq
    exact sub_left_inj.mp eq

/--
id: F5975
from: [I0786, F5971, F5973, F5894]
keywords: [binary product tree, inherited claims, weighted packets, relative curvature]

One checked equality with two genuine projected children recovers
both inherited claims at the old high coordinates.
-/
theorem layer (a : Ω → Scalar F (n+2)) (s : Ω → V F n)
    (u v : Ω → Sides F) (x : Ω → V F (n+1)) (l h : Ω → F)
    (wire : Wire (fun w => operand (a w)) s (fun w => u w false) (fun w => u w true) x l h) :
    Cost (Q F) ((n+1)*2)
      (fun w => l w=h w*(v w false*v w true) ∧ v w=read (a w) (x w))
      (fun w => u w=read (parent (a w)) (s w)) := by
  apply (wire.cost fun w => (products (a w) (s w)).1).map
  rintro w ⟨e,r⟩ bad
  refine ⟨by rw [e,r]; rfl,fun g => bad ?_⟩
  rw [← (products _ _).2]
  funext i
  cases i
  · exact g.1
  · exact g.2

end
end Akita.Q4Siblings
