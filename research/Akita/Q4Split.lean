import Akita.Q4Path

/-! I0786. Opening a stack of slices at one common point. -/
namespace Akita.Q4Split
open Q4Tape Q4Trees Q4Checks Q4Path Q4Siblings Suffix RowCheck EntryPrices Finset
open CommonSquares (plane)
noncomputable section
variable {F I J : Type} [Field F] {Ω : Type*} {k n : ℕ}

/--
id: F5990
from: [I0786, F5902, F5914]
keywords: [stacked opening, common point, slice, first disagreement, shared coordinates]

All claimed slices must be determined before the common point.
At most one wrong slice per exterior is needed, even if they are
dependent or there are no wrong slices on other exteriors.
-/
theorem shared (x : Draw Ω (V F n)) (a b : Ω → J → Scalar F n)
    (fa : Fixed x a) (fb : Fixed x b) :
    Projection F n (fun w => ∀ j, project (a w j) (x.get w)=project (b w j) (x.get w))
      (fun w => a w=b w) := by
  refine ⟨x,fun w => ?_⟩
  by_cases h : a w=b w
  · exact ⟨0,fun z => ⟨fun _ => by simp [project],fun _ => by dsimp only; rw [fa,fb,h]⟩⟩
  obtain ⟨j,e⟩ := Function.ne_iff.mp h
  refine ⟨a w j-b w j,fun z => ⟨?_,fun v => (e (sub_eq_zero.mp v)).elim⟩⟩
  intro m
  rw [fa,fb,x.read] at m
  have v := m j
  unfold project at v ⊢
  simp only [Pi.sub_apply,sub_mul,sum_sub_distrib,v,sub_self]

variable [Fintype Ω] [Fintype F] [DecidableEq F]

/--
id: F5991
from: [I0786, F5990, F5902, F5894, F4371]
keywords: [split roots, retained pair, upper coordinates, low bit omitted]

The two low slices are retained separately. The unused low
coordinate is not part of the fresh block needed by this test.
-/
theorem recover (x : Draw Ω (V F n)) (a b : Ω → Scalar F (n+1))
    (fa : Fixed x a) (fb : Fixed x b) :
    Cost (Q F) n (fun w => read (a w) (x.get w)=read (b w) (x.get w))
      (fun w => a w=b w) := by
  apply (shared x (fun w => plane (a w)) (fun w => plane (b w))
    (fun w r => by dsimp only; rw [fa]) (fun w r => by dsimp only; rw [fb])).cost.map
  intro w h bad
  refine ⟨fun j => congrFun h j,fun eq => bad ?_⟩
  funext i
  have u := congrFun (congrFun eq (i 0)) (Fin.tail i)
  simpa only [plane,Fin.cons_self_tail] using u

/--
id: F5992
from: [I0786, F5988, F5991, F5895]
keywords: [count columns, 64 roots, five coordinates, complete product tree, genuine leaves]

The actual range counter packet has width 64. Its first two
projected siblings are computed by the reader from those 64 values.
-/
theorem count {P : Ω → Prop} (x : Draw Ω (V F 5)) (a : Forest I 6)
    (e : Ω → I → F) (u : Ω → Scalar F 6)
    (oe : Fixed x e) (ou : Fixed x u)
    (path : Path P e k 5 a x.get (fun w => read (u w) (x.get w))) :
    Cost (Q F) (price 6 k+5) P (fun w => u w=reduce (e w) a) := by
  exact path.cost.chain (recover x u (fun w => reduce (e w) a) ou
    (fun w r => by dsimp only; rw [oe]))

end
end Akita.Q4Split
