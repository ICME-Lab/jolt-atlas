import Akita.Q4Siblings

/-! I0786. Common tags on two or more retained siblings. -/
namespace Akita.Q4Tags
open Q4Checks Q4Tape Finset Polynomial Suffix TreeEndpoints
noncomputable section
variable {F I : Type} [Field F] {Ω : Type*}

abbrev Vec (F I : Type) := I → F × F
def form (a : F × F) (c x : F) := a.1 + x*(a.2+x*c)
def mix (a : Vec F I) (c : I → F) (x : F) := fun i => form (a i) (c i) x

/--
id: F5976
from: [I0786, F5567, F5899, F5959]
keywords: [common tag, mixed siblings, quadratic, disputed coefficient, arbitrary cross terms]

Two vector coefficients are determined up to a single degree-two
charge. The last coefficient is posted before the challenge but is
otherwise arbitrary. With two zero cross terms the price is one.
-/
theorem separate {d : ℕ} (x : Draw Ω F) (a b : Ω → Vec F I) (c h : Ω → I → F)
    (oa : Fixed x a) (ob : Fixed x b) (oc : Fixed x c) (oh : Fixed x h)
    (deg : d=2 ∨ (d=1 ∧ ∀ w, c w=h w)) :
    Test F d (fun w => mix (a w) (c w) (x.get w)=mix (b w) (h w) (x.get w))
      (fun w => a w=b w) := by
  refine ⟨x,fun w => ?_⟩
  by_cases e : a w=b w
  · exact ⟨0,by simp,fun z => ⟨fun _ => by simp,fun _ => by dsimp only; rw [oa,ob,e]⟩⟩
  obtain ⟨i,g⟩ := Function.ne_iff.mp e
  let p : F[X] := C ((a w i).1-(b w i).1) +
    X*(C ((a w i).2-(b w i).2)+X*C (c w i-h w i))
  have low : p.natDegree≤d := by
    unfold p
    rcases deg with rfl|⟨rfl,eq⟩
    · compute_degree!
    rw [eq,sub_self,map_zero,mul_zero,add_zero]
    compute_degree!
  refine ⟨p,low,fun z => ⟨?_,?_⟩⟩
  · intro eq
    rw [oa,ob,oc,oh,x.read] at eq
    have t := congrFun eq i
    simp only [mix,form] at t
    simp only [p,eval_add,eval_C,eval_X,eval_mul]
    linear_combination t
  · intro zp
    have u := congrArg (fun t : F[X] => t.coeff 0) zp
    have v := congrArg (fun t : F[X] => t.coeff 1) zp
    simp [p,coeff_X_mul] at u v
    exact (g (Prod.ext (sub_eq_zero.mp u) (sub_eq_zero.mp v))).elim

variable [Fintype F] [DecidableEq F] [Fintype Ω]

/--
id: F5977
from: [I0786, F5899, F5976]
keywords: [fraction numerator, denominator, common tag, two siblings, root]

One scalar tests the component pairs at every retained position.
-/
theorem ordinary (x : Draw Ω F) (a b : Ω → Vec F I)
    (oa : Fixed x a) (ob : Fixed x b) :
    Cost (Q F) 1 (fun w => ∀ i, proj (x.get w) (a w i)=proj (x.get w) (b w i))
      (fun w => a w=b w) := by
  apply (separate (d:=1) x a b (fun _ _ => 0) (fun _ _ => 0) oa ob
    (fun _ _ => rfl) (fun _ _ => rfl) (.inr ⟨rfl,fun _ => rfl⟩)).cost.map
  intro w h bad
  exact ⟨funext fun i => by simpa [mix,form,proj] using h i,bad⟩

/--
id: F5978
from: [I0786, F5899, F5976, F5567]
keywords: [mixed final layer, cross product, incoming endpoints, soundness]

Swap the primary coordinates to put the denominator first.
The two primary components are recovered without certifying the
cross messages independently.
-/
theorem last (x : Draw Ω F) (a b : Ω → Vec F I) (c h : Ω → I → F)
    (oa : Fixed x a) (ob : Fixed x b) (oc : Fixed x c) (oh : Fixed x h) :
    Cost (Q F) 2 (fun w => ∀ i, form (a w i).swap (c w i) (x.get w)=
      form (b w i).swap (h w i) (x.get w)) (fun w => a w=b w) := by
  apply (separate (d:=2) x (fun w i => (a w i).swap) (fun w i => (b w i).swap)
    c h (fun w z => by dsimp only; rw [oa]) (fun w z => by dsimp only; rw [ob])
    oc oh (.inl rfl)).cost.map
  intro w t bad
  refine ⟨funext (t ·),fun e => bad ?_⟩
  exact funext fun i => Prod.swap_injective (congrFun e i)

end
end Akita.Q4Tags
