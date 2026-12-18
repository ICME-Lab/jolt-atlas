import Akita.Q4Tape
import Akita.ChallengeRuns

/-! I0789. Price a genuinely rectangular residual array together
with a preexisting scalar. Either axis can have a structured index. -/
namespace Akita.Q4Bilinear
open Q4Tape ChallengeRuns Suffix Finset
noncomputable section

variable {I J Ω : Type*} [Fintype I] [Fintype J]
variable {F : Type} [Field F]
abbrev Coins (I J F : Type*) := (J → F) × (I → F)
def mix (d : I → J → F) (x : Coins I J F) :=
  ∑ i, ∑ j, x.2 i*(x.1 j*d i j)

/--
id: F6037
from: [I0789, F1521, F1522, F4034]
keywords: [two axes, nonzero entry, offset, arbitrary indices]

A single nonzero entry fixes a surviving row to test. The cost does
not depend on the dimensions or on any independent additive offset.
-/
theorem protectedMix [Fintype F] [DecidableEq F] [DecidableEq I] [DecidableEq J]
    (d : I → J → F) (i : I) (j : J) (bad : d i j ≠ 0) :
    protectedAt 2 (mix d) := by
  let v := fun x : J → F => fun r => AffineBatch.form (d r) x
  have nz : bound (Q F) 1 (univ.filter fun x => v x i = 0) :=
    affine (d i) j bad 0 _ fun x h => by rw [zero_add]; exact (mem_filter.mp h).2
  have id : mix d=fun x => AffineBatch.form (v x.1) x.2 := by
    funext x
    change (∑ i, ∑ j, x.2 i*(x.1 j*d i j))=∑ i, x.2 i*∑ j, x.1 j*d i j
    simp only [mul_sum]
  rw [id]
  exact project v i nz

variable [Fintype F] [DecidableEq F] [DecidableEq I] [DecidableEq J] [Fintype Ω]
variable {P : Ω → Prop}

/--
id: F6038
from: [I0789, F6037, F5891]
keywords: [rectangular residual, offset, joint implication, adaptive suffix]

A successful suffix can depend on both vectors. The scalar and
entire array must be unchanged under their joint replacement.
-/
theorem recover (x : Draw Ω (Coins I J F)) (c : Ω → F) (d : Ω → I → J → F)
    (oc : Fixed x c) (od : Fixed x d)
    (ok : ∀ w, P w → c w+mix (d w) (x.get w)=0) :
    Cost (Q F) 2 P (fun w => c w=0 ∧ ∀ i j, d w i j=0) := by
  apply exchange x
  intro w u hit
  have eq (a) (ha : a ∈ u) : c w+mix (d w) a=0 := by
    have e := ok _ (hit a ha).1
    rwa [oc,od,x.read] at e
  by_cases good : ∀ i j, d w i j=0
  · have empty : u=∅ := by
      apply eq_empty_of_forall_notMem
      intro a ha
      apply (hit a ha).2
      rw [oc,od]
      exact ⟨by simpa only [mix,good,mul_zero,sum_const_zero,add_zero] using eq a ha,good⟩
    simp [bound,empty]
  push Not at good
  obtain ⟨i,j,ne⟩ := good
  exact protectedMix (d w) i j ne (c w) u eq

omit [Fintype F] [DecidableEq F] [DecidableEq I] [DecidableEq J] in
/--
id: F6039
from: [I0789, F6037]
keywords: [mass, linearity, target subtraction, two axes]

Subtraction of two arrays may be performed before or after testing.
-/
theorem sub (u v : I → J → F) (x : Coins I J F) :
    mix (fun i j => u i j-v i j) x=mix u x-mix v x := by
  simp only [mix,mul_sub,sum_sub_distrib]

end
end Akita.Q4Bilinear
