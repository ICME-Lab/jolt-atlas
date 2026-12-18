import Akita.Q4Tape
import Akita.Q4Projection

/-! I0785. Verifier primitives on the same tape. P denotes a check
at a later cut. R denotes what it should have certified upstream. -/
namespace Akita.Q4Checks
open Finset Polynomial Suffix Q4Tape RowCheck FirstFault
open scoped Classical
noncomputable section
variable {F : Type} [Field F] {Ω : Type*} {d n : ℕ} {P R : Ω → Prop}

def Test (F : Type) [Field F] (d : ℕ) (P R : Ω → Prop) :=
  ∃ x : Draw Ω F, ∀ w, ∃ p : F[X], p.natDegree≤d ∧
    ∀ a, (P (x.put w a) → p.eval a=0) ∧ (p=0 → R (x.put w a))

def Round (F : Type) [Field F] (d : ℕ) (P R : Ω → Prop) :=
  ∃ x : Draw Ω F, ∀ w, ∃ g u v h : F, ∃ p : F[X],
    p.natDegree≤d ∧ (d=2 ∧ h=0 ∨ d=3) ∧
    ∀ a, (P (x.put w a) → message g u v h a=p.eval a) ∧
      (g=p.eval 0+p.eval 1 → R (x.put w a))

def Reduction (F : Type) [Field F] (d n : ℕ) (P R : Ω → Prop) :=
  ∃ checks : ℕ → Ω → Prop, checks 0=R ∧ checks n=P ∧
    ∀ i<n, Round F d (checks (i+1)) (checks i)

def Batch (F : Type) [Field F] (n : ℕ) (P R : Ω → Prop) :=
  ∃ x : Draw Ω (V F n), ∀ w, ∃ c : F, ∃ e : V F n,
    ∀ a, (P (x.put w a) → c+AffineBatch.form e a=0) ∧
      (c=0 → e=0 → R (x.put w a))

def Projection (F : Type) [Field F] (n : ℕ) (P R : Ω → Prop) :=
  ∃ x : Draw Ω (V F n), ∀ w, ∃ e : Row n → F,
    ∀ a, (P (x.put w a) → EntryPrices.project e a=0) ∧
      (e=0 → R (x.put w a))

/--
id: F5898
from: [I0785, F4012, F3886]
keywords: [omitted slope, cubic, quadratic, verifier update, polynomial identity]

The degree-two and degree-three readers use the same interpolation
basis. The sum of the endpoints is the inherited claim in both cases.
-/
theorem Round.test (t : Round F d P R) : Test F d P R := by
  obtain ⟨x,r⟩ := t
  refine ⟨x,fun w => ?_⟩
  obtain ⟨g,u,v,h,p,low,shape,step⟩ := r w
  let m : F[X] := C u + X*(C g-C u-C u) + X*(X-1)*(C v+(X+1)*C h)
  have mlow : m.natDegree≤d := by
    rcases shape with ⟨rfl,rfl⟩|rfl
    · simp only [m,map_zero,mul_zero,add_zero]
      compute_degree!
    · unfold m
      compute_degree!
  have ev (a : F) : m.eval a=message g u v h a := by
    simp [m,message]
  refine ⟨m-p,(natDegree_sub_le ..).trans (max_le mlow low),fun a => ⟨?_,?_⟩⟩
  · intro e
    rw [eval_sub,ev,(step a).1 e,sub_self]
  · intro e
    apply (step a).2
    rw [← sub_eq_zero.mp e,ev,ev]
    unfold message
    ring

variable [Fintype F] [DecidableEq F] [Fintype Ω]

/--
id: F5899
from: [I0785, F5892, F3886]
keywords: [fixed polynomial, disagreement, fresh scalar, adaptive test]

The exchanged scalar is the only variable of the polynomial.
-/
theorem Test.cost (t : Test F d P R) : Cost (Q F) d P R := by
  obtain ⟨x,h⟩ := t
  apply scalar x
  intro w u hit
  obtain ⟨p,low,g⟩ := h w
  by_cases eq : p=0
  · have empty : u=∅ := eq_empty_of_forall_notMem
      fun a e => (hit a e).2 ((g a).2 eq)
    simp [empty]
  have sub : u ⊆ p.roots.toFinset := by
    intro a ha
    rw [Multiset.mem_toFinset,mem_roots eq,IsRoot.def]
    exact (g a).1 (hit a ha).1
  exact (card_le_card sub).trans
    ((Multiset.toFinset_card_le _).trans ((card_roots' p).trans low))

/--
id: F5900
from: [I0785, F5897, F5898, F5899]
keywords: [ordinary sumcheck, accepted path, tape, cumulative loss]

A terminal check of the genuine operands certifies the initial sum
with loss bounded by the degree times the number of rounds.
-/
theorem Reduction.cost (t : Reduction F d n P R) : Cost (Q F) (n*d) P R := by
  obtain ⟨f,rfl,rfl,h⟩ := t
  simpa using Q4Tape.walk (fun _ => d) f (fun i hi => (h i hi).test.cost)

/--
id: F5901
from: [I0785, F5891, F1191]
keywords: [batch, independent coefficients, many claims, single field unit]

Recover all entries and any fixed incoming residual simultaneously.
-/
theorem Batch.cost (t : Batch F n P R) : Cost (Q F) 1 P R := by
  obtain ⟨x,h⟩ := t
  apply exchange x
  intro w u hit
  obtain ⟨c,e,g⟩ := h w
  by_cases bad : e≠0 ∨ c≠0
  · have sub : u ⊆ (univ.filter fun a => c+AffineBatch.form e a=0) := by
      intro a ha
      exact mem_filter.mpr ⟨mem_univ _,(g a).1 (hit a ha).1⟩
    exact (Nat.mul_le_mul_right _ (card_le_card sub)).trans (GateProjection.affineLane c e bad)
  push Not at bad
  have empty : u=∅ := eq_empty_of_forall_notMem
    fun a ha => (hit a ha).2 ((g a).2 bad.2 bad.1)
  simp [bound,empty]

/--
id: F5902
from: [I0785, F5891, F1487]
keywords: [high coordinates, shared evaluation point, multilinear restriction, fixed table]

A fixed wrong entry suffices. Projection onto a Boolean cube costs
the dimension, including when unused coordinates have been omitted.
-/
theorem Projection.cost (t : Projection F n P R) : Cost (Q F) n P R := by
  obtain ⟨x,h⟩ := t
  apply exchange x
  intro w u hit
  obtain ⟨e,g⟩ := h w
  by_cases bad : e≠0
  · obtain ⟨i,ne⟩ := Function.ne_iff.mp bad
    exact EntryPrices.oneBlock e i ne (Equiv.refl _) u (fun a ha => (g a).1 (hit a ha).1)
  have empty : u=∅ := eq_empty_of_forall_notMem
    fun a ha => (hit a ha).2 ((g a).2 (not_not.mp bad))
  simp [bound,empty]

end
end Akita.Q4Checks
