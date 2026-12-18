import Akita.Q4Scatter

/-! I0790. In the product reader the two scalar claims are folded
into a running linear residual after the product has been checked. -/
namespace Akita.Q4Merge
open Suffix Q4Tape Q4Checks Q4Run EntryPrices RowCheck Finset
noncomputable section

variable {Ω : Type*} {F : Type} [Field F] {q d n : ℕ}
variable {P R S : Ω → Prop}

section
variable [Fintype Ω]

/--
id: F6055
from: [I0790, F5894, F5986]
keywords: [backward propagation, residual, successful suffix, conjunction]

Prior and subsequent deterministic conditions are retained at
no extra cost when a reduction is used as part of a larger one.
-/
theorem keep (a : Cost q d P R) (p : ∀ w, S w → P w) :
    Cost q d S (fun w => S w ∧ R w) :=
  a.map (fun w h bad => ⟨p w h,fun t => bad ⟨h,t⟩⟩)

variable [Fintype F] [DecidableEq F]

/--
id: F6056
from: [I0790, F5901]
keywords: [linear residual, independent tags, simultaneous recovery, arbitrary width]

This version uses the actual prior scalar and the vector of true
discrepancies, both fixed before sampling the tags.
-/
theorem tags (r : Draw Ω (V F n)) (old : Ω → F) (e : Ω → V F n)
    (o : Fixed r old) (f : Fixed r e) :
    Cost (Q F) 1 (fun w => old w+AffineBatch.form (e w) (r.get w)=0)
      (fun w => old w=0 ∧ e w=0) := by
  apply Batch.cost (F:=F) (n:=n)
  refine ⟨r,fun w => ⟨old w,e w,fun a => ?_⟩⟩
  dsimp only
  rw [o,f,r.read]
  exact ⟨id,fun u v => ⟨u,v⟩⟩
end

structure End (Ω : Type*) (F : Type) [Field F] (n : ℕ) where
  x : Ω → V F n
  t : Ω → F
  u : Ω → F
  v : Ω → F
  r : Draw Ω (V F 2)

variable (m : End Ω F n) (a b : Ω → Row n → F) (g old : Ω → F)

def errors (w : Ω) : V F 2 :=
  ![m.u w-project (a w) (m.x w),m.v w-project (b w) (m.x w)]
def folded (w : Ω) :=
  old w+m.r.get w 0*(m.u w-project (a w) (m.x w))+
    m.r.get w 1*(m.v w-project (b w) (m.x w))
def Packet (old : Ω → F) :=
  Run 2 (fun w v => project (a w) v*project (b w) v) g m.x m.t ∧
    Fixed m.r old ∧ Fixed m.r (errors m a b)

variable [Fintype Ω] [Fintype F] [DecidableEq F]

/--
id: F6057
from: [I0790, F5955, F6056, F5986]
keywords: [quadratic inner product, two factor claims, terminal accumulator, adaptive messages]

At the same terminal point both recovered factors replace the
claims in the checked product. The earlier residual equals zero.
-/
theorem product (packet : Packet m a b g old) (check : ∀ w, P w →
    m.t w=m.u w*m.v w ∧ folded m a b old w=0) :
    Cost (Q F) (1+n*2) P (fun w => old w=0 ∧ g w=∑ i, a w i*b w i) := by
  have first := tags m.r old (errors m a b) packet.2.1 packet.2.2
  have start : Cost (Q F) 1 P (fun w => old w=0 ∧
      m.t w=project (a w) (m.x w)*project (b w) (m.x w)) := by
    apply first.map
    intro w h bad
    obtain ⟨pass,eq⟩ := check w h
    constructor
    · change old w+(∑ i, m.r.get w i*errors m a b w i)=0
      rw [Fin.sum_univ_two,← add_assoc]
      exact eq
    intro e
    apply bad
    have x : m.u w=project (a w) (m.x w) := sub_eq_zero.mp (congrFun e.2 0)
    have y : m.v w=project (b w) (m.x w) := sub_eq_zero.mp (congrFun e.2 1)
    exact ⟨e.1,by rw [pass,x,y]⟩
  apply start.chain
  exact (inner a b g m.t m.x packet.1).map fun _ h bad => ⟨h.2,fun e => bad ⟨h.1,e⟩⟩

end
end Akita.Q4Merge
