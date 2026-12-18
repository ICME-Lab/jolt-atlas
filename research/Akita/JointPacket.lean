import Akita.SlantCover

/-! I0708. Replace just the two 28-bit ranges and project out all words. -/
namespace Akita.JointPacket
open Finset RatioDirection TernaryCell TernaryRow CeilingEnergy CeilingGuard CeilingWitness
open CeilingPacket SlantWord
open RoundTie (P)
variable {I : Type*} [Fintype I]

def check (x z u : I → Row) (d t c r s v w : I → ℤ) :=
  (∀ i j, visible (x i j) (z i j) (u i j) (d i) (c i) (r i)) ∧
  (∀ i, word (s i) ∧ word (v i) ∧ word (w i) ∧
    (front (x i) (z i) (d i) : ZMod P)=(first (s i) (v i) : ZMod P) ∧
    (back (x i) (z i) (d i) : ZMod P)=(second (s i) (w i) : ZMod P)) ∧
  pooled univ t z

/--
id: F5190
from: [I0706, I0708, F5165, F5187, E05040]
keywords: [joint field checks, scalar range elimination, unconditional refinement]

Every accepted triple supplies the two old slacks, even for a
noncanonical predecessor and for unused coarse addresses.
-/
theorem expand (x z u : I → Row) (d t c r s v w : I → ℤ)
    (h : check x z u d t c r s v w) :
    field x z u d t c r (fun i => first (s i) (v i)) (fun i => second (s i) (w i)) := by
  refine ⟨h.1,fun i => ?_,h.2.2⟩
  obtain ⟨a,b,l,eq⟩ := h.2.1 i
  have k := safe _ _ _ a b l
  exact ⟨k.1,k.2,eq⟩

/--
id: F5191
from: [I0705, I0706, I0708, F5141, F5165, F5166, F5184, F5189, F5190, E05039]
keywords: [three words, integer ceiling, complete projection, full coordinate coverage]

Requiring the three words preserves the entire output equivalence.
The canonical predecessor is selected inside the existence proof.
-/
theorem semantics (x h y : I → Row) (d t c r p q : I → ℤ)
    (cfg : setup x d t c r) (opt : ∀ i, cert (x i) (y i) 8192 (p i) (q i)) :
    (∃ z u s v w, check x z u d t c r s v w ∧ ∀ i, current (z i)=h i) ↔
    ∀ i, ((d i-1)*q i<p i ∧ p i≤d i*q i) ∧ code (x i) (d i) 1=h i := by
  constructor
  · rintro ⟨z,u,s,v,w,hc,a⟩
    exact (output _ _ _ _ _ _ _ _ _ cfg opt).mp ⟨z,u,_,_,expand _ _ _ _ _ _ _ _ _ _ hc,a⟩
  · intro ok
    have a (i : I) := (cfg.2.1 i).2.2.1
    choose z u acc using fun i => TernaryRow.encode (x i) (y i) 8192 (d i-1) (d i)
      (p i) (q i) (c i) (r i) (by decide) (by have := a i; omega) (by omega)
      (by decide) (by have := a i; omega) (cfg.2.2.1 i) (opt i) (ok i).1
    choose s v w tri using fun i => SlantCover.cover _ _ (JointWindow.slant _ _ _ _ _ _ _
      (cfg.2.1 i) (cfg.2.2.1 i) (acc i).1 (acc i).2.2)
    have base := (arithmetic x z u d t c r (fun i => first (s i) (v i))
      (fun i => second (s i) (w i)) cfg).mpr (fun i =>
        ⟨(acc i).1,(tri i).2.2.2.1.symm,(tri i).2.2.2.2.symm⟩)
    exact ⟨z,u,s,v,w,⟨base.1,fun i =>
      ⟨(tri i).1,(tri i).2.1,(tri i).2.2.1,(base.2.1 i).2.2⟩,base.2.2⟩,
      fun i => (acc i).2.1.trans (ok i).2⟩

/--
id: F5192
from: [I0706, I0707, I0708, F5166, F5191, E05036]
keywords: [output preservation, joint score decoder, witness replacement]

An old accepting packet can be replaced without changing any of
the output directions. The internal corrections may change.
-/
theorem replace (x z u y : I → Row) (d t c r p q v w : I → ℤ)
    (cfg : setup x d t c r) (opt : ∀ i, cert (x i) (y i) 8192 (p i) (q i))
    (old : field x z u d t c r v w) :
    ∃ z' u' s' v' w', check x z' u' d t c r s' v' w' ∧ ∀ i, current (z' i)=current (z i) :=
  (semantics _ _ _ _ _ _ _ _ _ cfg opt).mpr
    ((output _ _ _ _ _ _ _ _ _ cfg opt).mp ⟨z,u,v,w,old,fun _ => rfl⟩)

end Akita.JointPacket
