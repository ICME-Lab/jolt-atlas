import Akita.CeilingWitness

/-! I0706. The complete arithmetic relation over the proof modulus.
The plans are public and fixed independently of the witness words. -/
namespace Akita.CeilingPacket
open Finset RatioDirection RatioBracket TernaryCell TernaryRow CeilingEnergy
open CeilingGuard CeilingWitness
open RoundTie (P)
open SharedDivisor (low)

variable {I : Type*} [Fintype I]

def front (x z : Row) (d : ℤ) := -score x (current z) 8192 d
def back (x z : Row) (d : ℤ) := score x (prior z) 8192 (d-1)-1

def field (x z u : I → Row) (d t c r v w : I → ℤ) :=
  (∀ i j, visible (x i j) (z i j) (u i j) (d i) (c i) (r i)) ∧
  (∀ i, low W (v i) ∧ low W (w i) ∧
    (front (x i) (z i) (d i) : ZMod P)=(v i : ZMod P) ∧
    (back (x i) (z i) (d i) : ZMod P)=(w i : ZMod P)) ∧
  pooled univ t z

def setup (x : I → Row) (d t c r : I → ℤ) :=
  group univ t ∧ (∀ i, admissible (t i) (d i)) ∧ (∀ i, plan (d i) (c i) (r i)) ∧
  (∀ i j, |x i j|≤2^62)

/--
id: F5164
from: [I0705, I0706, F5129, F5140, F5161, E05019]
keywords: [score intervals, honest converse, second direction, ordinary words]

Every integer witness passes both short ranges, even when the
positive predecessor is not the nearest one.
-/
theorem slacks (x z u : Row) (d c r : ℤ) (hd : 0<d) (ok : plan d c r)
    (acc : accepts x z u 8192 (d-1) d c r) :
    low W (front x z d) ∧ low W (back x z d) := by
  have t := TernaryRow.decode _ _ _ _ _ _ _ _ hd ok acc
  have b := RatioBracket.budget _ _ _ _ _ _ hd t
  rw [show d-(d-1)=1 by omega,one_mul] at b
  have cap := priorBound x z d hd (fun i => (acc.1 i).1) t.1 t.2.1
  unfold front back low W
  omega

/--
id: F5165
from: [I0659, I0705, I0706, F5139, F5156, F5160, F5163, F5164, E05019, E05025]
keywords: [full field equivalence, pooled energy, lifted scores, complete arithmetic]

Recover the cells, the upper scores and the lower scores in that order.
Every integer witness with the prescribed slacks also passes in the field.
-/
theorem arithmetic (x z u : I → Row) (d t c r v w : I → ℤ)
    (cfg : setup x d t c r) :
    field x z u d t c r v w ↔ ∀ i,
      accepts (x i) (z i) (u i) 8192 (d i-1) (d i) (c i) (r i) ∧
      front (x i) (z i) (d i)=v i ∧ back (x i) (z i) (d i)=w i := by
  obtain ⟨batch,band,ok,bound⟩ := cfg
  have pos (i : I) : 0<d i := by have := (band i).2.2.1; omega
  have toCell (i : I) (j : Fin 1024) :=
    source (x i j) (z i j) (u i j) (d i) (c i) (r i) (pos i)
      (band i).2.2.2.1 (bound i j) (ok i)
  have link (cell : ∀ i, cells (x i) (z i) (u i) (d i) (c i) (r i))
      (small : ∀ i, low W (v i))
      (eq : ∀ i, (front (x i) (z i) (d i) : ZMod P)=(v i : ZMod P)) :
      pooled univ t z ↔ ∀ i ∈ univ, front (x i) (z i) (d i)=v i :=
    guard _ _ _ _ _ _ batch (fun i _ => band i) (fun i _ j => (cell i j).1)
      (fun i _ => direction _ _ _ _ _ _ (pos i) (ok i) (cell i))
      (fun i _ => small i) (fun i _ => eq i)
  constructor
  · rintro ⟨vis,b,agg⟩
    have cell (i : I) : cells (x i) (z i) (u i) (d i) (c i) (r i) :=
      fun j => (toCell i j).mp (vis i j)
    have up := (link cell (fun i => (b i).1) (fun i => (b i).2.2.1)).mp agg
    intro i
    have a := up i (mem_univ i)
    obtain ⟨hv,hw,_,eq⟩ := b i
    have h := direction _ _ _ _ _ _ (pos i) (ok i) (cell i)
    have l := lower (x i) (z i) _ _ _ (pos i) (band i).2.2.2.1
      (fun j => (cell i j).1) h hv hw a eq
    refine ⟨⟨cell i,?_⟩,a,l⟩
    unfold front at a
    unfold low at hv hw
    omega
  · intro A
    have b (i : I) := slacks _ _ _ _ _ _ (pos i) (ok i) (A i).1
    refine ⟨fun i j => (toCell i j).mpr ((A i).1.1 j),?_,?_⟩
    · intro i
      rw [← (A i).2.1,← (A i).2.2]
      exact ⟨(b i).1,(b i).2,rfl,rfl⟩
    · apply (link (fun i => (A i).1.1) (fun i => (A i).2.1 ▸ (b i).1)
        (fun i => congrArg (fun a : ℤ => (a : ZMod P)) (A i).2.1)).mpr
      exact fun i _ => (A i).2.1

/--
id: F5166
from: [I0684, I0705, I0706, F5142, F5165, E05015, E05025]
keywords: [field normalization, exact projection, pooled integer ceiling, output semantics]

Project out all words. The rational optimizer is only used to
state the result and is absent from the field checks.
-/
theorem output (x h y : I → Row) (d t c r p q : I → ℤ)
    (cfg : setup x d t c r) (opt : ∀ i, cert (x i) (y i) 8192 (p i) (q i)) :
    (∃ z u v w, field x z u d t c r v w ∧ ∀ i, current (z i)=h i) ↔
    ∀ i, ((d i-1)*q i<p i ∧ p i≤d i*q i) ∧ code (x i) (d i) 1=h i := by
  have a (i : I) := (cfg.2.1 i).2.2.1
  have one (i : I) := projection (x i) (h i) (y i) 8192 (d i-1) (d i) (p i) (q i) (c i) (r i)
      (by decide) (by have := a i; omega) (by omega) (by decide) (by have := a i; omega) (cfg.2.2.1 i) (opt i)
  constructor
  · rintro ⟨z,u,v,w,b,a⟩ i
    exact (one i).mp ⟨z i,u i,((arithmetic _ _ _ _ _ _ _ _ _ cfg).mp b i).1,a i⟩
  · intro yes
    choose z u H using fun i => (one i).mpr (yes i)
    exact ⟨z,u,fun i => front (x i) (z i) (d i),fun i => back (x i) (z i) (d i),
      (arithmetic _ _ _ _ _ _ _ _ _ cfg).mpr fun i => ⟨(H i).1,rfl,rfl⟩,
      fun i => (H i).2⟩

end Akita.CeilingPacket
