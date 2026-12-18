import Akita.EdgePacket
import Akita.JointBlend

/-! I0716. Specialize the joint product round to residual-only rows. -/
namespace Akita.EdgePair
open Finset JointBlend EdgeCell EdgePacket CeilingEnergy EdgeAddress
open RoundTie (P)
noncomputable section
abbrev Channel := Fin 1024

structure Sheet where
  x : Row
  d : ℤ
  u : Row
  l : Row
  s : ℤ
  v : ℤ
  w : ℤ
  a : Sites

def out (r : Sheet) := current r.x r.d r.u r.l
def pre (r : Sheet) := prior (out r) r.u
def fixed (r : Sheet) := band r.d ∧ (∀ j, |r.x j|≤2^62) ∧ ranges r.u r.l r.s r.v r.w r.a
def good (r : Sheet) := valid r.x r.d r.a (out r)
def gains (r : Sheet) := EdgePacket.compare r.x r.d (out r) r.u r.s r.v r.w

variable {F I U : Type} [Field F] (φ : ZMod P →+* F)

def rhs (x : Row) (h : Plane) (d : ℤ) : Plane :=
  fun j => 2*(x j : ZMod P)-(d : ZMod P)*h j
def pair (r : I → Sheet) : Pair F I Channel where
  h i j := φ (out (r i) j)
  k i j := φ (pre (r i) j)
  p i j := φ (rhs (r i).x (out (r i)) (r i).d j)
  q i j := φ (rhs (r i).x (pre (r i)) ((r i).d-1) j)
  a i := φ (top (r i).d (r i).s (r i).v)
  b i := φ (bottom (r i).d (r i).s (r i).w)

/--
id: F5372
from: [I0715, I0716, F5353, F5354, F5370, E05131]
keywords: [base to extension, injective image, endpoint discrepancy]

Vanishing of both endpoint discrepancies is equivalent to the
two actual gain checks over the base field.
-/
theorem zero (inj : Function.Injective φ) (r : I → Sheet) (i : I) :
    first (pair φ r) i=0 ∧ last (pair φ r) i=0 ↔ gains (r i) := by
  simp only [first,last,inner,pair,Pi.sub_apply,sub_eq_zero,← map_mul,← map_sum,
    inj.eq_iff]
  rfl

/--
id: F5373
from: [I0715, I0716, F5343, F5367, F5372, E05119, E05131]
keywords: [signed jump, scalar curvature, adjacent divisor, precomputation]

The row curvature equals a sum with ternary left operand. This
identity even holds before establishing a short integer output.
-/
theorem signed (r : I → Sheet) (i : I) :
    bend (pair φ r) i=φ (∑ j, (step ((r i).u j) : ZMod P)*
      (out (r i) j-((r i).d-1 : ZMod P)*(step ((r i).u j) : ZMod P))) := by
  unfold bend inner
  rw [map_sum]
  refine sum_congr rfl ?_
  intro j _
  simp only [Pi.sub_apply,pair,pre,prior,rhs,← map_sub,← map_mul]
  congr 1
  push_cast
  ring

/--
id: F5374
from: [I0714, I0715, I0716, F5355, F5372, E05128]
keywords: [incorrect normalized row, dichotomy, missing representative]

A fixed wrong row forces a bad endpoint or a missing short
representative, independent of all responses.
-/
theorem fault (inj : Function.Injective φ) (r : I → Sheet) (cfg : ∀ i, fixed (r i))
    (bad : ∃ i, ¬good (r i)) :
    (∃ i, first (pair φ r) i≠0 ∨ last (pair φ r) i≠0) ∨
    (∃ i j, ¬ShortRectangle.near 134217726 (out (r i) j)) := by
  by_contra! allOk
  obtain ⟨i,h⟩ := bad
  obtain ⟨hd,s,t⟩ := cfg i
  exact h (EdgePacket.recover _ _ _ _ _ _ _ _ hd s t
    ((zero φ inj r i).mp (allOk.1 i)) (allOk.2 i)).1

variable [Fintype I]
def liftMask (m : U → I → Channel → ℤ) := fun u i j => φ (m u i j : ZMod P)
def exactRead (r : I → Sheet) (m : U → I → Channel → ℤ) :=
  fun u => ∑ i, ∑ j, (m u i j : ZMod P)*out (r i) j

/--
id: F5375
from: [I0504, I0716, F3407, F5369, E05131]
keywords: [lifted mask, actual linear query, source image]

The response discrepancy over the evaluation field has a direct
interpretation as a short integer representation in the base field.
-/
theorem reply (inj : Function.Injective φ) (r : I → Sheet) (m : U → I → Channel → ℤ)
    (offset : U → ZMod P) (y : U → ℤ) (u : U) :
    (JointBlend.read (pair φ r).h (liftMask φ m) u-φ ((y u : ZMod P)+offset u)=0) ↔
      (y u : ZMod P)=exactRead r m u-offset u := by
  rw [sub_eq_zero,eq_sub_iff_add_eq,eq_comm]
  simp only [JointBlend.read,pair,liftMask,← map_mul,← map_sum,inj.eq_iff]
  rfl

end
end Akita.EdgePair
