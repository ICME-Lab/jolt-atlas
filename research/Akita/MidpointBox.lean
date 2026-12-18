import Akita.PackedFeedback
import Akita.CenteredLift

/-! I0704. An arbitrary box, including an infinite product, with
a midpoint law in a residue ring and a short integer image. -/
namespace Akita.MidpointBox
open SharedDivisor (low)

variable {I : Type*} {B d : ℤ} {P : ℕ} {f : (I → ℤ) → ℤ}

def inside (B : ℤ) (x : I → ℤ) := ∀ i, low B (x i)
def corner (B : ℤ) (x : I → ℤ) := ∀ i, x i=0 ∨ x i=B-1

def law (P : ℕ) (B : ℤ) (f : (I → ℤ) → ℤ) :=
  ∀ x y z, inside B x → inside B y → inside B z → (∀ i, 2*y i=x i+z i) →
    ((2*f y : ℤ) : ZMod P)=((f x+f z : ℤ) : ZMod P)

structure short (P : ℕ) (B d : ℤ) (f : (I → ℤ) → ℤ) : Prop where
  safe : ∀ x, inside B x → low d (f x)
  room : 2*(d-1)<P
  step : law P B f

/--
id: F5114
from: [I0514, I0659, I0704, F0058, F4510, E05003, E05005]
keywords: [midpoint, short span, modular equality, integer lift]

The two sums at a midpoint each lie within d−1 of their
common center, independently of the number of digits.
-/
theorem lift (h : short P B d f) (x y z : I → ℤ)
    (a : inside B x) (b : inside B y) (c : inside B z) (t : ∀ i, 2*y i=x i+z i) :
    2*f y=f x+f z := by
  apply CenteredLift.distance _ _ 1 (d-1) (by decide) (h.step x y z a b c t)
  have m := h.safe _ a
  have n := h.safe _ b
  have k := h.safe _ c
  have := h.room
  unfold low at *
  rw [one_mul,one_mul,one_mul,abs_eq_max_neg,abs_eq_max_neg]
  omega

/--
id: F5115
from: [I0514, I0704, F3463, F5114, E05005]
keywords: [extreme value, corner reflection, simultaneous coordinates, midpoint]

Reflect a nearest corner about the extremizer. Both values at
the resulting endpoints must coincide with the extreme.
-/
theorem vertex (h : short P B d f) {t : ℤ} (edge : t=0 ∨ t=d-1)
    (hit : ∃ x, inside B x ∧ f x=t) : ∃ x, corner B x ∧ f x=t := by
  obtain ⟨x,hx,e⟩ := hit
  let z := fun i => if 2*x i≤B-1 then 0 else B-1
  let r := fun i => 2*x i-z i
  have hz : inside B z := by
    intro i
    obtain ⟨l,u⟩ := hx i
    unfold z low
    split <;> omega
  have hr : inside B r := by
    intro i
    obtain ⟨l,u⟩ := hx i
    unfold r z low
    split <;> omega
  have s := lift h z x r hz hx hr (fun i => by unfold r; ring)
  obtain ⟨l,u⟩ := h.safe _ hz
  obtain ⟨a,b⟩ := h.safe _ hr
  exact ⟨z,fun i => by unfold z; split <;> simp,by omega⟩

def path (x y : I → ℤ) (t : ℤ) (i : I) :=
  if x i=y i then x i else if x i=0 then t else x i-t

/--
id: F5116
from: [I0514, I0704, F3463, F5115, E05005]
keywords: [extreme corners, discrete segment, common side length, intermediate points]

Between any two corners there are B−1 equal integer steps
inside the domain, including steps with many moving digits.
-/
theorem segment (hb : 1<B) {x y : I → ℤ} (a : corner B x) (b : corner B y) :
    path x y 0=x ∧ path x y (B-1)=y ∧
    (∀ t, low B t → inside B (path x y t)) ∧
    ∀ t i, 2*path x y (t+1) i=path x y t i+path x y (t+2) i := by
  refine ⟨?_,?_,?_,?_⟩
  · funext i
    unfold path
    split_ifs <;> omega
  · funext i
    have := a i
    have := b i
    unfold path
    split_ifs <;> omega
  · rintro t ⟨l,u⟩ i
    have := a i
    unfold path low
    split_ifs <;> omega
  · intro t i
    unfold path
    split_ifs <;> omega

/--
id: F5117
from: [I0514, I0704, F3463, F5114, F5115, F5116, E05005]
keywords: [diameter, midpoint closure, field read, full independent digits]

The entire image diameter must be divisible by the diameter
of an input alphabet. No linear formula or finiteness of I is used.
-/
theorem span (hb : 1<B) (h : short P B d f)
    (lo : ∃ x, inside B x ∧ f x=0) (hi : ∃ y, inside B y ∧ f y=d-1) :
    B-1 ∣ d-1 := by
  obtain ⟨x,a,s⟩ := vertex h (.inl rfl) lo
  obtain ⟨y,b,t⟩ := vertex h (.inr rfl) hi
  obtain ⟨start,stop,box,mid⟩ := segment hb a b
  let w := f (path x y 1)
  have march (n : ℕ) (hn : (n:ℤ)+1<B) :
      f (path x y n)=n*w ∧ f (path x y (n+1))=(n+1)*w := by
    induction n with
    | zero => simp [start,s,w]
    | succ n ih =>
      push_cast at hn ⊢
      obtain ⟨u,v⟩ := ih (by omega)
      have eq := lift h _ _ _ (box n ⟨by omega,by omega⟩) (box (n+1) ⟨by omega,by omega⟩)
        (box (n+2) ⟨by omega,by omega⟩) (mid n)
      rw [u,v] at eq
      rw [show (n:ℤ)+1+1=n+2 by ring]
      exact ⟨v,by linarith only [eq]⟩
  have e := (march (B-2).toNat (by omega)).2
  rw [show ((B-2).toNat:ℤ)+1=B-1 by omega,stop,t] at e
  exact ⟨w,e⟩

end Akita.MidpointBox
