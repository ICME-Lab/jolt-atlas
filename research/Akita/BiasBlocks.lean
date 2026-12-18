import Akita.BiasTemplates

/-! I0680. Combining edge intervals with the certified middle digits. -/
namespace Akita.BiasBlocks
open Finset BiasTemplates

def block (P : ℕ → ℤ → Prop) (s n : ℕ) (value : ℤ) :=
  ∃ b : Fin n → ℤ, (∀ i, P (s+i.val) (b i)) ∧ BiasRecomposition.read 24 b = value
def wins (P : ℕ → ℤ → Prop) :=
  ∃ z, block P 0 16 z ∧ prime ∣ z

/--
id: F4689
from: [I0680, F2733, F4683, E04791]
keywords: [radix concatenation, digit window, contiguous block]

Join two consecutive blocks with independent coefficient tests.
-/
theorem join (P : ℕ → ℤ → Prop) (s m n : ℕ) (x y : ℤ)
    (hx : block P s m x) (hy : block P (s+m) n y) :
    block P s (m+n) (x+24^m*y) := by
  obtain ⟨a,ha,rfl⟩ := hx
  obtain ⟨b,hb,rfl⟩ := hy
  refine ⟨Fin.append a b,?_,?_⟩
  · intro i
    cases i using Fin.addCases with
    | left j => simpa using ha j
    | right j => simpa [add_assoc] using hb j
  · simp [BiasRecomposition.read,Fin.sum_univ_add,Fin.append_left,Fin.append_right,
      pow_add,mul_assoc,mul_sum]

/--
id: F4690
from: [I0680, F4689, E04791]
keywords: [one place, edge coefficient, direct digit]

An allowed single digit is a block of length one.
-/
theorem single (P : ℕ → ℤ → Prop) (s : ℕ) (x : ℤ) (h : P s x) : block P s 1 x := by
  refine ⟨fun _ => x,fun i => ?_,by simp [BiasRecomposition.read]⟩
  fin_cases i
  simpa using h

/--
id: F4691
from: [I0680, F4673, E04791]
keywords: [repeated bias, geometric sum, place values, digit block]

The value of a constant block is its digit times the geometric sum.
-/
theorem repeated (n : ℕ) (a : ℤ) :
    (∑ i : Fin n, (24:ℤ)^i.val*a) = a*MassAxes.span 24 n := by
  induction n with
  | zero => simp [MassAxes.span]
  | succ n ih =>
    simp only [Fin.sum_univ_succ,Fin.val_zero,pow_zero,one_mul,
      Fin.val_succ,pow_succ',mul_assoc,← mul_sum,ih,MassAxes.span]
    ring

set_option maxHeartbeats 600000 in
/--
id: F4692
from: [I0680, F4684, F4689, F4691, E04794]
keywords: [static correction, central thirteen places, low adjustment, high adjustment]

A numerical profile suffices whenever the chosen edges can absorb
the two adjustments and the middle can use nine consecutive digits.
-/
theorem bridge (P : ℕ → ℤ → Prop) (s n : ℕ) (a X Y : ℤ) (size : s+13+n=16)
    (h : profile s X Y a)
    (low : ∀ v, |v| ≤ X → block P 0 s (v + a*MassAxes.span 24 s))
    (middle : ∀ i : Fin 13, ∀ z, a ≤ z → z ≤ a+8 → P (s+i.val) z)
    (high : ∀ t, |t| ≤ Y → block P (s+13) n t) : wins P := by
  obtain ⟨v,t,d,hv,ht,hd,dvd⟩ := h
  have mid : block P s 13 (a*MassAxes.span 24 13 + BiasRecomposition.read 24 d) := by
    refine ⟨fun i => a+d i,fun i => middle i _ ?_ ?_,?_⟩
    · have r := hd i
      dsimp only
      omega
    · have r := hd i
      dsimp only
      omega
    simp only [BiasRecomposition.read,mul_add,sum_add_distrib,repeated]
  have mid' : block P (0+s) 13 (a*MassAxes.span 24 13 + BiasRecomposition.read 24 d) := by
    simpa using mid
  have c := join _ _ _ _ _ _ (low v hv) mid'
  have end' : block P (0+(s+13)) n t := by simpa using high t ht
  have b := join _ _ _ _ _ _ c end'
  rw [size] at b
  have g : geom s = MassAxes.span 24 s + 24^s*MassAxes.span 24 13 := by
    have le : s ≤ 3 := by omega
    interval_cases s <;> decide
  refine ⟨_,b,?_⟩
  rw [g] at dvd
  obtain ⟨k,eq⟩ := dvd
  refine ⟨k,?_⟩
  linear_combination eq

/--
id: F4693
from: [I0680, F2733, F4689, E04791, E04794]
keywords: [interval addition, contiguous digit window, truncated edge, carries]

Consecutive intervals produced by shifting a low digit box by
24 overlap or touch exactly when its width is at least 23.
Here the width lower bound is a sufficient hypothesis.
-/
theorem pair (L U A B z : ℤ) (size : L+23 ≤ U) (ab : A ≤ B)
    (left : L+24*A ≤ z) (right : z ≤ U+24*B) :
    ∃ v t : ℤ, (L ≤ v ∧ v ≤ U) ∧ (A ≤ t ∧ t ≤ B) ∧ v+24*t=z := by
  let t := min B ((z-L)/24)
  refine ⟨z-24*t,t,?_⟩
  unfold t
  omega

/--
id: F4694
from: [I0680, F4689, F4690, F4693, E04791, E04794]
keywords: [two terminal places, composable window, interval radius, block extension]

One more low digit containing a known point window expands the
symmetric capacity of a terminal block.
-/
theorem prepend (P : ℕ → ℤ → Prop) (s n : ℕ) (L U T : ℤ)
    (cover : ∀ z, L ≤ z → z ≤ U → P s z)
    (room : L+23 ≤ U) (al : L ≤ 1429) (au : -1429 ≤ U) (tn : 0 ≤ T)
    (tail : ∀ z, |z| ≤ T → block P (s+1) n z) :
    ∀ z, |z| ≤ 24*T-1429 → block P s (1+n) z := by
  intro z hz
  rw [abs_le] at hz
  obtain ⟨v,t,hv,ht,eq⟩ := pair L U (-T) T z room (by omega) (by omega) (by omega)
  rw [← eq]
  exact join P s 1 n v t (single _ _ _ (cover v hv.1 hv.2)) (tail t (abs_le.mpr ht))

end Akita.BiasBlocks
