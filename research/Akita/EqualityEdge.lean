import Akita.CenteredAction

/-! I0680. The i16 capacity boundary is attained with equality
coefficients on a single Boolean variable. -/
namespace Akita.EqualityEdge
open Finset CenteredAction

def point (q : ℤ) (i : Fin 2) := if i = 0 then 1-q else q
def top (m : ℤ) (i : Fin 2) (j : Fin 3) := if i=0 ∧ j=2 then m else 0
def encodes (q : ℤ) (u : Fin 2 → Fin 14 → ℤ) :=
  ∀ i, legal (u i) ∧ BiasRecomposition.read 24 (u i) = point q i
def accepts (m q b : ℤ) :=
  ∃ u, encodes q u ∧ -32768 ≤ response (top m) u 2 + b ∧
    response (top m) u 2 + b ≤ 32767

/--
id: F4704
from: [I0680, F2156, F4699, E04797]
keywords: [unique low digit, centered decomposition, signed endpoints]

If the whole integer is a single legal digit, it must be the
least significant digit of any legal exact representation.
-/
theorem units (u : Fin 14 → ℤ) (x : ℤ) (box : -12 ≤ x ∧ x ≤ 11)
    (hu : legal u) (eq : BiasRecomposition.read 24 u = x) : u 0 = x := by
  have h := hu.1 0
  unfold BiasRecomposition.read at eq
  rw [Fin.sum_univ_succ] at eq
  simp only [Fin.val_zero,pow_zero,one_mul,Fin.val_succ,pow_succ',mul_assoc,← mul_sum] at eq
  omega

/--
id: F4705
from: [I0310, I0680, F2183, F4703, F4704, E04797]
keywords: [Boolean equality mask, one-bit input, forced coefficient, diagonal read]

An equality weight with one Boolean variable can force either
extreme product in position two, whatever the decomposition.
-/
theorem hit (m q : ℤ) (h : -12 ≤ 1-q ∧ 1-q ≤ 11) (u : Fin 2 → Fin 14 → ℤ)
    (eu : encodes q u) : response (top m) u 2 = m*(1-q) := by
  have eq : u 0 0 = 1-q := units _ _ h (eu 0).1 (by simpa [point] using (eu 0).2)
  unfold response DigitAxis.diag
  simp only [Fin.sum_univ_two,Fin.sum_univ_three]
  simp [top,eq]

/--
id: F4706
from: [I0408, I0680, F4663, E04797]
keywords: [rigid endpoint, alternative digit expansion, equal-cost recoding, high place]

No other radix-24 triple of the same or smaller mass can
represent this high-place integer exactly.
-/
theorem rigid (m x y z : ℤ) (box : |x|+|y|+|z| ≤ m)
    (eq : x+24*y+576*z = 576*m) : x=0 ∧ y=0 ∧ z=m := by
  simp only [abs_eq_max_neg] at box
  omega

/--
id: F4707
from: [I0680, F4703, F4705, F4706, E04797]
keywords: [matched limit, i16 overflow, genuine equality inputs, strict improvement]

The uncorrected word already fails at mass 2849. A single
correction works there but no fixed one covers the two points
at mass 2850, even if its recomposition could be arbitrary.
-/
theorem boundary :
    (¬ accepts 2849 13 0) ∧ (∃ b, accepts 2849 13 b ∧ accepts 2849 (-10) b) ∧
      ¬∃ b, accepts 2850 13 b ∧ accepts 2850 (-10) b := by
  refine ⟨?_,?_,?_⟩
  · rintro ⟨u,eu,low,_⟩
    rw [hit 2849 13 (by decide) u eu] at low
    omega
  · obtain ⟨b,ok⟩ := action (top 2849) (by
      simp only [masses,Fin.sum_univ_three,Fin.sum_univ_two,top]
      decide)
    have works (q : ℤ) (h : q=13 ∨ q= -10) : accepts 2849 q (b 2) := by
      have box (i : Fin 2) : |point q i| ≤ (2^64-60)/2 := by
        rcases h with rfl|rfl <;> fin_cases i <;> decide
      obtain ⟨u,eu,safe,_⟩ := ok _ box
      exact ⟨u,eu,safe 2⟩
    exact ⟨b 2,works _ (.inl rfl),works _ (.inr rfl)⟩
  · rintro ⟨b,⟨u,eu,low,_⟩,⟨v,ev,_,high⟩⟩
    rw [hit 2850 13 (by decide) u eu] at low
    rw [hit 2850 (-10) (by decide) v ev] at high
    omega

end Akita.EqualityEdge
