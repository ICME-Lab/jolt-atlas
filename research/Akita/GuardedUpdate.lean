import Akita.EnergyGuard
import Akita.ValueDirection

/-! I0508. Lift a virtual output through two independently bounded states. -/
namespace Akita.GuardedUpdate
open Finset EnergyGuard LowEnergy Residue

/--
id: F3426
from: [I0508, F3197, F3277, F3414, E03584]
keywords: [integer quotient, arbitrary denominator, residual step, local lift, rounding remainder]

Only the step magnitude matters after an independent state check.
-/
theorem rounded {P : ℕ} (q : ℕ) (n r z B L : ℤ) (hq : 0 < q)
    (hn : |n| ≤ B) (hr : 0 ≤ r ∧ r < q) (hz : |z| ≤ L)
    (room : B+(q:ℤ)/2+(q:ℤ)*L < P)
    (eqn : ((n+(q:ℤ)/2-r : ℤ):ZMod P) = (q:ZMod P) * (z:ZMod P)) :
    z = (n+(q:ℤ)/2)/(q:ℤ) := by
  have h := WeakDivision.integer q _ _ _ _ hz
    (by rw [abs_le] at hn ⊢; omega) room eqn
  have t : n+(q:ℤ)/2 = r + (q:ℤ)*z := by omega
  rw [t,Int.add_mul_ediv_left _ _ (by omega),Int.ediv_eq_zero_of_lt hr.1 hr.2,zero_add]

/--
id: F3427
from: [I0508, F3338, F3410, F3414, F3426, E03584]
keywords: [adjacent row, sparse endpoint, modular energy, virtual output, noncanonical split]

Two preliminary signed bounds and the original energies suffice for
a whole checked update, including unmarked coordinates.
-/
theorem applyRow (x y h g n r B : Row) (a : Finset (Fin 1024)) (s t k l : ℤ)
    (q : ℕ) (hq : 0 < q)
    (lx : ∀ i, |x i| < 2^27) (ly : ∀ i, |y i| < 2^27)
    (hs : 0 ≤ s ∧ s ≤ 2^56) (ht : 0 ≤ t ∧ t ≤ 2^56)
    (ex : (energy x : ZMod RoundTie.P) = (s : ZMod RoundTie.P))
    (ey : (energy y : ZMod RoundTie.P) = (t : ZMod RoundTie.P))
    (hx : ∀ i ∈ a, tight (x i-65536*h i)) (hy : ∀ i ∈ a, tight (y i-65536*g i))
    (hi : ∀ i, |h i|≤127) (gi : ∀ i, |g i|≤127) (chg : ∀ i, |g i-h i|≤127)
    (budget : a=univ ∨ covered a h s k ∧ covered a g t l ∧ k+l≤8388607)
    (hn : ∀ i, |n i| ≤ B i) (hr : ∀ i, 0 ≤ r i ∧ r i < q)
    (room : ∀ i, B i+(q:ℤ)/2+(q:ℤ)*8388607 < RoundTie.P)
    (eqn : ∀ i, ((n i+(q:ℤ)/2-r i : ℤ):ZMod RoundTie.P) =
        (q:ZMod RoundTie.P) * ((y i-x i:ℤ):ZMod RoundTie.P))
    (j : Fin 1024) :
    |x j| ≤ 2^23 ∧ |y j| ≤ 2^23 ∧ y j-x j = (n j+(q:ℤ)/2)/(q:ℤ) := by
  have e := edge x y h g a s t k l (EnergyGuard.lift x s lx hs ex)
    (EnergyGuard.lift y t ly ht ey) hx hy hi gi chg budget j
  exact ⟨e.1,e.2.1,rounded q _ _ _ _ _ hq (hn j) (hr j) e.2.2 (room j) (eqn j)⟩

/--
id: F3428
from: [I0508, F3275, F3426, O0195, O0215, E03584]
keywords: [Q12, virtual V/O, worst registered direction, signed margin]

A conditional calculation for the two measured mass schedules.
-/
theorem margin (B : ℤ) (hb : B ≤ 7043664809836937216) :
    2179707776773652421 ≤ (RoundTie.P:ℤ)-B-2^40/2-2^40*8388607 := by
  unfold RoundTie.P
  omega

/--
id: F3429
from: [I0508, F3338, F3392, F3426, E03586, E03587]
keywords: [adaptive divisor, normalized output, loose bound, common filter]

If the true scaled numerator is bounded by q times a fixed cap,
the loose response bound already suffices for Y at these denominators.
-/
theorem loose (q : ℕ) (n r y : ℤ) (hq : 0 < q) (sq : q ≤ 2^24)
    (hn : |n| ≤ (q:ℤ)*6291504) (hr : 0 ≤ r ∧ r < q) (hy : |y| < 2^27)
    (eqn : ((n+(q:ℤ)/2-r : ℤ):ZMod RoundTie.P) =
        (q:ZMod RoundTie.P) * (y:ZMod RoundTie.P)) :
    y = (n+(q:ℤ)/2)/(q:ℤ) := by
  exact rounded q n r y _ (2^27-1) hq hn hr (by omega)
    (by unfold RoundTie.P; omega) eqn

end Akita.GuardedUpdate
