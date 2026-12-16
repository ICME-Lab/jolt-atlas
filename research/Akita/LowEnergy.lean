import Akita.ShortRectangle
import Akita.CubicRead
import Akita.Residue

/-! I0492. Restoring the signed Q10 contracts after a loose filter. -/
namespace Akita.LowEnergy
open Finset Residue
noncomputable section
abbrev K : ℤ := 31473663
abbrev Row := Fin 1024 → ℤ

def join (l h : ℤ) := l+65536*h
def tight (l : ℤ) := -32768 ≤ l ∧ l < 32768
def change (l h : Row) := ∑ i, (131072*h i*l i+4294967296*h i^2)

/--
id: F3338
from: [I0492, F3335, F3337, E03488, E03491]
keywords: [loose integer filter, signed source, sparse high, recomposition]

Keep a signed high bound but allow a noncanonical low representative.
-/
theorem filtered (a : ZMod RoundTie.P) (h : ℤ) (hi : |h|≤127)
    (ok : ShortRectangle.near (4*K) a) :
    ∃ l : ℤ, (l:ZMod RoundTie.P)=a ∧ |l| ≤ 4*K ∧ |join l h| < 2^27 := by
  obtain ⟨l,hl,e⟩ := ok
  refine ⟨l,e,hl,?_⟩
  unfold join
  unfold K at *
  rw [abs_le] at hi hl
  rw [abs_lt]
  omega

/--
id: F3339
from: [I0492, F0672, F3323, F3338, E03494, E03495]
keywords: [energy lift, canonical row, nonnegative residue, coordinate bound]

A small claimed low energy pulls the loose bound down to 20 magnitude
bits with an inclusive upper endpoint.
-/
theorem pull (l : Row) (s : ℤ) (lo : ∀ i, |l i| ≤ 4*K) (hs : 0 ≤ s ∧ s ≤ 2^40)
    (eq : (energy l : ZMod RoundTie.P) = (s : ZMod RoundTie.P)) :
    energy l = s ∧ ∀ i, |l i| ≤ 2^20 := by
  have h := CubicRead.energy l (fun _ => 4*K) (s : ZMod RoundTie.P) lo
    (by norm_num [K,RoundTie.P]) eq.symm
  rw [ZMod.val_intCast,Int.emod_eq_of_lt hs.1 (by unfold RoundTie.P; omega)] at h
  refine ⟨h.symm,?_⟩
  intro i
  have e : l i ^ 2 ≤ energy l :=
    single_le_sum (f:=fun j => l j ^ 2) (fun j _ => sq_nonneg _) (mem_univ i)
  have a : energy l = s := h.symm
  have d : |l i|^2 ≤ (2^20:ℤ)^2 := by rw [sq_abs]; omega
  exact (sq_le_sq₀ (abs_nonneg _) (by decide : (0:ℤ) ≤ 2^20)).mp d

/--
id: F3340
from: [I0492, F0669, F3339, E03494]
keywords: [sparse guard, residual state, 24-bit, extreme high]

Require the true signed low interval only at large high coordinates.
-/
theorem state (l h : ℤ) (lo : |l| ≤ 2^20) (hi : |h| ≤ 127)
    (guard : 112 ≤ |h| → tight l) : |join l h| ≤ 2^23 := by
  unfold join
  unfold tight at guard
  rw [abs_le] at lo hi ⊢
  by_cases h₀ : 112 ≤ |h|
  · have := guard h₀
    omega
  have := abs_lt.mp (not_le.mp h₀)
  omega

/--
id: F3341
from: [I0492, F0670, F0671, F3339, E03494]
keywords: [adjacent state, high difference, sparse endpoints, signed increment]

Mark both ends of a large step. A small step has enough
room for two independently lifted low parts.
-/
theorem delta (l h r k : ℤ) (ll : |l| ≤ 2^20) (lr : |r| ≤ 2^20)
    (hi : |k-h| ≤ 127) (guard : 96 ≤ |k-h| → tight l ∧ tight r) :
    |join r k-join l h| ≤ 8388607 := by
  unfold tight at guard
  unfold join
  rw [abs_le] at ll lr hi ⊢
  by_cases h₀ : 96 ≤ |k-h|
  · have := guard h₀
    omega
  have := abs_lt.mp (not_le.mp h₀)
  omega

/--
id: F3342
from: [I0492, F0673, F3339, F3340, E03494, E03495]
keywords: [sparse linear read, row energy, Q10, common square]

The two field checks can share the same quadratic computation.
Only the high correction adds a linear read at sparse positions.
-/
theorem recover (l h : Row) (s t : ℤ) (lo : ∀ i, |l i| ≤ 4*K)
    (hi : ∀ i, |h i| ≤ 127) (guard : ∀ i, 112 ≤ |h i| → tight (l i))
    (hs : 0 ≤ s ∧ s ≤ 2^56) (ht : 0 ≤ t ∧ t ≤ 2^40)
    (eq : (energy l : ZMod RoundTie.P) = (t : ZMod RoundTie.P))
    (link : ((t+change l h:ℤ) : ZMod RoundTie.P) = (s : ZMod RoundTie.P)) :
    energy (fun i => join (l i) (h i)) = s ∧ ∀ i, |l i| ≤ 2^20 := by
  obtain ⟨e,z⟩ := pull l t lo ht eq
  refine ⟨liftS _ (fun i => state _ _ (z i) (hi i) (guard i)) s hs ?_,z⟩
  have id : energy (fun i => join (l i) (h i)) = energy l + change l h := by
    unfold energy change join
    rw [← sum_add_distrib]
    exact sum_congr rfl fun i _ => by ring
  rw [id,e,link]

/--
id: F3343
from: [I0492, F0674, F3342, E03495]
keywords: [RMSNorm, reciprocal rounding, root bound, signed gain]

The integer root bound gives a tighter cap than a field room test.
-/
theorem scale (x s h q : ℤ) (hx : x^2 ≤ s) (hs : s ≤ 2^56)
    (hp : 0 < h) (root : h^2 ≤ 4*s+4295 ∧ 4*s+4295 < (h+1)^2)
    (hq : q = (2^31+h)/(2*h)) : |x*q| ≤ 5*2^27 := by
  have cap : h ≤ 2^29 := by
    by_contra! bad
    have m := pow_le_pow_left₀ (by norm_num : (0:ℤ) ≤ 2^29+1)
      (show 2^29+1 ≤ h by omega) 2
    omega
  have a := (selfBound x s h q hx hs hp root hq).1
  have hn : 0 < 2*h := by omega
  have hq₀ : 0 ≤ q := by rw [hq]; exact Int.ediv_nonneg (by omega) hn.le
  have hq₁ : q*(2*h) ≤ 2^31+h := (Int.le_ediv_iff_mul_le hn).mp hq.le
  rw [abs_mul,abs_of_nonneg hq₀]
  nlinarith [mul_le_mul_of_nonneg_right a hq₀]

/--
id: F3344
from: [I0492, F0058, F0675, F0676, F3338, F3343, E03495]
keywords: [scaled byte, true rounding, output recovery, loose normalization]

The provisional output bound allows the field equality to lift.
The exact quotient recovers the signed output bound automatically.
-/
theorem normalized (x g q y a v : ℤ) (scaled : |x*q| ≤ 5*2^27) (gain : |g| ≤ 196608)
    (out : |y| < 2^27) (hi : 0 ≤ a ∧ a < 65536) (lo : 0 ≤ v ∧ v < 65536)
    (eq : (virtualByte x g q y a : ZMod RoundTie.P) = (v : ZMod RoundTie.P)) :
    y = raw x g q / 2^24 ∧ a = raw x g q % 2^24 / 256 ∧
      v = 256 * (raw x g q % 256) ∧ |y| ≤ 7864320 := by
  have hg : |x*q*g| ≤ 5*2^27*196608 := by
    rw [abs_mul]
    exact mul_le_mul scaled gain (abs_nonneg _) (by decide)
  rw [abs_le] at hg
  rw [abs_lt] at out
  have bound : |virtualByte x g q y a| ≤ 2^60 := by
    unfold virtualByte raw
    rw [abs_le]
    omega
  have u := Parity.no_wrap bound (by rw [abs_le]; omega) (by decide) eq
  unfold virtualByte raw at u
  unfold raw
  rw [abs_le]
  omega

end
end Akita.LowEnergy
