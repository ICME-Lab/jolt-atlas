import Akita.GuardedPair
import Akita.Residue

/-! I0489. A field-native state update with a shortened last interval. -/
namespace Akita.ModularRound
open SharedDivisor GuardedPair

def width (b d e x : ℤ) := if x = b-1 then d-e else d

def pack (b d x r : ℤ) := r + d*(x+b)

def offset (b d s a : ℤ) := a + d*(s+b) + d/2

/--
id: F3327
from: [I0489, F3278, E03475, E03479]
keywords: [canonical residue, modular rounding, shortened interval, signed output]

The signed digit and the last-interval remainder describe precisely
the canonical interval. The remainder is already below d.
-/
theorem window (b d e x r : ℤ) (hd : 0 < d) (he : low d e) (hr : low d r) :
    low (d*(b+b)-e) (pack b d x r) ↔
      low (b+b) (x+b) ∧ low (width b d e x) r := by
  unfold low pack width at *
  by_cases h : x = b-1
  · rw [if_pos h]
    have u := show d*(x+b) = d*(b+b)-d by rw [h]; ring
    constructor
    · intro h₁
      have l : 0 ≤ x+b := by
        by_contra! hn
        have t := mul_le_mul_of_nonneg_left (show x+b ≤ -1 by omega) hd.le
        rw [mul_neg_one] at t
        omega
      omega
    · intro h₁
      have t := mul_nonneg hd.le h₁.1.1
      omega
  rw [if_neg h]
  constructor
  · intro h₁
    refine ⟨⟨?_,?_⟩,hr⟩
    · by_contra! hn
      have t := mul_le_mul_of_nonneg_left (show x+b ≤ -1 by omega) hd.le
      rw [mul_neg_one] at t
      omega
    · by_contra! hn
      have t := mul_le_mul_of_nonneg_left hn hd.le
      omega
  · rintro ⟨⟨hx,hz⟩,_⟩
    have t := mul_nonneg hd.le hx
    have u := mul_le_mul_of_nonneg_left (show x+b ≤ b+b-2 by omega) hd.le
    rw [mul_sub,mul_two] at u
    omega

/--
id: F3328
from: [I0489, F3327, E03475]
keywords: [field-native state, centered quotient, negative ties, Euclidean division]

A field equation and two bounded digits are equivalent to evaluating
the declared deterministic function. The input integer is unbounded.
-/
theorem decode {P : ℕ} [NeZero P] (b d e a x r : ℤ)
    (hd : 0 < d) (he : low d e) (geom : (P:ℤ) = d*(b+b)-e) :
    (low (b+b) (x+b) ∧ low (width b d e x) r ∧
      (a : ZMod P) = (pack b d x r : ℤ)) ↔
      (x = (a%P)/d-b ∧ r = (a%P)%d) := by
  have hp : 0 < (P:ℤ) := by exact_mod_cast (NeZero.pos P)
  constructor
  · rintro ⟨hx,hr,eq⟩
    have h : low d r := by
      unfold width low at hr
      unfold low at he ⊢
      split at hr <;> omega
    have v := (window b d e x r hd he h).mpr ⟨hx,hr⟩
    rw [← geom] at v
    have u := congrArg (fun z : ZMod P => (z.val : ℤ)) eq
    dsimp only at u
    rw [ZMod.val_intCast,ZMod.val_intCast,Int.emod_eq_of_lt v.1 v.2] at u
    rw [u]
    unfold pack
    rw [Int.add_mul_ediv_left _ _ hd.ne',Int.ediv_eq_zero_of_lt h.1 h.2,
        Int.add_mul_emod_self_left,Int.emod_eq_of_lt h.1 h.2]
    omega
  · rintro ⟨hx,hr⟩
    have v : pack b d x r = a%P := by
      rw [pack,hx,hr,sub_add_cancel]
      exact Int.emod_add_mul_ediv _ _
    have h : low d r := hr.symm ▸ ⟨Int.emod_nonneg _ hd.ne',Int.emod_lt_of_pos _ hd⟩
    have w := (window b d e x r hd he h).mp (by
      rw [v,← geom]
      exact ⟨Int.emod_nonneg _ hp.ne',Int.emod_lt_of_pos _ hp⟩)
    refine ⟨w.1,w.2,?_⟩
    rw [v]
    apply ZMod.val_injective
    apply Int.ofNat_inj.mp
    rw [ZMod.val_intCast,ZMod.val_intCast,Int.emod_emod]

/--
id: F3329
from: [I0489, F3328, E03476]
keywords: [residual addition, fixed point, ties upward, partial final bin]

Inside the half-open input window the field rule is ordinary rounded
residual addition. The top output has a shorter preimage.
-/
theorem usual (P b d s a : ℤ) (hd : 0 < d)
    (win : low P (offset b d s a)) :
    (offset b d s a % P)/d-b = s+(a+d/2)/d := by
  rw [Int.emod_eq_of_lt win.1 win.2,
    show offset b d s a = a+d/2+d*(s+b) by unfold offset; ring,
    Int.add_mul_ediv_left _ _ hd.ne']
  omega

/--
id: F3330
from: [I0489, F0669, F0672, F3223, E03478]
keywords: [signed split, residual state, high exception, energy, RMSNorm]

Only the two exceptional high parts require a half-alphabet. The
positive endpoint is then recognizable by its public high and low.
-/
theorem signed (l h : ℤ) (hl : low 65536 l) :
    (low (2^23+2^23) (Residue.value l h+2^23) ↔
      |h| ≤ 128 ∧ (h = -128 → 32768 ≤ l) ∧ (h = 128 → l < 32768)) ∧
    (Residue.value l h = 2^23-1 ↔ h = 128 ∧ l = 32767) ∧
    (128*65437*65536*128*196608:ℤ)^2 < 2^128 := by
  unfold low Residue.value at *
  rw [abs_le]
  norm_num
  omega

/--
id: F3331
from: [I0489, F3278, F3279, F3280, F3327, E03478, E03479]
keywords: [guarded pair, modular rounding, shared residual, top guard]

At the last output only the marked offset changes. The stride
and the three private digits are the same for every gap up to 255.
-/
theorem planAt (e x : ℤ) (he : 0 ≤ e ∧ e ≤ 255) :
    plan 65536 256 16777215 (if x = 2^23-1 then 65535-e else 65535)
      (width (2^23) (2^40) e x) := by
  unfold width plan
  split <;> omega

/--
id: F3332
from: [I0489, F3278, F3279, F3331, E03479]
keywords: [unmarked pair, full coverage, endpoint gap, range alphabet]

Every ordinary representation is valid and the marked branch
covers the entire required interval in either low-word order.
-/
theorem covered (x y z h u v r : ℤ) (hy : low 65536 y)
    (hz : low 65536 z) (hh : low 65536 h)
    (hu : 0 < u) (uv : u*v=65536*256) :
    low (width (2^23) (2^40) 59 x) (y+256*z+16777215*h) ∧
    (low (width (2^23) (2^40) 59 x) r ↔
      ∃ k s a, low 65536 k ∧ low 2 s ∧ low v a ∧
        low u (r-16777215*k-(if x=2^23-1 then 65535-59 else 65535)*s-u*a)) := by
  have p := planAt 59 x (by decide)
  exact ⟨ordinary p hy hz hh,edge p hu uv r⟩

end Akita.ModularRound
