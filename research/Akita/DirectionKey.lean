import Akita.WeakPairs
import Akita.RadiusLadder
import Akita.FoldedPrefix

/-! I0544. One upper remainder key can also enforce the signed
refinement of a normalized direction. -/
namespace Akita.DirectionKey
open Finset WeakCheckpoint PackedDivision
noncomputable section
variable {n d : ℕ}
local instance : Fact (Nat.Prime P) := ⟨Carrier.prime64⟩

/--
id: F3658
from: [I0544, I0524, I0527, E03821, E03823]
keywords: [type alias, upper remainder, deterministic tags, signed digit]

Spacing types by the size of the refinement alphabet alone would
allow a wrong type to absorb an out-of-range digit.
-/
theorem typeAlias :
    (4:ℤ) + 8 * 1 = -4 + 8 * 2 ∧ ¬(-4 ≤ (4:ℤ) ∧ (4:ℤ) < 4) := by
  decide

/--
id: F3659
from: [I0544, F3544, F3549, E03823]
keywords: [asymmetric radix, exact lift, Akita prime, three discrepancies]

These different radix steps suffice for two short private planes and
a public width difference even after multiplying by a mass-255 word.
-/
theorem separate (u j t : ℤ) (hu : |u| ≤ 1108343775+255*32768)
    (hj : |j| ≤ 1081311+255*128) (ht : |t| ≤ 255*16)
    (p : (P:ℤ) ∣ u + 2147483648*j + 4503599627370496*t) :
    u=0 ∧ j=0 ∧ t=0 := by
  have a := abs_le.mp hu
  have b := abs_le.mp hj
  have c := abs_le.mp ht
  have e := Int.eq_zero_of_dvd_of_natAbs_lt_natAbs p (by unfold P; omega)
  have f : u = 0 := by
    have v : (2147483648:ℤ) ∣ u := ⟨-j-2097152*t, by omega⟩
    exact Int.eq_zero_of_dvd_of_natAbs_lt_natAbs v (by omega)
  have h : j = 0 := by
    have v : (2097152:ℤ) ∣ j := ⟨-t, by omega⟩
    exact Int.eq_zero_of_dvd_of_natAbs_lt_natAbs v (by omega)
  exact ⟨f,h,by omega⟩

def join (u j t : Fin n → ℤ) (i : Fin n) :=
  u i + 2147483648 * j i + 4503599627370496 * t i

private theorem view (a : Fin n → ℤ) :
    WeakDivision.image P a = PackedDivision.read (AdjoinRoot.root (WeakDivision.neg P n)) a := by
  simp [WeakDivision.image, OrbitProjection.side, PackedDivision.read, map_sum, AdjoinRoot.mk_X]

private theorem combine (u j t : Fin n → ℤ) :
    WeakDivision.image P (join u j t) = WeakDivision.image P u +
      2147483648 * WeakDivision.image P j + 4503599627370496 * WeakDivision.image P t := by
  simp only [view, PackedDivision.read, join, Int.cast_add, Int.cast_mul, Int.cast_ofNat,
    add_mul, sum_add_distrib, mul_assoc, mul_sum]

private theorem cancel (g : WeakDivision.block P n) (unit : IsUnit g)
    (v e : Fin n → ℤ) (rel : g * WeakDivision.image P v = WeakDivision.image P e)
    (zero : ∀ i, e i = 0) (i : Fin n) : (v i:F) = 0 := by
  have h : WeakDivision.image P v = 0 := by
    apply unit.mul_right_inj.mp
    rw [rel,mul_zero]
    simp [WeakDivision.image,OrbitProjection.side,zero]
  exact (CharP.intCast_eq_zero_iff F P _).mpr (WeakDivision.decode _ h i)

/--
id: F3660
from: [I0544, F3199, F3236, F3237, F3545, F3547, F3548, F3659, E03823]
keywords: [Akita, common multiplier, three roles, mixed radix, typed interval, weak opening]

Given the same short multiplier on two complete words, the base-field
match fixes both private coordinates and the width at every position.
The sources need no prior small integer representatives.
-/
theorem recover (u j : Fin (size d) → F) (a x y r s t : Fin (size d) → ℤ)
    (ne : a ≠ 0) (ha : ∑ i, |a i| ≤ 255)
    (hx : ∀ i, |x i| ≤ 1108343775) (hy : ∀ i, |y i| ≤ 1081311)
    (hr : ∀ i, |r i| ≤ 32768) (hs : ∀ i, |s i| ≤ 128) (ht : ∀ i, |t i| ≤ 16)
    (rx : WeakDivision.image P a * pack u = WeakDivision.image P x)
    (ry : WeakDivision.image P a * pack j = WeakDivision.image P y)
    (matches' : ∀ i, u i-(r i:F)+2147483648*(j i-(s i:F))+4503599627370496*(t i:F)=0) :
    ∀ i, u i=(r i:F) ∧ j i=(s i:F) ∧ t i=0 := by
  obtain ⟨e, he, re⟩ := WeakPairs.scale u a x r _ _ _ ha hx hr (by decide) rx
  obtain ⟨f, hf, rf⟩ := WeakPairs.scale j a y s _ _ _ ha hy hs (by decide) ry
  have unit := WeakPairs.invert a ne ha
  have src : WeakDivision.image P (join (WeakCheckpoint.repr u-r) (WeakCheckpoint.repr j-s) t)=0 := by
    have test (i) : (join (WeakCheckpoint.repr u-r) (WeakCheckpoint.repr j-s) t i:F)=0 := by
      simpa [join,WeakCheckpoint.repr] using matches' i
    simp [WeakDivision.image,OrbitProjection.side,test]
  rw [combine] at src
  have dst : WeakDivision.image P (join e f (conv a t))=0 := by
    rw [combine,← re,← rf,multiply]
    calc
      _ = WeakDivision.image P a * (WeakDivision.image P (WeakCheckpoint.repr u-r) +
         2147483648 * WeakDivision.image P (WeakCheckpoint.repr j-s) +
         4503599627370496 * WeakDivision.image P t) := by ring
      _ = 0 := by rw [src,mul_zero]
  have v (i) := separate _ _ _ (he i) (hf i) (cost a t 255 16 (by decide) ha ht i)
    (WeakDivision.decode _ dst i)
  intro i
  have h := cancel _ unit _ _ re (fun k => (v k).1) i
  have l := cancel _ unit _ _ rf (fun k => (v k).2.1) i
  have c := cancel _ unit _ _ (multiply P a t).symm (fun k => (v k).2.2) i
  refine ⟨?_,?_,?_⟩
  · simpa [WeakCheckpoint.repr,sub_eq_zero] using h
  · simpa [WeakCheckpoint.repr,sub_eq_zero] using l
  · have div := (CharP.intCast_eq_zero_iff F P _).mp c
    exact Int.eq_zero_of_dvd_of_natAbs_lt_natAbs div (by
      have := abs_le.mp (ht i)
      unfold P
      omega)

/--
id: F3661
from: [I0544, F3659, F3528, E03823]
keywords: [centered filter, public type, deterministic tuple, small representatives]

Separate centered bounds on the two planes suffice at the same key spacing.
-/
theorem filtered (u j r s t : ℤ) (hu : |u| < 2^27) (hj : |j| < 2^20)
    (hr : |r| ≤ 32768) (hs : |s| ≤ 128) (ht : |t| ≤ 16)
    (h : (u:F)-r+2147483648*((j:F)-s)+4503599627370496*t=0) :
    u=r ∧ j=s ∧ t=0 := by
  have eq : ((↑(u-r+2147483648*(j-s)+4503599627370496*t):F))=0 := by
    push_cast
    exact h
  have e := separate (u-r) (j-s) t ((abs_sub _ _).trans (by omega))
    ((abs_sub _ _).trans (by omega)) (by omega) ((CharP.intCast_eq_zero_iff F P _).mp eq)
  exact ⟨sub_eq_zero.mp e.1,sub_eq_zero.mp e.2.1,e.2.2⟩

/--
id: F3662
from: [I0544, F3039, F3512, E03821, E03823]
keywords: [direction refinement, exact nearest, two intervals, integer residual]

The ordinary residual interval and a centered refinement digit enforce
the same full direction and its deterministic coarse rounding.
-/
theorem digits (m c x a r j : ℤ) (hm : 2 ≤ m)
    (hc : RadiusLadder.initial m ≤ c ∧ c ≤ 65536) (hr : 0 < r) :
    let d := RadiusLadder.valueAt m c
    let h := r*a+j
    (RadiusCrossing.rn x d = h ∧ RadiusCrossing.rn h r = a) ↔
      ∃ u, (SharedDivisor.low m u ∧ -r ≤ 2*j ∧ 2*j < r) ∧
        SharedDivisor.low 65536 (x+d/2-d*h-c*u) := by
  dsimp only
  have pre := RadiusLadder.digits m c x (r*a+j) hm hc
  dsimp only at pre
  rw [pre, RadiusCrossing.nearest _ _ _ hr]
  constructor
  · rintro ⟨⟨u,hu,lo⟩,hi⟩
    exact ⟨u,⟨hu,by omega⟩,lo⟩
  · rintro ⟨u,⟨hu,hi⟩,lo⟩
    exact ⟨⟨u,hu,lo⟩,by omega⟩

/--
id: F3663
from: [I0544, F3522, E03822, E03824]
keywords: [variable multiplier, common prefix, normalized state, divisibility]

The previous prefix and update have separate scaled bounds.
Lift their scaled equation before claiming exact divisibility of the result.
-/
theorem lift (w x y n : ℤ) (hw : 0 < w) (hx : |x| ≤ 2^59)
    (hy : |w*y| ≤ 2^59) (hn : |w*n| ≤ 17293822569102704580)
    (h : ((w*n:ℤ):ZMod RoundTie.P) = ((x-w*y:ℤ):ZMod RoundTie.P)) :
    w ∣ x ∧ x / w = y+n := by
  have e := FoldedPrefix.update x (w*y) (w*n) hx hy hn h
  rw [← mul_add] at e
  rw [e]
  exact ⟨dvd_mul_right _ _,Int.mul_ediv_cancel_left _ hw.ne'⟩

/--
id: F3664
from: [I0544, F3513, F3515, E03822]
keywords: [dyadic ladder, predecessor, successor, subunit scale, discrete radius]

Two extra bottom bands meet at a single common endpoint. In the
finer units the immediately following point differs from it by two.
-/
theorem seam : 2*(65536:ℤ) = 131072 ∧ 2*65537-131072 = (2:ℤ) ∧
    2*65537 ≤ (131072:ℤ)*(2*65537-131072) ∧ 16384*(2*65537-131072) < (131072:ℤ) := by
  decide

open LowEnergy DiscreteRadius Residue

/--
id: F3665
from: [I0544, F3039, E03822]
keywords: [dyadic change, nearest, signed tie, divisor]

Rescaling both input and divisor preserves every rounded code, even at ties.
-/
theorem sameCode (x : Row) (w d : ℤ) (hw : 0 < w) (hd : 0 < d) :
    code (fun i => w*x i) (w*d) = code x d := by
  funext i
  apply (RadiusCrossing.nearest _ _ _ (mul_pos hw hd)).mpr
  have q := (RadiusCrossing.nearest (x i) d (code x d i) hd).mp rfl
  constructor
  · linarith only [mul_le_mul_of_nonneg_left q.1 hw.le]
  · linarith only [mul_lt_mul_of_pos_left q.2 hw]

/--
id: F3666
from: [I0544, F3500, F3664, F3665, E03822]
keywords: [discrete radius, exact score, scaling, band join]

The sign at a shared endpoint is independent of which band's
units are used, with the stabilizer changed quadratically.
-/
theorem sameLevel (x : Row) (E R d w : ℤ) (hw : 0 < w) (hd : 0 < d) :
    level (fun i => w*x i) (w^2*E) R (w*d) = w^2*level x E R d := by
  rw [level,level,sameCode x w d hw hd,moments _ _ _ _ _ 0,moments x _ _ _ _ 0]
  have eq : dot (code x d) (error (fun i => w*x i) (code x d) 0) =
      w * dot (code x d) (error x (code x d) 0) := by
    simp only [dot,error,mul_sum]
    exact sum_congr rfl fun i _ => by ring
  rw [eq]
  ring

/--
id: F3667
from: [I0544, F3657, E03816, E03822]
keywords: [bottom band, stabilizer, strict bracket, prefix scale]

With R=32H and a prefix multiplier M of at least 65536H,
the stabilizer alone forces an interior bracket at the bottom.
-/
theorem bottom (H M E : ℤ) (h : 4 ≤ H) (u : 65536*H ≤ M)
    (ε : 4295*M^2 ≤ 4*E) : 65536^2*((32*H)^2+256)<E := by
  have a := pow_le_pow_left₀ (by omega : 0 ≤ 65536*H) u 2
  have b := pow_le_pow_left₀ (by decide : (0:ℤ) ≤ 4) h 2
  linarith only [a,b,ε]

end
end Akita.DirectionKey
