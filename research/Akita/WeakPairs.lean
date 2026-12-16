import Akita.WeakTags

/-! I0527. One base-field leaf for several early coordinates.
Each position of each complete physical word needs its own match. -/
namespace Akita.WeakPairs
open Finset WeakCheckpoint PackedDivision
noncomputable section
variable {n m d : ℕ}
local instance : Fact (Nat.Prime P) := ⟨Carrier.prime64⟩

def mix (K : ℤ) (a : Fin m → Fin n → ℤ) (i : Fin n) : ℤ :=
  ∑ j, K^j.val * a j i

/--
id: F3544
from: [I0527, E03705]
keywords: [radix, bounded discrepancy, signed digits, no carry]

Signed discrepancies strictly smaller than the radix can only
represent zero when every digit vanishes.
-/
theorem vanish (K : ℤ) (hk : 0 < K) (a : Fin m → ℤ)
    (ha : ∀ j, |a j| < K) (zero : ∑ j, K^j.val * a j = 0) : ∀ j, a j = 0 := by
  induction m with
  | zero => intro j; exact Fin.elim0 j
  | succ m ih =>
    rw [Fin.sum_univ_succ] at zero
    simp only [Fin.val_zero, pow_zero, one_mul, Fin.val_succ, pow_succ',
      mul_assoc, ←mul_sum] at zero
    have div : K ∣ a 0 := by
      rw [eq_neg_of_add_eq_zero_left zero]
      exact dvd_neg.mpr (dvd_mul_right _ _)
    have h := ha 0
    have z := abs_eq_zero.mp (Int.eq_zero_of_dvd_of_nonneg_of_lt
      (abs_nonneg _) h ((dvd_abs _ _).mpr div))
    rw [z,zero_add] at zero
    intro j
    exact Fin.cases z (ih (fun i => a i.succ) (fun i => ha i.succ)
      ((mul_eq_zero.mp zero).resolve_left hk.ne')) j

private theorem view (a : Fin n → ℤ) :
    WeakDivision.image P a = PackedDivision.read (AdjoinRoot.root (WeakDivision.neg P n)) a := by
  simp [WeakDivision.image, OrbitProjection.side, PackedDivision.read, map_sum, AdjoinRoot.mk_X]

private theorem subImage (a b : Fin n → ℤ) :
    WeakDivision.image P (a-b) = WeakDivision.image P a - WeakDivision.image P b := by
  simp only [view,PackedDivision.read,Pi.sub_apply,Int.cast_sub,sub_mul,sum_sub_distrib]

private theorem mixed (K : ℤ) (a : Fin m → Fin n → ℤ) :
    WeakDivision.image P (mix K a) =
      ∑ j, (K:WeakDivision.block P n)^j.val * WeakDivision.image P (a j) := by
  simp only [view, PackedDivision.read, mix, Int.cast_sum, Int.cast_mul, Int.cast_pow, sum_mul,
    mul_assoc, mul_sum]
  exact sum_comm

def Scaled (g : WeakDivision.block P n) (v : Fin n → F) (r : Fin n → ℤ) (B : ℤ) : Prop :=
  ∃ e : Fin n → ℤ, (∀ i, |e i| ≤ B) ∧
    g * WeakDivision.image P (WeakCheckpoint.repr v - r) = WeakDivision.image P e

/--
id: F3545
from: [I0527, F3236, F3237, E03704]
keywords: [Akita, weak product, discrepancy bound, negacyclic convolution]

Obtain a small multiplied discrepancy from the weak certificate
and a matched table coordinate. The field source can be arbitrary.
-/
theorem scale [NeZero n] (v : Fin n → F) (a z r : Fin n → ℤ) (L Z R : ℤ)
    (ha : ∑ i, |a i| ≤ L) (hz : ∀ i, |z i| ≤ Z)
    (hr : ∀ i, |r i| ≤ R) (pos : 0 ≤ R)
    (root : WeakDivision.image P a * pack v = WeakDivision.image P z) :
    Scaled (WeakDivision.image P a) v r (Z + L*R) := by
  refine ⟨z-conv a r, fun i => ?_, ?_⟩
  · exact (abs_sub _ _).trans (add_le_add (hz i) (cost a r L R pos ha hr i))
  · rw [subImage,subImage,mul_sub, multiply, ←root]
    rfl

/--
id: F3546
from: [I0527, F3236, F3237, F3545, E03705]
keywords: [independent challenges, cross multiplication, weak opening, signed digits]

A second short convolution aligns two independently multiplied discrepancies.
-/
theorem rescale [NeZero n] (g : WeakDivision.block P n) (a r : Fin n → ℤ)
    (v : Fin n → F) (L B : ℤ) (ha : ∑ i, |a i| ≤ L) (pos : 0 ≤ B)
    (h : Scaled g v r B) : Scaled (WeakDivision.image P a*g) v r (L*B) := by
  obtain ⟨e, he, eq⟩ := h
  exact ⟨conv a e, cost a e L B pos ha he, by rw [mul_assoc, eq, multiply]⟩

/--
id: F3547
from: [I0527, F0049, F3239, E03704]
keywords: [Akita prime, short multiplier, cyclotomic unit]

A weak multiplier of mass at most 255 is a unit on each nontrivial
power-of-two carrier of dimension at least four.
-/
theorem invert (a : Fin (size d) → ℤ) (ne : a ≠ 0) (ha : ∑ i, |a i| ≤ 255) :
    IsUnit (WeakDivision.image P a) := by
  have hn : ¬P ∣ (2:ℕ)^(d+3) := fun h =>
    (by decide : ¬P ∣ (2:ℕ)) (Carrier.prime64.dvd_of_dvd_pow h)
  exact PackedDivision.unit (q:=P) d a 255 ⟨2305843009213693944,by decide⟩ hn
    2296021864060584341 (by decide) ne ha (by decide)

/--
id: F3548
from: [I0527, F0049, F3199, F3544, F3545, F3546, F3547, E03704, E03705]
keywords: [tuple compression, weak opening, Akita, base prime, radix, product leaf]

Every matched coordinate is recovered separately after lifting the
common multiplied discrepancy and canceling the unit in the base ring.
-/
theorem recover (K B : ℤ) (hk : 0 < K) (small : B < K)
    (room : ∑ j : Fin m, K^j.val * B < (P:ℤ))
    (g : WeakDivision.block P n) (unit : IsUnit g)
    (v : Fin m → Fin n → F) (r : Fin m → Fin n → ℤ)
    (h : ∀ j, Scaled g (v j) (r j) B)
    (eq : ∀ i, ∑ j, (K:F)^j.val * (v j i - (r j i:F)) = 0) :
    ∀ j i, v j i = (r j i:F) := by
  choose e he rel using h
  have src : WeakDivision.image P (mix K (fun j => WeakCheckpoint.repr (v j) - r j)) = 0 := by
    have t (i) : (mix K (fun j => WeakCheckpoint.repr (v j) - r j) i:F) = 0 := by
      simpa [mix,WeakCheckpoint.repr] using eq i
    simp [WeakDivision.image,OrbitProjection.side,t]
  have total : WeakDivision.image P (mix K e) = 0 := by
    rw [mixed,←mul_zero g,←src,mixed,mul_sum]
    exact sum_congr rfl fun j _ => by rw [mul_left_comm g, rel]
  have allzero (j : Fin m) : e j = 0 := by
    funext i
    have bound : |mix K e i| < (P:ℤ) := by
      apply lt_of_le_of_lt _ room
      apply (abs_sum_le_sum_abs _ _).trans
      refine sum_le_sum fun t _ => ?_
      rw [abs_mul,abs_of_nonneg (pow_nonneg hk.le _)]
      exact mul_le_mul_of_nonneg_left (he t i) (pow_nonneg hk.le _)
    have z := abs_eq_zero.mp (Int.eq_zero_of_dvd_of_nonneg_of_lt (abs_nonneg _)
      bound ((dvd_abs _ _).mpr (WeakDivision.decode _ total i)))
    exact vanish K hk (fun t => e t i) (fun t => (he t i).trans_lt small) z j
  intro j i
  have zero : WeakDivision.image P (WeakCheckpoint.repr (v j) - r j) = 0 := by
    apply unit.mul_right_inj.mp
    rw [rel, allzero, mul_zero]
    simp [WeakDivision.image,OrbitProjection.side]
  have div := (CharP.intCast_eq_zero_iff F P _).mpr (WeakDivision.decode _ zero i)
  simpa [WeakCheckpoint.repr,sub_eq_zero] using div

/--
id: F3549
from: [I0527, F3548, E03704, E03705]
keywords: [radix, two bytes, three digits, four digits, no wrap, Akita]

Four sufficient uniform prices for the general recovery theorem.
-/
theorem prices :
    let ok := fun (m : ℕ) (K B : ℤ) => B < K ∧ ∑ j : Fin m, K^j.val * B < (P:ℤ)
    ok 2 4294967296 (1108343775 + 255*32768) ∧
    ok 2 4294967296 (102*(262143 + 102*128)) ∧
    ok 3 1048576 (262143 + 255*128) ∧
    ok 4 65536 (32767 + 255*128) := by
  norm_num [Fin.sum_univ_succ,P]

end
end Akita.WeakPairs
