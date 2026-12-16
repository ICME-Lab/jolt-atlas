import Akita.LaneGram
import Akita.GuardedUpdate
import Akita.RadiusDigits
import Akita.QuadraticState

/-! I0520. One common quadratic query for all row moments, exact wide
energy, and lifting a change without assuming an initial skip bound. -/
namespace Akita.WideGram
open Finset Fold QuadraticState Residue LowEnergy
variable {K J A C : Type*} [Fintype K] [Fintype J] [Fintype A]

def mixRow {R : Type*} [CommRing R] (x : K → A → R) (b : K → R) (c : A) :=
  ∑ i, b i*x i c
def gram {R : Type*} [CommRing R] (x : K → A → R) (i j : K) := ∑ c, x i c*x j c
def query {R : Type*} [CommRing R] (G : K → K → R) (b : K → R) :=
  ∑ i, ∑ j, b i*b j*G i j

/--
id: F3490
from: [I0520, F2504, F3481, E03660]
keywords: [wide Gram, integer energy, rank one, square sum, mixed channel]

The same identity applies over the small field during the proof and
over unbounded integers after the reported entries have been lifted.
-/
theorem square {R : Type*} [CommRing R] (x : K → A → R) (b : K → R) :
    query (gram x) b = ∑ c, (mixRow x b c)^2 := by
  simp only [query,gram,mixRow,sq,mul_sum,sum_mul]
  rw [sum_comm (γ := A)]
  apply sum_congr rfl
  intro i _
  rw [sum_comm]
  exact sum_congr rfl fun j _ => sum_congr rfl fun c _ => by ring

section Counting
variable {R : Type*} [CommRing R] [DecidableEq K] [Fintype C]
def panel (G : K → K → R) (i : K) : Panel R K :=
  (G i, fun j => if i=j then 1 else 0)

private theorem entry (G : K → K → R) (i j : K) :
    dotForm R K (panel G i) (panel G j) = G i j := by
  change (∑ k, G i k * (if j=k then 1 else 0)) = _
  simp [mul_ite]

/--
id: F3491
from: [I0520, F2504, F2509, E03665]
keywords: [dot form, indicator panel, quadratic response, matrix verification]

A reported matrix admits the same response calculation even without
a known square root or a promise of positive semidefiniteness.
-/
theorem represented (G : K → K → R) (b : K → R) :
    value (dotForm R K) (panel G) b = query G b := by
  unfold QuadraticState.value response query
  simp only [map_sum, map_smul, LinearMap.sum_apply, LinearMap.smul_apply,
    smul_eq_mul, mul_sum, entry, mul_assoc]
  rw [sum_comm]
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => mul_left_comm ..

/--
id: F3492
from: [I0520, F2508, F3491, E03665]
keywords: [rank one challenge, symmetric entries, quadratic collision, odd characteristic]

Two different symmetric matrices can agree on at most two alphabet
units. A challenge uses one direction for both axes.
-/
theorem detect (a : C → R) (units : ∀ u v, u ≠ v → IsUnit (a u-a v))
    (two : IsUnit (2 : R)) (G H : K → K → R)
    (g : ∀ i j, G i j = G j i) (h : ∀ i j, H i j = H j i) (ne : G ≠ H)
    (ok : Finset (K → C)) (eq : ∀ t ∈ ok, query G (a ∘ t) = query H (a ∘ t)) :
    ok.card*Fintype.card C ≤ 2*Fintype.card (K → C) := by
  by_contra! many
  apply ne
  funext i j
  have e := (recover a units (dotForm R K) (panel G) (panel H) ok many
    (fun t ht => by rw [represented,represented,eq t ht]) i).2
  have r := congrFun e j
  rw [row,row,entry,entry,entry,entry,g j i,h j i,← two_mul,← two_mul] at r
  exact two.mul_left_cancel r

variable [DecidableEq J]
def queries (G : J → K → K → R) (b : K → R) (j : J) := query (G j) b

/--
id: F3493
from: [I0520, F0010, F3492, E03665]
keywords: [row batch, joint collision, Gram test, common direction, arbitrary accepted set]

One more independent response over rows suffices. Count all pairs of
challenges, including those where an earlier check would reject.
-/
theorem batch (a : C → R) (units : ∀ u v, u ≠ v → IsUnit (a u-a v))
    (two : IsUnit (2 : R)) (G H : J → K → K → R)
    (g : ∀ l i j, G l i j = G l j i) (h : ∀ l i j, H l i j = H l j i)
    (ne : G ≠ H) (ok : (K → C) → Finset (J → C))
    (eq : ∀ t u, u ∈ ok t →
      response (a ∘ u) (queries G (a ∘ t)) = response (a ∘ u) (queries H (a ∘ t))) :
    (∑ t, (ok t).card)*Fintype.card C ≤
      3*Fintype.card (K → C)*Fintype.card (J → C) := by
  classical
  obtain ⟨l,hl⟩ := Function.ne_iff.mp ne
  let bad := univ.filter fun t : K → C => queries G (a ∘ t) = queries H (a ∘ t)
  have d := detect a units two (G l) (H l) (g l) (h l) hl bad
    (fun _ ht => congrFun (mem_filter.mp ht).2 l)
  let n := Fintype.card (J → C)
  let q := Fintype.card C
  have step (t : K → C) :
      (ok t).card*q ≤ n + (if t ∈ bad then q*n else 0) := by
    split_ifs with ht
    · rw [mul_comm q n]
      exact le_add_left (Nat.mul_le_mul_right q (card_le_univ _))
    rw [add_zero]
    exact collision_count a units (fun e => ht (mem_filter.mpr ⟨mem_univ _,e⟩))
      (ok t) (eq t)
  rw [sum_mul]
  apply (sum_le_sum (s:=univ) fun t _ => step t).trans
  rw [sum_add_distrib,← sum_filter,filter_mem_eq_inter,univ_inter,sum_const,
    sum_const,card_univ,smul_eq_mul,smul_eq_mul,← mul_assoc bad.card q n]
  have u := Nat.mul_le_mul_right n d
  unfold q n
  unfold n at u
  exact (Nat.add_le_add_left u _).trans (by apply le_of_eq; ring)

end Counting

/--
id: F3494
from: [I0520, F3197, F3410, F3483, E03660]
keywords: [signed lift, diagonal first, cross term, small Gram, loose filter]

The preliminary bound lifts the two small diagonal claims first.
The true inner product then fits well inside a signed interval.
-/
theorem crossLift (x y : Row) (s t g : ℤ)
    (bx : ∀ j, |x j| < 2^27) (by' : ∀ j, |y j| < 2^27)
    (bs : 0 ≤ s ∧ s ≤ 2^56) (bt : 0 ≤ t ∧ t ≤ 2^56) (bg : |g| ≤ 2^56)
    (ex : (energy x : ZMod RoundTie.P) = (s : ZMod RoundTie.P))
    (ey : (energy y : ZMod RoundTie.P) = (t : ZMod RoundTie.P))
    (eg : ((∑ i, x i*y i : ℤ) : ZMod RoundTie.P) = (g : ZMod RoundTie.P)) :
    ∑ i, x i*y i = g := by
  have sx := EnergyGuard.lift x s bx bs ex
  have sy := EnergyGuard.lift y t by' bt ey
  have ub : 2*|∑ i, x i*y i| ≤ energy x + energy y := by
    apply (mul_le_mul_of_nonneg_left (abs_sum_le_sum_abs _ _) (by decide : (0:ℤ) ≤ 2)).trans
    rw [energy,energy,mul_sum,← sum_add_distrib]
    refine sum_le_sum fun i _ => ?_
    rw [abs_mul]
    nlinarith only [sq_nonneg (|x i|-|y i|),sq_abs (x i),sq_abs (y i)]
  have cap : |∑ i, x i*y i| ≤ 2^56 := by omega
  have e := WeakDivision.integer (P:=RoundTie.P) 1 _ _ _ _ bg cap
    (by norm_num [RoundTie.P]) (by simpa using eg)
  simpa using e

/--
id: F3495
from: [I0520, F3490, F3494, E03660, E03661]
keywords: [arbitrary width, wide energy, quadratic form, channel reconstruction]

Any integer recombination of these columns has an exact integer
energy. The coefficients and resulting squares have no size limit.
-/
theorem wide (x : K → Row) (G : K → K → ℤ) (b : K → ℤ)
    (bx : ∀ i j, |x i j| < 2^27)
    (bd : ∀ i, 0 ≤ G i i ∧ G i i ≤ 2^56) (bg : ∀ i j, |G i j| ≤ 2^56)
    (eq : ∀ i j, ((gram x i j : ℤ) : ZMod RoundTie.P) = (G i j : ZMod RoundTie.P)) :
    query G b = energy (mixRow x b) := by
  have m : gram x = G := by
    funext i j
    exact crossLift (x i) (x j) _ _ _ (bx i) (bx j) (bd i) (bd j) (bg i j)
      (by simpa only [energy,sq,gram] using eq i i)
      (by simpa only [energy,sq,gram] using eq j j) (eq i j)
  rw [← m,square]
  rfl

/--
id: F3496
from: [I0520, F3197, F3495, E03661]
keywords: [step lift, update, square root, no wrap, decoded skip]

The recovered update norm controls the modular ambiguity without
bounding either reconstructed endpoint separately.
-/
theorem update (x y n C : Row) (k : ℤ) (hk : 0 ≤ k)
    (bound : energy (fun j => x j-y j) < (k+1)^2)
    (cap : ∀ j, |n j| ≤ C j) (room : ∀ j, C j+k < RoundTie.P)
    (eq : ∀ j, (n j : ZMod RoundTie.P) = ((x j-y j : ℤ) : ZMod RoundTie.P)) :
    ∀ j, x j = y j+n j := by
  intro j
  have a : (x j-y j)^2 ≤ energy (fun j => x j-y j) :=
    single_le_sum (f:=fun i => (x i-y i)^2) (fun _ _ => sq_nonneg _) (mem_univ j)
  have b : |x j-y j| ≤ k := by
    by_contra! h
    have w := pow_le_pow_left₀ (show 0 ≤ k+1 by omega)
      (show k+1 ≤ |x j-y j| by omega) 2
    rw [sq_abs] at w
    omega
  have z := WeakDivision.integer (P:=RoundTie.P) 1 _ _ _ _ b (cap j)
    (by simpa using room j) (by simpa using eq j)
  simp only [Nat.cast_one,one_mul] at z
  omega

def selects (scale : ℕ → ℤ) (R S : ℤ) (k : ℕ) :=
  S ≤ (R*scale k)^2 ∧ (k=0 ∨ (R*scale (k-1))^2 < S)

/--
id: F3497
from: [I0520, F3495, E03275, E03660]
keywords: [scale uniqueness, plateau, adjacent radius, integer threshold]

Choose the first divisor meeting an exact energy threshold. Plateaus
of the rounded code give no freedom in decoding the next skip.
-/
theorem unique (scale : ℕ → ℤ) (R S : ℤ) (hR : 0 ≤ R)
    (hs : ∀ k, 0 ≤ scale k) (mono : Monotone scale) (k l : ℕ)
    (a : selects scale R S k) (b : selects scale R S l) : k=l := by
  have le (i j : ℕ) (u : selects scale R S i) (v : selects scale R S j) : j ≤ i := by
    rcases v.2 with h|h
    · omega
    by_contra! ne
    have e := pow_le_pow_left₀ (mul_nonneg hR (hs i))
      (mul_le_mul_of_nonneg_left (mono (show i ≤ j-1 by omega)) hR) 2
    exact h.not_ge (u.1.trans e)
  exact le_antisymm (le l k b a) (le k l a b)

end Akita.WideGram
