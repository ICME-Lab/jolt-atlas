import Akita.WindowRadix

/-! I0446. A single threshold for a normalized integer direction,
sweeping one coordinate at a time. -/
namespace Akita.RadiusCrossing
open Finset
abbrev I := Fin 129
abbrev budget : ℤ := 128*2048^2
abbrev last : ℕ := 129*(65536^2+65536)
abbrev epsMin : ℤ := 536871*2^26

def rn (x d : ℤ) := (x+d/2)/d
def divAt (t : ℕ) (i : I) : ℤ :=
  2^48 - 65535*(((t+128-i.val)/129 : ℕ) : ℤ)
def code (x : I → ℤ) (t : ℕ) (i : I) := rn (x i) (divAt t i)
def energy (x : I → ℤ) (t : ℕ) := ∑ i, (code x t i)^2
def pivot (t : ℕ) : I := ⟨t%129, Nat.mod_lt _ (by decide)⟩
def pass (x : I → ℤ) (t : ℕ) :=
  t < last ∧ energy x t ≤ budget ∧ budget < energy x (t+1)

/--
id: F3039
from: [I0446, F2855, E03155]
keywords: [nearest, signed integer, half tie, unique quotient]

The single-interval test uniquely fixes the quotient for either sign. -/
theorem nearest (x d z : ℤ) (hd : 0 < d) :
    rn x d = z ↔ -d ≤ 2*(x-d*z) ∧ 2*(x-d*z) < d := by
  have e : (x+d/2)%d + d*rn x d = x+d/2 := Int.emod_add_mul_ediv _ _
  have lb := Int.emod_nonneg (x+d/2) hd.ne'
  have ub := Int.emod_lt_of_pos (x+d/2) hd
  have h : -d ≤ 2*(x-d*rn x d) ∧ 2*(x-d*rn x d) < d := by omega
  constructor
  · rintro rfl
    exact h
  · intro g
    have a : z ≤ rn x d := by
      by_contra! bad
      linarith only [g.1,h.2,mul_le_mul_of_nonneg_left (show rn x d+1 ≤ z by omega) hd.le]
    have b : rn x d ≤ z := by
      by_contra! bad
      linarith only [g.2,h.1,mul_le_mul_of_nonneg_left (show z+1 ≤ rn x d by omega) hd.le]
    omega

/--
id: F3040
from: [I0446, F3039, E03155]
keywords: [monotone magnitude, signed division, radial quantization]

Decreasing a positive divisor cannot decrease the rounded magnitude. -/
theorem mag (x d r : ℤ) (hr : 0 < r) (le : r ≤ d) :
    |rn x d| ≤ |rn x r| := by
  have a := (nearest x d _ (hr.trans_le le)).mp rfl
  have b := (nearest x r _ hr).mp rfl
  have h1 := le_abs_self (rn x r)
  have h2 := neg_le_abs (rn x r)
  have h3 := abs_nonneg (rn x r)
  rw [abs_le]
  constructor
  · by_contra! bad
    have h : 2*rn x d+1 ≤ 2*rn x r-1 := by omega
    have l := mul_le_mul_of_nonpos_right le (show 2*rn x d+1 ≤ 0 by omega)
    linarith only [a.2,b.1,l,mul_le_mul_of_nonneg_left h hr.le]
  · by_contra! bad
    have h : 2*rn x r+1 ≤ 2*rn x d-1 := by omega
    have l := mul_le_mul_of_nonneg_right le (show 0 ≤ 2*rn x d-1 by omega)
    linarith only [a.1,b.2,l,mul_le_mul_of_nonneg_left h hr.le]

/--
id: F3041
from: [I0446, E03158, E03162]
keywords: [divisor lattice, pivot, adjacent step, mixed precision]

Every update uses adjacent divisors in the declared alphabet. -/
theorem grid (t : ℕ) (ht : t ≤ last) (i : I) :
    65536 ≤ divAt t i ∧ divAt t i ≤ 2^48 ∧ divAt t i % 65535 = 1 ∧
    (divAt t i = divAt t 128 ∨ divAt t i = divAt t 128 - 65535) ∧
    divAt t (pivot t) = divAt t 128 ∧
    divAt (t+1) i = if i=pivot t then divAt t i-65535 else divAt t i := by
  have hi := i.isLt
  unfold divAt pivot
  change i.val < 129 at hi
  have e : (128 : I).val=128 := rfl
  rw [e]
  simp only [Fin.ext_iff]
  unfold last at ht
  split_ifs <;> omega

/--
id: F3042
from: [I0446, F3040, F3041, E03162]
keywords: [monotone sum, squared norm, threshold certificate]

A search over the public progress index is monotone and does not require
visiting the intermediate integer vectors in a proof. -/
theorem monotone (x : I → ℤ) {s t : ℕ} (st : s ≤ t) (h : t ≤ last) :
    energy x s ≤ energy x t := by
  unfold energy code
  apply sum_le_sum
  intro i _
  have d := (grid t h i).1
  have v := mag (x i) (divAt s i) (divAt t i) (by omega) (by unfold divAt; omega)
  have := pow_le_pow_left₀ (abs_nonneg _) v 2
  simpa only [sq_abs] using this

/--
id: F3043
from: [I0446, F3039, E03157, E03159]
keywords: [initial radius, input norm, augmented epsilon, Q11]

Five million times the largest read scale leaves room on the first row. -/
theorem start (x : I → ℤ) (hx : ∑ i, (x i)^2 ≤ (5000000*2^40)^2) :
    energy x 0 ≤ budget := by
  have init (i : I) : divAt 0 i=2^48 := by unfold divAt; omega
  have per (i : I) : 4*(2^48)^2*(code x 0 i)^2 ≤ 5*(x i)^2+5*(2^48)^2 := by
    unfold code
    rw [init]
    have a := (nearest (x i) (2^48) _ (by decide)).mp rfl
    let e := x i-2^48*rn (x i) (2^48)
    have h : 0 ≤ (2^48-2*e)*(2^48+2*e) :=
      mul_nonneg (by unfold e; omega) (by unfold e; omega)
    have w := sq_nonneg (x i+4*e)
    unfold e at h w
    linarith only [h,w]
  have s := sum_le_sum (s:=univ) fun i _ => per i
  rw [← mul_sum,sum_add_distrib,← mul_sum,sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul] at s
  unfold energy budget
  norm_num at s
  linarith only [s,hx]

/--
id: F3044
from: [I0446, F3039, F3041, E03159]
keywords: [epsilon floor, divisor lower bound, signed activation]

A positive stabilizer in the last column prevents entering the coarse
end of the ladder and keeps individual codes within the signed alphabet. -/
theorem room (x : I → ℤ) (t : ℕ) (ht : t ≤ last) (he : epsMin ≤ x 128)
    (a : energy x t ≤ budget) :
    1540000000 < divAt t 128 ∧ ∀ i, |code x t i| ≤ 23170 := by
  have cap (i : I) : |code x t i| ≤ 23170 := by
    have h : (code x t i)^2 ≤ budget :=
      (single_le_sum (f:=fun j => (code x t j)^2) (fun j _ => sq_nonneg _) (mem_univ i)).trans a
    by_contra! bad
    have n := pow_le_pow_left₀ (by decide : (0:ℤ) ≤ 23171)
      (show 23171 ≤ |code x t i| by omega) 2
    rw [sq_abs] at n
    unfold budget at h
    omega
  refine ⟨?_,cap⟩
  have d : 0 < divAt t 128 := lt_of_lt_of_le (by decide) (grid t ht 128).1
  have b := (nearest (x 128) _ (code x t 128) d).mp rfl
  have m := mul_le_mul_of_nonneg_left (abs_le.mp (cap 128)).2 d.le
  unfold epsMin at he
  linarith only [m,b.2,he]

/--
id: F3045
from: [I0446, F3042, F3043, F3044, E03155, E03159, E03162]
keywords: [existence and uniqueness, first failure, causal normalization]

Exactly one adjacent crossing occurs. Ties in the real normalized vector
or flat stretches in the discrete radius need no exception. -/
theorem existsUnique (x : I → ℤ) (hx : ∑ i, (x i)^2 ≤ (5000000*2^40)^2)
    (he : epsMin ≤ x 128) : ∃! t, pass x t := by
  classical
  have ending : budget < energy x last := by
    by_contra! g
    have a := (room x last le_rfl he g).1
    have e : divAt last 128 = 65536 := by decide
    omega
  have ex : ∃ t, t ≤ last ∧ budget < energy x t := ⟨last,le_rfl,ending⟩
  let n := Nat.find ex
  have hn : n ≤ last ∧ budget < energy x n := Nat.find_spec ex
  have prev : 0 < n := by
    by_contra! h
    have := start x hx
    have e : n=0 := by omega
    rw [e] at hn
    omega
  have ok : pass x (n-1) := by
    have h : ¬ (n-1 ≤ last ∧ budget < energy x (n-1)) :=
      Nat.find_min ex (show n-1<n by omega)
    unfold pass
    rw [Nat.sub_add_cancel prev]
    omega
  refine ⟨n-1,ok,?_⟩
  intro t g
  unfold pass at g ok
  rcases lt_trichotomy t (n-1) with l|e|r
  · have := monotone x (show t+1 ≤ n-1 by omega) (by omega)
    omega
  · exact e
  · have := monotone x (show n-1+1 ≤ t by omega) (by omega)
    omega

/--
id: F3046
from: [I0446, F3039, F3041, F3044, E03155, E03162]
keywords: [single update, radius deficit, lattice crossing]

At the crossing only the pivot changes, by exactly one code in magnitude.
The squared budget deficit is at most 46340. -/
theorem deficit (x : I → ℤ) (t : ℕ) (he : epsMin ≤ x 128) (a : pass x t) :
    budget-46340 ≤ energy x t ∧
    energy x (t+1) = energy x t - (code x t (pivot t))^2 + (code x (t+1) (pivot t))^2 ∧
    |code x (t+1) (pivot t)| = |code x t (pivot t)| + 1 := by
  let k := pivot t
  have step (i : I) := (grid t a.1.le i).2.2.2.2.2
  have same : ∀ i ∈ univ.erase k, (code x (t+1) i)^2 = (code x t i)^2 := by
    intro i hi
    have h : i ≠ pivot t := (mem_erase.mp hi).1
    simp only [code,step,if_neg h]
  have change : energy x (t+1) = energy x t - (code x t k)^2 + (code x (t+1) k)^2 := by
    unfold energy
    rw [← sum_erase_add _ _ (mem_univ k), sum_congr rfl same,
        ← sum_erase_add _ (fun i => (code x t i)^2) (mem_univ k)]
    ring
  have r := room x t a.1.le he a.2.1
  have d : 1540000000 < divAt t k := by rw [show divAt t k = _ from (grid t a.1.le k).2.2.2.2.1]; exact r.1
  let D := divAt t k
  let u := code x t k
  let v := code x (t+1) k
  have du : 1540000000 < D := d
  have h : divAt (t+1) k=D-65535 := by rw [step,if_pos rfl]
  have p := (nearest (x k) D u (by omega)).mp rfl
  have g := (nearest (x k) (D-65535) v (by omega)).mp (by unfold v code; rw [h])
  have b : |u| ≤ 23170 := r.2 k
  have ne : |v-u| ≤ 1 := by
    by_contra! bad
    rcases le_or_gt (v-u) 0 with q|q
    · rw [abs_of_nonpos q] at bad
      have := mul_le_mul_of_nonneg_left (show v-u ≤ -2 by omega) (show 0 ≤ D-65535 by omega)
      linarith only [this,p.1,g.2,(abs_le.mp b).1,du]
    · rw [abs_of_pos q] at bad
      have := mul_le_mul_of_nonneg_left (show 2 ≤ v-u by omega) (show 0 ≤ D-65535 by omega)
      linarith only [this,p.2,g.1,(abs_le.mp b).2,du]
  have inc : u^2 < v^2 := by
    change energy x (t+1) = energy x t-u^2+v^2 at change
    have := a.2
    omega
  have eq : |v|=|u|+1 := by
    have z : |u| < |v| := by
      by_contra! no
      have := pow_le_pow_left₀ (abs_nonneg _) no 2
      rw [sq_abs,sq_abs] at this
      omega
    have m := abs_add_le (v-u) u
    rw [sub_add_cancel] at m
    omega
  refine ⟨?_,change,eq⟩
  have j : v^2 = u^2+2*|u|+1 := by
    calc
      _ = |v|^2 := (sq_abs _).symm
      _ = |u|^2+2*|u|+1 := by rw [eq]; ring
      _ = _ := by rw [sq_abs]
  change energy x (t+1) = energy x t-u^2+v^2 at change
  have := a.2
  omega

end Akita.RadiusCrossing
