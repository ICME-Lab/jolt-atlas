import Akita.RadixAtoms

/-! I0409. Certificates for a common signed coefficient budget. -/
namespace Akita.MassPrices
open Akita.GreedyRadius Akita.RadixAtoms
variable {J : Type} [Fintype J]

/--
id: F2728
from: [I0409, F2380, F2723, E02820, E02822]
keywords: [marginal gain, discrete convex, price certificate, signed digit]

Two comparisons at n imply global optimality after charging p per unit. -/
theorem priced (f : ℕ → ℝ) (down : Antitone fun i => f i - f (i+1))
    (p : ℝ) (n : ℕ) (right : f n - f (n+1) ≤ p)
    (left : 0 < n → p ≤ f (n-1) - f n) (m : ℕ) :
    f n + p*n ≤ f m + p*m := by
  rcases le_total n m with l | l
  · induction m,l using Nat.le_induction with
    | base => exact le_rfl
    | succ i hi ih =>
      have h : f i - f (i+1) ≤ p := (down hi).trans right
      push_cast
      linarith
  · induction l using Nat.decreasingInduction with
    | self => exact le_rfl
    | of_succ i hi ih =>
      have h : p ≤ f i - f (i+1) := by
        have g := down (show i ≤ n-1 by omega)
        dsimp only at g
        rw [Nat.sub_add_cancel (by omega : 1 ≤ n)] at g
        exact (left (by omega)).trans g
      push_cast at ih
      linarith

/--
id: F2729
from: [I0409, F2728, E02822]
keywords: [shared coefficient budget, dual price, separable loss, complementary slackness]

A common nonnegative price gives a global solution under a shared
budget. Slack is allowed at price zero. -/
theorem total (f : J → ℕ → ℝ) (down : ∀ j, Antitone fun i => f j i - f j (i+1))
    (p : ℝ) (hp : 0 ≤ p) (n m : J → ℕ) (C : ℕ)
    (right : ∀ j, f j (n j) - f j (n j+1) ≤ p)
    (left : ∀ j, 0 < n j → p ≤ f j (n j-1) - f j (n j))
    (tight : p = 0 ∨ ∑ j, n j = C) (other : ∑ j, m j ≤ C) :
    ∑ j, f j (n j) ≤ ∑ j, f j (m j) := by
  have h := Finset.sum_le_sum (s := Finset.univ) (fun j _ =>
    priced (f j) (down j) p (n j) (right j) (left j) (m j))
  rw [Finset.sum_add_distrib,Finset.sum_add_distrib,← Finset.mul_sum,← Finset.mul_sum] at h
  have cut : p * ∑ j, (m j:ℝ) ≤ p * ∑ j, (n j:ℝ) := by
    rcases tight with e | e
    · simp [e]
    apply mul_le_mul_of_nonneg_left _ hp
    exact_mod_cast other.trans_eq e.symm
  linarith

def cost (a b c : J → ℤ) := ∑ j, (mass (a j) (b j) (c j)).toNat
noncomputable def loss (x w : J → ℝ) (a b c : J → ℤ) :=
  ∑ j, w j * (x j - (val (a j) (b j) (c j):ℝ))^2

/--
id: F2730
from: [I0409, F2723, F2726, F2729, E02822]
keywords: [weighted quantizer, signed radix, real target, diagonal second moment, optimal allocation]

Price tests on the greedy gains certify an attainable global minimum
over every feasible integer triple in every column. -/
theorem block (x w : J → ℝ) (hw : ∀ j, 0 ≤ w j) (C : ℕ) (n : J → ℕ) (p : ℝ)
    (hp : 0 ≤ p) (ok : ∑ j, n j ≤ C) (tight : p = 0 ∨ ∑ j, n j = C)
    (right : ∀ j, w j * gain (x j) (n j) ≤ p)
    (left : ∀ j, 0 < n j → p ≤ w j * gain (x j) (n j-1)) :
    ∃ a b c, cost a b c ≤ C ∧ loss x w a b c = ∑ j, w j * rem (x j) (n j) ^ 2 ∧
      ∀ d e g, cost d e g ≤ C → loss x w a b c ≤ loss x w d e g := by
  choose a b c amt result using fun j => (best (x j) (n j)).1
  have eq : loss x w a b c = ∑ j, w j * rem (x j) (n j)^2 := by
    apply Finset.sum_congr rfl
    intro j _
    rw [result j,sq_abs]
  refine ⟨a,b,c,?_,eq,?_⟩
  · exact le_trans (Finset.sum_le_sum fun j _ => Int.toNat_le.mpr (amt j)) ok
  intro d e g valid
  let m := fun j => (mass (d j) (e j) (g j)).toNat
  let f := fun j i => w j * rem (x j) i ^ 2
  have stepF (j : J) (i : ℕ) : f j i - f j (i+1) = w j * gain (x j) i := by
    simp only [f,gain,mul_sub]
  have down (j : J) : Antitone fun i => f j i - f j (i+1) := by
    apply antitone_nat_of_succ_le
    intro i
    rw [stepF,stepF]
    exact mul_le_mul_of_nonneg_left (diminishing (x j) i).2 (hw j)
  rw [eq]
  refine (total f down p hp n m C ?_ ?_ tight valid).trans ?_
  · intro j
    rw [stepF]
    exact right j
  · intro j hj
    have v := left j hj
    rw [← stepF,Nat.sub_add_cancel hj] at v
    exact v
  · apply Finset.sum_le_sum
    intro j _
    change w j * rem (x j) (m j)^2 ≤ w j * _
    apply mul_le_mul_of_nonneg_left _ (hw j)
    obtain ⟨r,s,t,_,exactR⟩ := (best (x j) (m j)).1
    have lb := (best (x j) (m j)).2 (d j) (e j) (g j) (Int.toNat_le.mp le_rfl)
    rw [sq_le_sq,abs_of_nonneg (show 0 ≤ rem (x j) (m j) by rw [exactR]; exact abs_nonneg _)]
    exact lb

end Akita.MassPrices
