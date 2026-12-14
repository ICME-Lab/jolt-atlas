import Akita.HalfTree
import Akita.Inner
import Mathlib.Tactic.IntervalCases

/-! Small local sample points after two arbitrary field challenges.
This addresses the prover grid only. The protocol point is unchanged. -/
namespace Akita.RationalGrid
open Polynomial Finset
variable {F I : Type*} [Field F] {p : ℕ}

def row (c a x : ℤ) := a*x + max (-a) 0*c

/--
id: F0589
from: [I0137]
keywords: [rational interpolation, third-round lookup, negative coefficient]

A negative coefficient is handled by complementing a digit before multiplication.
-/
theorem bound (c a x : ℤ) (h : 0 ≤ x) (k : x ≤ c) :
    0 ≤ row c a x ∧ row c a x ≤ |a| * c := by
  unfold row
  by_cases ha : 0 ≤ a
  · rw [abs_of_nonneg ha, max_eq_right (by omega : -a ≤ 0),zero_mul,add_zero]
    exact ⟨mul_nonneg ha h, mul_le_mul_of_nonneg_left k ha⟩
  · rw [abs_of_neg (by omega : a < 0), max_eq_left (by omega : 0 ≤ -a)]
    rw [show a*x + -a*c = -a*(c-x) by ring]
    exact ⟨mul_nonneg (by omega) (by omega),mul_le_mul_of_nonneg_left (by omega) (by omega)⟩

/--
id: F0590
from: [I0137, F0589]
keywords: [rational interpolation, third-round lookup, address radix]

Two digit contributions always fit in the address base including signed sample directions.
-/
theorem radix (x y a b c : ℤ) (hx : 0 ≤ x ∧ x ≤ c) (hy : 0 ≤ y ∧ y ≤ c)
    (small : |a|+|b| ≤ 4) (cap : c ≤ 7) :
    0 ≤ row c a x + row c b y ∧
    row c a x + row c b y < (|a|+|b|)*c+1 ∧ (|a|+|b|)*c+1 ≤ 29 := by
  obtain ⟨u,v⟩ := bound c a x hx.1 hx.2
  obtain ⟨w,z⟩ := bound c b y hy.1 hy.2
  have t := mul_le_mul_of_nonneg_right small (hx.1.trans hx.2)
  rw [add_mul] at t ⊢
  omega

/--
id: F0591
from: [I0137]
keywords: [rational interpolation, third-round lookup, field division]

Unshifting and dividing by the denominator evaluates the specified affine combination.
-/
theorem linear (a b x y c : F) (hd : a+b ≠ 0) :
    let t := b/(a+b)
    ((a*x+b*y+c)-c)/(a+b) = (1-t)*x + t*y := by
  dsimp only
  field_simp
  ring

/--
id: F0592
from: [I0137, F0591]
keywords: [rational interpolation, third-round lookup, common shift]

The common shift survives arbitrary prior evaluation weights whose sum is one.
-/
theorem merged (s : Finset I) (w x y : I → F) (a b c : F)
    (one : ∑ i ∈ s, w i = 1) (hd : a+b ≠ 0) :
    ((∑ i ∈ s, w i * (a*x i+b*y i+c))-c)/(a+b) =
      (1-b/(a+b))*(∑ i ∈ s, w i*x i)+b/(a+b)*(∑ i ∈ s, w i*y i) := by
  have e : (∑ i ∈ s, w i * (a*x i+b*y i+c)) =
      a*(∑ i ∈ s, w i*x i)+b*(∑ i ∈ s, w i*y i)+c := by
    calc
      _ = ∑ i ∈ s, (a*(w i*x i)+b*(w i*y i)+c*w i) :=
        sum_congr rfl fun _ _ => by ring
      _ = _ := by simp only [sum_add_distrib, ← mul_sum,one,mul_one]
  rw [e]
  exact linear _ _ _ _ _ hd

/--
id: F0593
from: [I0137]
keywords: [rational interpolation, third-round lookup, seven directions]

With positive denominator and integer weight at most three only seven finite directions occur.
-/
theorem seven (a b : ℤ) (cost : |a|+|b| ≤ 3) (den : 0 < a+b) :
    b=0 ∨ a=0 ∨ 2*b=a+b ∨ 3*b=a+b ∨ 3*b=2*(a+b) ∨ b = -(a+b) ∨ b=2*(a+b) := by
  have ha : -3 ≤ a := by cases le_total 0 a with
    | inl e => omega
    | inr e => rw [abs_of_nonpos e] at cost; have := abs_nonneg b; omega
  have u : a ≤ 3 := by have := le_abs_self a; have := abs_nonneg b; omega
  have v : -3 ≤ b := by have := neg_le_abs b; have := abs_nonneg a; omega
  have z : b ≤ 3 := by have := le_abs_self b; have := abs_nonneg a; omega
  interval_cases a <;> interval_cases b <;> norm_num at *

-- Coordinates are 12 * (t + 1), kept nonnegative for reduction modulo p.
def coord (i : Fin 10) : ℕ := ![12,24,18,16,20,0,36,15,21,6] i
def pair (i : Fin 10) : ℤ × ℤ :=
  ![(1,0),(0,1),(1,1),(2,1),(1,2),(2,-1),(-1,2),(3,1),(1,3),(3,-1)] i

/--
id: F0594
from: [I0137, F0593]
keywords: [rational interpolation, third-round lookup, ten directions]

Ten distinct finite directions are realized with integer weight at most four.
-/
theorem geometry :
    (∀ i, coord i ≤ 36) ∧ (∀ i j, coord i = coord j → i = j) ∧
    ∀ i, let a := (pair i).1
         let b := (pair i).2
         0 < a+b ∧ |a|+|b| ≤ 4 ∧ ((coord i:ℤ)-12)*(a+b)=12*b := by decide

noncomputable def node (i : Fin 10) : F := (coord i:F)/12-1

/--
id: F0595
from: [I0137, F0594]
keywords: [rational interpolation, third-round lookup, distinct points]

The ten rational nodes remain distinct in every field of characteristic above 36.
-/
theorem distinct [CharP F p] (hp : 36 < p) : Function.Injective (node (F:=F)) := by
  have safe := CharP.natCast_injOn_Iio F p
  have twelve : (12:F) ≠ 0 := by
    intro h
    have u : (12:ℕ) = 0 := safe (show 12 < p by omega) (show 0 < p by omega) (by simpa using h)
    omega
  intro i j h
  have e := congrArg (fun x : F => (x+1)*12) h
  simp only [node,sub_add_cancel,div_mul_cancel₀ _ twelve] at e
  exact geometry.2.1 i j (safe ((geometry.1 i).trans_lt hp) ((geometry.1 j).trans_lt hp) e)

/--
id: F0596
from: [I0137, F0595]
keywords: [rational interpolation, third-round lookup, polynomial recovery]

Interpolation on a sufficiently large subset recovers the entire round polynomial, hence the old transcript samples.
-/
theorem recover [CharP F p] (hp : 36 < p) (s : Finset (Fin 10)) (f : F[X])
    (d : f.degree < s.card) :
    (Lagrange.interpolate s node fun i => f.eval (node i)) = f :=
  (Lagrange.eq_interpolate (distinct (F:=F) hp).injOn d).symm

def entries (c : ℕ) := (c+1)^4+(2*c+1)^4+2*(3*c+1)^4+2*(4*c+1)^4

/--
id: F0597
from: [I0137, F0590]
keywords: [rational interpolation, third-round lookup, table size]

Shared orientations reduce the exact sizes of the third-round tables for the four alphabets.
-/
theorem storage :
    entries 7 = 1937795 ∧ entries 4 = 231350 ∧ entries 3 = 79779 ∧ entries 1 = 1859 ∧
    (entries 7 + entries 4 + entries 3 + entries 1)*32=72025056 ∧
    (entries 7-29^4)*16=19688224 ∧ 29^4 < (8:ℕ)^8 := by decide

end Akita.RationalGrid
