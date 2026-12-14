import Akita.Gate

/-! Application sumcheck for the gate, up and down rows. All high-degree
claims here concern a single challenge coordinate at a time. -/

namespace Akita.GateFold
open Gate Finset

def scaled (k a b c d e : ℤ) :=
  24*(a+k*b) + k*(k-1)*(12*c+(k-2)*(4*d+(k-3)*e))

def interpolate (i : ℤ) (u v : ℤ → ℤ) :=
  let k := i/2
  u k + (i%2)*(v k - u k)

set_option maxHeartbeats 1000000 in
/--
id: F0226
from: [I0092, I0094, F0217]
keywords: [gate Fold, sumcheck, Newton interpolation]

Newton coefficients after clearing 24. The low base is interpolated
from reduced constants, never by applying a remainder to a field element.
-/
theorem chart (i : ℤ) (h : 0 ≤ i ∧ i < 10) :
    interpolate i (fun k => scaled k 0 4 3 25 (-52)) (fun k => scaled k 2 5 24 (-30) 4050)
       = 24 * lower i ∧
    interpolate i (fun k => scaled k 0 4 3 (-7) (-4)) (fun k => scaled k 2 5 (-8) 18 (-46))
       = 24 * (lower i % 16) ∧
    interpolate i (fun k => scaled k 0 2 0 (-4) 8) (fun k => scaled k 1 2 (-2) 0 3)
       = 24 * defect (lower i) ∧
    interpolate i (fun k => scaled k 1 1 21 (-55) 89) (fun k => scaled k 1 2 4 3 (-45))
       = 24 * span i ∧
    scaled (i/2) 0 0 0 0 1 = if i < 8 then 0 else 24 := by
  obtain ⟨l,r⟩ := h
  interval_cases i <;> decide

section Degree
open Polynomial
variable {F : Type*} [Field F] {p q : F[X]} {a b : ℕ}

private theorem plus (x : p.natDegree ≤ a) (y : q.natDegree ≤ b) :
    (p+q).natDegree ≤ max a b :=
  (natDegree_add_le _ _).trans (max_le_max x y)

private theorem minus (x : p.natDegree ≤ a) (y : q.natDegree ≤ b) :
    (p-q).natDegree ≤ max a b :=
  (natDegree_sub_le _ _).trans (max_le_max x y)

private theorem times (x : p.natDegree ≤ a) (y : q.natDegree ≤ b) :
    (p*q).natDegree ≤ a+b :=
  natDegree_mul_le.trans (Nat.add_le_add x y)

/--
id: F0227
from: [I0094, F0226]
keywords: [gate Fold, sumcheck, Horner evaluation]

A five-point chart evaluated in Horner form and a linear branch.
-/
theorem chartDegree (k j u v : F[X]) (c d e f g : F)
    (hk : k.natDegree ≤ 1) (hj : j.natDegree ≤ 1)
    (hu : u.natDegree ≤ 4) (hv : v.natDegree ≤ 4) :
    (C c + k*(C d + k*(C e + k*(C f + k*C g)))).natDegree ≤ 4 ∧
    (u+j*(v-u)).natDegree ≤ 5 := by
  have z (x : F) : (C x).natDegree ≤ 0 := by simp
  exact ⟨plus (z _) (times hk (plus (z _) (times hk (plus (z _)
    (times hk (plus (z _) (times hk (z _)))))))), plus hu (times hj (minus hv hu))⟩

/--
id: F0228
from: [I0094, F0218, F0223, F0227]
keywords: [gate Fold, sumcheck, degree bound]

A common linear row coefficient still leaves degree nine, even for
the down matrix multiplied by the recovered rounded product.
-/
theorem cap (s j x y u v z c t l f low w : F[X]) (two m : F)
    (hs : s.natDegree ≤ 1) (hj : j.natDegree ≤ 1)
    (hx : x.natDegree ≤ 1) (hy : y.natDegree ≤ 1)
    (hu : u.natDegree ≤ 1) (hv : v.natDegree ≤ 1)
    (hz : z.natDegree ≤ 1) (hc : c.natDegree ≤ 1)
    (ht : t.natDegree ≤ 4) (hl : l.natDegree ≤ 5)
    (hf : f.natDegree ≤ 5) (hlow : low.natDegree ≤ 5)
    (hw : w.natDegree ≤ 1) :
    let a := l + x + t*(C m*y + j*s)
    let g := (1-C two*s)*a
    let act := (1-s)*a-f
    let short := (1-s)*(low+x)-f
    (w*g).natDegree ≤ 8 ∧
    (w*(act*u-z)).natDegree ≤ 9 ∧
    (w*(short*v-z-c)).natDegree ≤ 8 ∧
    (w*((1-t)*(x+y)-l)).natDegree ≤ 6 := by
  have one : (1:F[X]).natDegree ≤ 0 := by simp
  have constant (v : F) : (C v).natDegree ≤ 0 := by simp
  have mag := plus (plus hl hx) (times ht (plus (times (constant m) hy) (times hj hs)))
  have g := times (minus one (times (constant two) hs)) mag
  have act := minus (times (minus one hs) mag) hf
  have lo := minus (times (minus one hs) (plus hlow hx)) hf
  exact ⟨times hw g, times hw (minus (times act hu) hz),
    times hw (minus (minus (times lo hv) hz) hc),
    times hw (minus (times (minus one ht) (plus hx hy)) hl)⟩
end Degree

variable {F : Type*} [Field F]

/--
id: F0229
from: [I0094, F0180]
keywords: [gate Fold, sumcheck, provisional weight]

A provisional weight w' becomes a coefficient of the gate check.
The very same w' is tested using a new coefficient.
-/
theorem transfer (old w w' j a : F) :
    (old+w*j+a*w')-(w'*j+a*w) = old+(a-j)*(w'-w) := by ring

/--
id: F0230
from: [I0094, F0229]
keywords: [gate Fold, sumcheck, fresh challenge]

After fixing every other coefficient, at most one value of the fresh
coefficient can restore a false claim.
-/
theorem escape (old w w' j a b : F) (bad : w' ≠ w)
    (h : old+(a-j)*(w'-w) = 0) (e : old+(b-j)*(w'-w) = 0) : a = b := by
  have h₁ : (a-j)*(w'-w) = (b-j)*(w'-w) := add_left_cancel (h.trans e.symm)
  exact sub_left_inj.mp (mul_right_cancel₀ (sub_ne_zero.mpr bad) h₁)

section Finish
open MvPolynomial RowCheck Fintype

noncomputable def high (e : Row 6 → F) : MvPolynomial (Fin 6) F :=
  ∑ i, C (e i) * ∏ k, if i k then X k else 1-X k

/--
id: F0231
from: [I0094, F0118, F0171]
keywords: [gate Fold, sumcheck, zero lanes]

Once the 57 provisional values and the seven zero lanes are fixed,
one bad lane in one group costs at most 6/q. The selector can be shared.
-/
theorem highRisk [DecidableEq F] (e : Row 6 → F) (j : Row 6) (bad : e j ≠ 0) (S : Finset F) :
    #{r ∈ piFinset (fun _ : Fin 6 => S) | ∑ i, e i * eqWeight r i = 0} /
      (#S ^ 6 : ℚ≥0) ≤ (6 : ℚ≥0) / #S := by
  have form (x : Fin 6 → F) : eval x (high e) = ∑ i, e i * eqWeight x i := by
    simp only [high,eqWeight,map_sum,map_mul,map_prod,eval_C,apply_ite (eval x),
      eval_X,map_sub,map_one]
  have ne : high e ≠ 0 := by
    intro z
    have b := form (fun k => if j k then 1 else 0)
    simp only [z,map_zero,corner] at b
    exact bad (by simpa using b.symm)
  have deg : (high e).totalDegree ≤ 6 := by
    refine (totalDegree_finset_sum _ _).trans (Finset.sup_le fun i _ => ?_)
    refine (totalDegree_mul _ _).trans ?_
    rw [totalDegree_C,zero_add]
    refine (totalDegree_finset_prod _ _).trans ?_
    calc
      _ ≤ ∑ _ : Fin 6, 1 := by
        refine sum_le_sum fun k _ => ?_
        split
        · simp
        · exact (totalDegree_sub _ _).trans (by simp)
      _ = _ := by simp
  have h := schwartz_zippel_totalDegree ne S
  simp only [form] at h
  exact h.trans (div_le_div_of_nonneg_right (Nat.cast_le.mpr deg) (by positivity))

end Finish

/--
id: F0232
from: [I0094, F0201, F0228, F0230, F0231]
keywords: [gate Fold, sumcheck, interactive soundness]

Conditional interactive arithmetic only. The additional risks are
one late weight test and one six-coordinate evaluation.
-/
theorem budget :
    (25+24*9+1+6:ℚ)/(18446744073709551557^2) + 30/2^161 < 1/2^120 := by
  norm_num

end Akita.GateFold
