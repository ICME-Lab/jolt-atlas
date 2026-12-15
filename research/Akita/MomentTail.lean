import Akita.MarkedMaximum

/-! I0278. Bound an entire block of scores on the zero tail of a
quantized exponential. Keep the true integer inequality separate
from the equality in the proof field. -/
namespace Akita.MomentTail
open Finset RoundTie
noncomputable section

def tri (x : ℤ) := x*(x-1)/2

/--
id: F1880
from: [I0278, E02272]
keywords: [integer valued quadratic, consecutive integers, triangular numbers]

Dividing the consecutive product by two loses no information. -/
theorem twice (x : ℤ) : 2*tri x = x*(x-1) := by
  apply Int.mul_ediv_cancel'
  obtain ⟨z,h⟩ : ∃ z : ℤ, x = 2*z ∨ x = 2*z+1 := ⟨x/2,by omega⟩
  rcases h with rfl|rfl
  · exact ⟨z*(2*z-1),by ring⟩
  · exact ⟨(2*z+1)*z,by ring⟩

/--
id: F1881
from: [I0278, F1880]
keywords: [integer threshold, nonnegative quadratic, shifted center]

The adjacent roots 0 and 1 leave no negative integer sample. -/
theorem pos (x : ℤ) : 0 ≤ tri x := by
  rcases le_or_gt x 0 with h|h
  · have := mul_nonneg_of_nonpos_of_nonpos h (show x-1 ≤ 0 by omega)
    have := twice x
    omega
  · have := mul_nonneg h.le (show 0 ≤ x-1 by omega)
    have := twice x
    omega

/--
id: F1882
from: [I0278, F1880, E02272]
keywords: [absolute bound, triangular number, integer lift]

The largest value on a symmetric interval is at its negative end. -/
theorem envelope {r x : ℤ} (h : |x| ≤ r) : tri x ≤ tri (-r) := by
  rw [abs_le] at h
  nlinarith [twice x,twice (-r),mul_nonneg (show 0 ≤ r+x by omega)
    (show 0 ≤ r-x+1 by omega)]

/--
id: F1883
from: [I0278, F1880, E02275]
keywords: [plateau certificate, negative gap, minimum violation]

The smallest term from a negative shifted gap occurs at minus one. -/
theorem bad {c d : ℤ} (hc : 0 ≤ c) (hd : d < 0) :
    tri (-1-c) ≤ tri (d-c) := by
  nlinarith [twice (-1-c),twice (d-c), mul_nonneg (show 0 ≤ -1-d by omega)
    (show 0 ≤ 2*c+2-d by omega)]

variable {I : Type*}

def margin (s : Finset I) (d : I → ℤ) (c : ℤ) := tri (-1-c) - ∑ i ∈ s, tri (d i-c)

/--
id: F1884
from: [I0278, F1881, F1883]
keywords: [zero plateau, block certificate, positive margin]

A positive margin rules out every negative shifted gap. -/
theorem accept {s : Finset I} {d : I → ℤ} {c : ℤ}
    (hc : 0 ≤ c) (pass : 0 < margin s d c) : ∀ i ∈ s, 0 ≤ d i := by
  intro i hi
  by_contra! neg
  have t := single_le_sum (f:=fun j => tri (d j-c)) (fun _ _ => pos _) hi
  exact (not_le_of_gt (sub_pos.mp pass)) ((bad hc neg).trans t)

/--
id: F1885
from: [I0278, F1880, F1881, F1882, F1884, F0058, E02268]
keywords: [modular comparison, signed slack, nonnegative lift, block proof]

Include the slack in the upper bound on the left side. The
congruence uses the integer halves represented in the proof field. -/
theorem lift (s : Finset I) (d : I → ℤ) (c r u w : ℤ)
    (hc : 0 ≤ c) (hr : ∀ i ∈ s, |d i-c| ≤ r)
    (wu : 0 ≤ w ∧ w < u) (cut : tri (-1-c) < P)
    (capacity : (s.card:ℤ)*tri (-r) + u-1 < P)
    (eq : ((∑ i ∈ s, (tri (d i-c):ZMod P)) + w) = (tri (-1-c):ZMod P)-1) :
    ∀ i ∈ s, 0 ≤ d i := by
  have low : 0 ≤ ∑ i ∈ s, tri (d i-c) := sum_nonneg fun _ _ => pos _
  have up : (∑ i ∈ s, tri (d i-c)) ≤ (s.card:ℤ)*tri (-r) := by
    simpa using (sum_le_sum (s:=s) (f:=fun i => tri (d i-c))
      (g:=fun _ => tri (-r)) (fun i hi => envelope (hr i hi)))
  have one : 1 ≤ tri (-1-c) := by
    nlinarith [twice (-1-c)]
  let t : ℤ := 9223372036854775778
  have mid : (P:ℤ) = 2*t+1 := by decide
  have e : (∑ i ∈ s, tri (d i-c))+w-t = tri (-1-c)-1-t := by
    apply Parity.no_wrap (p:=P) (M:=t) (by rw [abs_le]; omega)
      (by rw [abs_le]; omega) (by decide)
    push_cast
    rw [eq]
  apply accept hc
  unfold margin
  omega

/--
id: F1886
from: [I0278, F1880, E02272]
keywords: [integer polynomial, half, proof field]

The virtual integer term is obtained with multiplication by an
inverse of two in the proof field, without opening a parity bit. -/
theorem field (x : ℤ) :
    (tri x:ZMod P) = 9223372036854775779 * x * (x-1) := by
  have h : 2*(tri x:ZMod P) = (x:ZMod P)*(x-1) := by
    have t := congrArg (fun n : ℤ => (n : ZMod P)) (twice x)
    push_cast at t
    exact t
  calc
    (tri x:ZMod P) = (9223372036854775779*2)*(tri x:ZMod P) := by
      rw [show (9223372036854775779:ZMod P)*2 = 1 by decide,one_mul]
    _ = _ := by rw [mul_assoc,h]; ring

/--
id: F1887
from: [I0278, F1880, E02275]
keywords: [convex quadratic, minimum integer, two adjacent centers]

The two neighbors of a minimizing integer determine the
nonnegative coefficients in the triangular representation. -/
theorem expand (a b e c x : ℤ) :
    let p := fun y => a*y^2+b*y+e
    p x-p c = (p (c-1)-p c)*tri (x-c)+(p (c+1)-p c)*tri (x-(c-1)) := by
  dsimp
  apply mul_left_cancel₀ (two_ne_zero (α:=ℤ))
  rw [mul_add,mul_left_comm _ _ (tri _),twice,mul_left_comm _ _ (tri _),twice]
  ring

/--
id: F1888
from: [I0278, F1887, E02275]
keywords: [coverage upper bound, quadratic threshold, neighboring centers]

A passing common quadratic cannot cover a block missed by
both neighboring triangular tests. Scale rational coefficients
to integers by any positive common denominator. -/
theorem dominate (s : Finset I) (d : I → ℤ) (a b e c : ℤ)
    (left : 0 ≤ a*(c-1)^2+b*(c-1)+e-(a*c^2+b*c+e))
    (right : 0 ≤ a*(c+1)^2+b*(c+1)+e-(a*c^2+b*c+e))
    (pass : (∑ i ∈ s, (a*d i^2+b*d i+e-(a*c^2+b*c+e))) <
      a*(-1)^2+b*(-1)+e-(a*c^2+b*c+e)) :
    0 < margin s d c ∨ 0 < margin s d (c-1) := by
  by_contra! h
  unfold margin at h
  have split := sum_congr (rfl : s = s) (fun i _ => expand a b e c (d i))
  rw [split,expand a b e c (-1)] at pass
  rw [sum_add_distrib,← mul_sum,← mul_sum] at pass
  exact (not_le_of_gt pass) (add_le_add
    (mul_le_mul_of_nonneg_left (sub_nonpos.mp h.1) left)
    (mul_le_mul_of_nonneg_left (sub_nonpos.mp h.2) right))

/--
id: F1889
from: [I0278, F1880, E02276]
keywords: [optimal integer center, discrete derivative, concave margin]

The change in margin has an affine expression. -/
theorem step (s : Finset I) (d : I → ℤ) (c : ℤ) :
    margin s d c - margin s d (c-1) = (∑ i ∈ s, d i) + 1 - ((s.card:ℤ)-1)*c := by
  have shift (x : ℤ) : tri (x-c)-tri (x-(c-1)) = c-x := by
    linarith [twice (x-c),twice (x-(c-1))]
  have h : (∑ i ∈ s, tri (d i-c))-(∑ i ∈ s, tri (d i-(c-1))) =
      (s.card:ℤ)*c-(∑ i ∈ s, d i) := by
    rw [← sum_sub_distrib]
    simp [shift,sum_sub_distrib]
  unfold margin
  linarith [shift (-1)]

/--
id: F1890
from: [I0278, F1889, E02276]
keywords: [best center, one sided test, sum of shifted gaps]

For at least two entries, the quotient maximizes the margin
over all integer centers. Only nonnegative centers certify gaps. -/
theorem best (s : Finset I) (d : I → ℤ) (size : 1 < s.card) (c : ℤ) :
    margin s d c ≤ margin s d (((∑ i ∈ s, d i)+1)/((s.card:ℤ)-1)) := by
  let a : ℤ := (∑ i ∈ s, d i)+1
  let n := (s.card:ℤ)-1
  let k := a/n
  have hn : 0 < n := by unfold n; omega
  have kl : k*n ≤ a := (Int.le_ediv_iff_mul_le hn).mp le_rfl
  have ku : a < (k+1)*n := (Int.ediv_lt_iff_lt_mul hn).mp (by change k < k+1; omega)
  have up (i : ℤ) (lo : i ≤ k) : margin s d (i-1) ≤ margin s d i := by
    have t : i*n ≤ k*n := mul_le_mul_of_nonneg_right lo hn.le
    have h := step s d i
    change _ = a-n*i at h
    linarith
  have down (i : ℤ) (hi : k < i) : margin s d i ≤ margin s d (i-1) := by
    have t := mul_le_mul_of_nonneg_right (show k+1 ≤ i by omega) hn.le
    have h := step s d i
    change _ = a-n*i at h
    linarith
  have left (j : ℕ) : margin s d (k-j) ≤ margin s d k := by
    induction j with
    | zero => simp
    | succ j ih =>
      rw [Nat.cast_succ,← sub_sub]
      exact (up _ (by omega)).trans ih
  have right (j : ℕ) : margin s d (k+j) ≤ margin s d k := by
    induction j with
    | zero => simp
    | succ j ih =>
      have t := down (k+j+1) (by omega)
      rw [add_sub_cancel_right] at t
      rw [Nat.cast_succ,← add_assoc]
      exact t.trans ih
  rcases le_total c k with h|h
  · have t := left (k-c).toNat
    rw [Int.toNat_sub_of_le h] at t
    simpa using t
  · have t := right (c-k).toNat
    rw [Int.toNat_sub_of_le h] at t
    simpa using t

end
end Akita.MomentTail
