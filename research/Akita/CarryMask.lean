import Akita.MixedOrbits
import Akita.Lanes
import Mathlib.Algebra.BigOperators.Intervals

/-! I0304. Evaluate the signed binary addition predicate at factored
masks and compute every adjoint coefficient for a power mask. -/
namespace Akita.CarryMask
open Finset
variable {F I J K : Type*} [CommRing F]

abbrev Weights (F : Type*) := ℕ → F × F
def rest (x : Weights F) : Weights F := fun j => x (j+1)

def mask : ℕ → Weights F → ℕ → F
  | 0, _, i => if i=0 then 1 else -1
  | n+1, x, i => (if i%2=0 then (x 0).1 else (x 0).2) * mask n (rest x) (i/2)

/--
id: F2135
from: [I0304, F0370]
keywords: [negacyclic carry, signed mask, binary factorization]

The range of sums of two coefficient indices needs exactly one
copy of the mask with reversed sign.
-/
theorem wrap (n : ℕ) (x : Weights F) (j : ℕ) (hj : j < 2^n) :
    mask n x (j+2^n) = -mask n x j := by
  induction n generalizing x j with
  | zero =>
      have : j=0 := by omega
      subst j
      simp [mask]
  | succ n ih =>
      rw [pow_succ] at hj ⊢
      rw [mask,mask,show (j+2^n*2)%2=j%2 by omega,
        show (j+2^n*2)/2=j/2+2^n by omega,ih _ _ (by omega),mul_neg]

private theorem even (n : ℕ) (x : Weights F) (i : ℕ) :
    mask (n+1) x (2*i) = (x 0).1 * mask n (rest x) i := by
  rw [mask,if_pos (by omega),show 2*i/2=i by omega]

private theorem odd (n : ℕ) (x : Weights F) (i : ℕ) :
    mask (n+1) x (2*i+1) = (x 0).2 * mask n (rest x) i := by
  rw [mask,if_neg (by omega),show (2*i+1)/2=i by omega]

def powers (r : F) : Weights F := fun i => (1,r^(2^i : ℕ))

/--
id: F2136
from: [I0304, F2135, E02437]
keywords: [geometric projection, factorized mask, repeated squaring]

The power projection is one binary mask with factors obtained by
squaring, including at zero.
-/
theorem geometric (n j : ℕ) (r : F) (hj : j < 2^n) :
    mask n (powers r) j = r^j := by
  induction n generalizing j r with
  | zero =>
      have : j=0 := by omega
      subst j
      simp [mask]
  | succ n ih =>
      have step : rest (powers r) = powers (r^2) := by
        funext i
        simp only [rest,powers,← pow_mul,pow_succ' 2 i]
      rw [pow_succ] at hj
      rw [mask,step,ih _ _ (by omega),← pow_mul]
      by_cases h : j%2=0
      · rw [if_pos h,show 2*(j/2)=j by omega]
        simp [powers]
      · rw [if_neg h]
        simp only [powers,pow_zero,pow_one,← pow_succ']
        rw [show 2*(j/2)+1=j by omega]

def cell (n : ℕ) (x y t : Weights F) (c a b : ℕ) : F :=
  mask n x a * mask n y b * mask n t (a+b+c)

def total (n : ℕ) (x y t : Weights F) (c : ℕ) : F :=
  ∑ a ∈ range (2^n), ∑ b ∈ range (2^n), cell n x y t c a b

def step (x y t z : F × F) : F × F :=
  let p := x.1*y.1
  let q := x.1*y.2+x.2*y.1
  let r := x.2*y.2
  ((p*t.1+q*t.2)*z.1 + (r*t.1)*z.2,
   (p*t.2)*z.1 + (q*t.1+r*t.2)*z.2)

def run : ℕ → Weights F → Weights F → Weights F → F × F
  | 0, _, _, _ => (1,-1)
  | n+1, x, y, t => step (x 0) (y 0) (t 0) (run n (rest x) (rest y) (rest t))

private theorem halve (n : ℕ) (f : ℕ → F) :
    ∑ i ∈ range (2*n), f i = ∑ i ∈ range n, (f (2*i)+f (2*i+1)) := by
  induction n with
  | zero => simp
  | succ n ih =>
      rw [Nat.mul_succ, sum_range_succ, sum_range_succ, ih, sum_range_succ]
      ring

private theorem four (n : ℕ) (f : ℕ → ℕ → F) :
    (∑ a ∈ range (2^(n+1)), ∑ b ∈ range (2^(n+1)), f a b) =
    ∑ a ∈ range (2^n), ∑ b ∈ range (2^n),
      ((f (2*a) (2*b)+f (2*a) (2*b+1))+(f (2*a+1) (2*b)+f (2*a+1) (2*b+1))) := by
  rw [pow_succ', halve]
  refine sum_congr rfl fun a _ => ?_
  rw [halve, halve, ← sum_add_distrib]

/--
id: F2137
from: [I0304, F2135, E02444]
keywords: [binary addition, two carry states, tensor contraction, negacyclic convolution]

The two values returned by the recursion are the contractions for
incoming carry zero and one. The base case accounts for the wrap.
-/
theorem contract (n : ℕ) (x y t : Weights F) :
    run n x y t = (total n x y t 0, total n x y t 1) := by
  induction n generalizing x y t with
  | zero => simp [run,total,cell,mask]
  | succ n ih =>
      rw [run,ih]
      apply Prod.ext
      all_goals
        simp only [total, step, mul_sum, ← sum_add_distrib]
        rw [four]
        refine sum_congr rfl fun a _ => sum_congr rfl fun b _ => ?_
        simp only [cell, Nat.add_zero,
          show 2*a+2*b=2*(a+b) by omega,
          show 2*a+(2*b+1)=2*(a+b)+1 by omega,
          show 2*a+1+2*b=2*(a+b)+1 by omega,
          show 2*a+1+(2*b+1)=2*(a+b+1) by omega,
          show 2*(a+b)+1+1=2*(a+b+1) by omega, even, odd]
        ring

def signedPower (D : ℕ) (r : F) (k : ℕ) := if k<D then r^k else -(r^(k-D))

/--
id: F2138
from: [I0304, F2135, F2136]
keywords: [signed power mask, negacyclic wrap, geometric point]

Agreement of the two-state and direct signed masks over one wrap.
-/
theorem powerWrap (n j : ℕ) (r : F) (hj : j < 2^n*2) :
    mask n (powers r) j = signedPower (2^n) r j := by
  unfold signedPower
  split
  · exact geometric _ _ _ ‹_›
  · have h : j-2^n < 2^n := by omega
    exact (show mask n (powers r) j = -mask n (powers r) (j-2^n) by
      simpa only [Nat.sub_add_cancel (show 2^n ≤ j by omega)] using wrap n (powers r) _ h).trans
      (congrArg Neg.neg (geometric _ _ _ h))

/--
id: F2139
from: [I0304, E02437]
keywords: [geometric update, wrap correction, negacyclic adjoint]

Only the coefficient crossing D needs a correction term.
-/
theorem crossing (D k : ℕ) (r : F) :
    signedPower D r (k+1) =
      r * signedPower D r k - (if k+1=D then 1+r^D else 0) := by
  unfold signedPower
  rcases lt_trichotomy (k+1) D with h|h|h
  · rw [if_pos h, if_pos (by omega), if_neg h.ne, sub_zero, pow_succ']
  · subst D
    rw [if_neg (by omega), if_pos (by omega), if_pos rfl, Nat.sub_self, pow_zero, pow_succ']
    ring
  · rw [if_neg (by omega), if_neg (by omega), if_neg (by omega),
        show k+1-D=k-D+1 by omega, pow_succ']
    ring

def adj (D : ℕ) (r : F) (a : ℕ → F) (b : ℕ) :=
  ∑ i ∈ range D, a i * signedPower D r (i+b)

/--
id: F2140
from: [I0304, F2139]
keywords: [negacyclic multiplication, linear time, public weights, adjoint]

All successive adjoint coefficients follow from one initial dot
product and one tap per subsequent coefficient without division.
-/
theorem advance (D b : ℕ) (r : F) (a : ℕ → F) (hb : b<D) :
    adj D r a (b+1) = r * adj D r a b - (1+r^D) * a (D-1-b) := by
  have h : D-1-b ∈ range D := mem_range.mpr (by omega)
  unfold adj
  simp only [← Nat.add_assoc, crossing, mul_sub, sum_sub_distrib]
  rw [mul_sum]
  congr 1
  · exact sum_congr rfl fun i _ => by ring
  · simp only [show ∀ i : ℕ, i+b+1=D ↔ i=D-1-b from fun i => by omega, mul_ite, mul_zero]
    rw [sum_ite_eq' _ (D-1-b), if_pos h, mul_comm]

def window (k d : ℕ) (r : F) (a : ℕ → F) (i : ℕ) :=
  ∑ j ∈ range k, r^j * a (i+j*d)

/--
id: F2141
from: [I0304, F2140]
keywords: [mixed radix, geometric convolution, sliding window, division free]

The same recurrence with an incoming and outgoing tap handles a
shorter geometric factor of any stride on the extended stream.
-/
theorem roll (k d i : ℕ) (r : F) (a : ℕ → F) :
    window k d r a i = a i + r * window k d r a (i+d) - r^k * a (i+k*d) := by
  have h := sum_range_succ' (fun j => r^j * a (i+j*d)) k
  rw [sum_range_succ] at h
  simp only [pow_zero,Nat.zero_mul,Nat.add_zero,one_mul,Nat.succ_mul,pow_succ'] at h
  unfold window
  rw [mul_sum]
  have perm (j : ℕ) : i+(j*d+d)=i+d+j*d := by omega
  simp only [perm, mul_assoc] at h
  rw [eq_sub_iff_add_eq, h, add_comm]

/--
id: F2142
from: [I0304, F2137, F2140, E02444]
keywords: [common terminal, adjoint check, image columns, sumcheck]

Evaluating the projected gap mask on two input points reduces to
one column contraction of the registered coefficients with another
public vector. This last vector has the two-state terminal above.
-/
theorem transpose (s : Finset J) (u : J → F) (h : J → K → F)
    (t : Finset K) (b : Finset I) (x : I → F) (f : K → I → F) :
    (∑ j ∈ s, u j * ∑ i ∈ b, x i * ∑ k ∈ t, h j k * f k i) =
      ∑ k ∈ t, (∑ j ∈ s, u j * h j k) * ∑ i ∈ b, x i * f k i := by
  simp only [mul_sum, sum_mul]
  rw [sum_comm]
  conv_lhs => arg 2; ext i; rw [sum_comm]
  rw [sum_comm]
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

end Akita.CarryMask
