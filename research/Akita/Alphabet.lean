import Akita.GateFold
import Mathlib.Algebra.BigOperators.Intervals

/-! Folded digit histograms for the 2, 4, 5 and 8 element lanes.
An odd-sized alphabet requires subtraction across reflected words. -/

namespace Akita.Alphabet
open WordFold Finset
variable {A : Type*} [Field A]

def test (n : ℕ) (x : A) := ∏ i ∈ range n, (x - (i:A))

/--
id: F0233
from: [I0095, F0166]
keywords: [range polynomial, mixed alphabets, root set]

Each lane rejects every element outside its assigned alphabet.
-/
theorem zeros (n : ℕ) (x : A) :
    test n x = 0 ↔ ∃ i : ℕ, i < n ∧ x = (i:A) := by
  simp [test,prod_eq_zero_iff,sub_eq_zero]

/--
id: F0234
from: [I0095, F0203]
keywords: [range polynomial, mixed alphabets, reflection center]

The reflection center may belong to a smaller alphabet than the
common eight-symbol physical representation.
-/
theorem flip (t c x y : A) :
    mix t (c-x) (c-y) = c - mix t x y := by
  unfold mix
  ring

/--
id: F0235
from: [I0095, F0204]
keywords: [range polynomial, mixed alphabets, root permutation]

Reordering all the roots gives a positive or negative sign according
to the parity of the number of allowed values.
-/
theorem sign (n : ℕ) (x : A) :
    test n ((n:A)-1-x) = (-1:A)^n * test n x := by
  unfold test
  calc
    _ = ∏ j ∈ range n, (-1:A)*(x-((n-1-j:ℕ):A)) := by
      refine prod_congr rfl fun i hi => ?_
      have l := mem_range.mp hi
      rw [Nat.cast_sub (by omega : i ≤ n-1), Nat.cast_sub (by omega : 1 ≤ n), Nat.cast_one]
      ring
    _ = _ := by
      rw [prod_mul_distrib,prod_const,card_range]
      exact congrArg (fun y => (-1:A)^n*y) (prod_range_reflect (fun j => x-(j:A)) n)

/--
id: F0236
from: [I0095, F0233, F0235]
keywords: [range polynomial, mixed alphabets, five-key table]

The self-reflected class of the five-key table has zero contribution,
but treating the two signs as equal gives a different result elsewhere.
-/
theorem five :
    test 5 (2:A) = 0 ∧ test 5 (-1:ℚ) = -120 ∧ test 5 (5:ℚ) = 120 := by
  refine ⟨(zeros _ _).mpr ⟨2,by decide,by norm_num⟩,?_⟩
  norm_num [test,Finset.prod_range_succ]

/--
id: F0237
from: [I0095, F0069, F0235]
keywords: [range polynomial, mixed alphabets, signed row weights]

Group a complete collection of differently weighted rows, including
the provisional range tags, by reflected representatives.
-/
theorem signed {I K : Type*} [Fintype I] [Fintype K] [DecidableEq K]
    (n : ℕ) (key : I → K) (mirrored : I → Bool) (w x : I → A) (rep : K → A)
    (members : ∀ i, x i = if mirrored i then (n:A)-1-rep (key i) else rep (key i)) :
    (∑ i, w i * test n (x i)) =
    ∑ k, (∑ i with key i = k, w i * (if mirrored i then (-1:A)^n else 1)) * test n (rep k) := by
  let c := fun i => w i * (if mirrored i then (-1:A)^n else 1)
  have eq := Sparse.grouped key c (fun k => test n (rep k))
  simp only [Fold.response,Function.comp_apply,smul_eq_mul] at eq
  refine Eq.trans (sum_congr rfl fun i _ => ?_) eq
  rw [members i]
  cases h : mirrored i <;> simp [c,h,sign,mul_assoc]

def code (a b c d : ℕ) := a+8*b+64*c+512*d

def word (r t : A) (i : ℕ) :=
  mix t (mix r ((i%8:ℕ):A) ((i/8%8:ℕ):A))
        (mix r ((i/64%8:ℕ):A) ((i/512%8:ℕ):A))

/--
id: F0238
from: [I0095, F0202, F0203]
keywords: [range polynomial, mixed alphabets, octal LUT address]

The actual little-endian LUT address for four unsigned octal digits
is sufficient for arbitrary first and second challenges. Subtracting
four before folding is the same as one subtraction at the end.
-/
theorem lookup (r t : A) (a b c d : ℕ) (ha : a < 8) (hb : b < 8) (hc : c < 8) (hd : d < 8) :
    code a b c d < 4096 ∧
    word r t (code a b c d)-4 =
      mix t (mix r ((a:A)-4) ((b:A)-4)) (mix r ((c:A)-4) ((d:A)-4)) := by
  unfold word code
  refine ⟨by omega,?_⟩
  rw [show (a+8*b+64*c+512*d)%8=a by omega,
      show (a+8*b+64*c+512*d)/8%8=b by omega,
      show (a+8*b+64*c+512*d)/64%8=c by omega,
      show (a+8*b+64*c+512*d)/512%8=d by omega]
  unfold mix
  ring

/--
id: F0239
from: [I0095, F0210, F0216]
keywords: [range polynomial, mixed alphabets, evaluation count]

Count application range evaluations and the largest allocated digit
fold vectors, excluding raw inputs, lookup tables, PCS and other work.
-/
theorem work :
    9*(171*((2:ℕ)^18-1)) = 403438077 ∧
    9*(171*((2:ℕ)^16-1)+2^2/2+2^4/2+4^2/2+4^4/2+5^2/2+5^4/2) = 100862595 ∧
    16*(4*(2:ℕ)^22 + 171*2^17) = 598*2^20 ∧
    16*(4*(2:ℕ)^21 + 171*2^15) = 427*2^19 := by decide

end Akita.Alphabet
