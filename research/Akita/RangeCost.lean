import Akita.Residency

/-! Local octal test. Use the previous range claim only for the
degree-eight part with the current equality factor removed. -/

namespace Akita.RangeCost
open Finset WordFold
variable {A : Type*} [Field A]

/--
id: F0267
from: [I0101, F0166]
keywords: [range polynomial, sumcheck, factor reuse]

Reuse the first and last factors to obtain the middle two with
additions only. This is a polynomial identity off the Boolean domain.
-/
theorem three (x : A) :
    let s := x*(x+1)
    let q := s*(s-12)
    Octal.test x = q*(q+(s+s)+(s+s)+12) := by
  unfold Octal.test
  dsimp only
  ring

/--
id: F0268
from: [I0101, F0207]
keywords: [range polynomial, sumcheck, zero selector]

No inverse is required for the zero selector.
-/
theorem prior [DecidableEq A] (τ u v : A) :
    let s := (1-τ)*u+τ*v
    (if τ = 0 then (s,v) else (u,(s-(1-τ)*u)/τ)) = (u,v) := by
  by_cases z : τ = 0
  · simp [z]
  simp [z,mul_div_cancel_left₀]

/--
id: F0269
from: [I0101, F0207, F0268]
keywords: [range polynomial, sumcheck, prior evaluation]

The next prior is the previous polynomial at the sampled point.
This holds before multiplying by the current equality factor.
-/
theorem step {I : Type*} [Fintype I] (τ r : A) (w x y u v : I → A) :
    (∑ i, w i * mix τ (Octal.test (mix r (x i) (y i))) (Octal.test (mix r (u i) (v i)))) =
      (1-τ) * (∑ i, w i * Octal.test (mix r (x i) (y i))) +
      τ * (∑ i, w i * Octal.test (mix r (u i) (v i))) := by
  rw [mul_sum,mul_sum,←sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  unfold mix
  ring

set_option maxHeartbeats 2500000 in
/--
id: F0270
from: [I0101, F0267]
keywords: [range polynomial, sumcheck, missing ninth sample]

The ninth sample of the unweighted range polynomial follows
from the vanishing ninth difference.
-/
theorem last (x d : A) :
    let f := fun t : A => Octal.test (x + t*d)
    f 9 = f 0 - 9*f 1 + 36*f 2 - 84*f 3 + 126*f 4 - 126*f 5 +
      84*f 6 - 36*f 7 + 9*f 8 := by
  simp only [Octal.test]
  ring

/--
id: F0271
from: [I0101, F0270]
keywords: [range polynomial, sumcheck, weighted aggregation]

The same recovery works for all pairs in a message with
arbitrary weights fixed across its nine samples.
-/
theorem aggregate {I : Type*} [Fintype I] (x d w : I → A) :
    let f := fun t : A => ∑ i, w i * Octal.test (x i + t*d i)
    f 9 = f 0 - 9*f 1 + 36*f 2 - 84*f 3 + 126*f 4 - 126*f 5 +
      84*f 6 - 36*f 7 + 9*f 8 := by
  simp only [mul_sum,←sum_add_distrib,←sum_sub_distrib]
  refine sum_congr rfl fun i _ => ?_
  have h := last (x i) (d i)
  dsimp only at h
  rw [h]
  ring

/--
id: F0272
from: [I0101, F0271]
keywords: [range polynomial, sumcheck, equality factor]

The original range test is degree eight. The current equality
factor can raise this to nine and invalidate the same recovery rule.
-/
theorem wrong_stage :
    let f := fun t : ℚ => t * Octal.test t
    f 9 ≠ f 0 - 9*f 1 + 36*f 2 - 84*f 3 + 126*f 4 - 126*f 5 +
      84*f 6 - 36*f 7 + 9*f 8 := by
  norm_num [Octal.test]

/--
id: F0273
from: [I0101, F0216, F0271]
keywords: [range polynomial, sumcheck, histogram cost]

Reconstruct the prior once per slab from its small histogram.
Count polynomial evaluations in the application only.
-/
theorem amount :
    let pairs := 4*((2:ℕ)^22-2^14)
    let saved := pairs - 4*2048
    pairs = 16711680 ∧ saved = 16703488 ∧
      151013628-saved = 134310140 := by decide

end Akita.RangeCost
