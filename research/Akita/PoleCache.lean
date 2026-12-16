import Akita.MixedPoles

/-! I0440. The mixed-probe circuit can fill both honest tables with
small differences, or substitute two short caches per table. -/
namespace Akita.PoleCache
variable {F : Type*} [Field F]

/--
id: F2996
from: [I0440, I0437, E03053]
keywords: [quadratic denominator, finite difference, gap table, recurrence]

Two running sums give every product of shifted denominators.
-/
theorem quadratic (a b : F) (d step : ℕ → F)
    (d0 : d 0 = a*b) (s0 : step 0 = 1-a-b)
    (run : ∀ n, d (n+1) = d n + step n)
    (diff : ∀ n, step (n+1) = step n + 2) (n : ℕ) :
    d n = (a-n)*(b-n) ∧ step n = 1-a-b+2*n := by
  induction n with
  | zero => simp [d0, s0]
  | succ i ih =>
    rw [run, diff, ih.1, ih.2, Nat.cast_add, Nat.cast_one]
    constructor <;> ring

/--
id: F2997
from: [I0440, F2979, E03053]
keywords: [affine operand, extension field, product sumcheck, finite difference]

At the last projection only one table seed requires multiplication.
-/
theorem offset (a b c ρ : F) (r : ℕ → F)
    (init : r 0 = ρ*(a+b-c)) (step : ∀ i, r (i+1) = r i - ρ)
    (n : ℕ) : r n = ρ*(a+b-c-n) := by
  induction n with
  | zero => simp [init]
  | succ i ih =>
    rw [step, ih, Nat.cast_add, Nat.cast_one]
    ring

/--
id: F2998
from: [I0440, F2979, E03080]
keywords: [two digit address, quadratic denominator, small cross term, affine offset]

Two short tables per function suffice with one cross term.
-/
theorem split (a b c ρ l h : F) :
    (a-(l+512*h))*(b-(l+512*h)) =
      (a-l)*(b-l) + ((a-512*h)*(b-512*h)-a*b) + 1024*l*h ∧
    ρ*(a+b-c-(l+512*h)) = ρ*(a+b-c-l) - (512*ρ)*h := by
  constructor <;> ring

/--
id: F2999
from: [I0440, E03080]
keywords: [seventeen bit gap, cross term, signed lift, table indices]

The only integer product added per split denominator fits in 27 bits.
-/
theorem indices (g : ℕ) (ok : g < 2^17) :
    g%512 + 512*(g/512) = g ∧ g%512 < 512 ∧ g/512 < 256 ∧
    1024*(g%512)*(g/512) < 2^27 := by
  have h : g/512 ≤ 255 := by omega
  have l : g%512 ≤ 511 := by omega
  refine ⟨Nat.mod_add_div g 512, by omega, by omega, ?_⟩
  exact lt_of_le_of_lt (Nat.mul_le_mul (Nat.mul_le_mul_left 1024 l) h) (by decide)

/--
id: F3000
from: [I0440, F2982, E03080]
keywords: [extension products, multiplication count, cached denominator, fixed seeds]

Count two seed products even if each block rebuilds both tables.
-/
theorem ledger (m : ℕ) (hm : 2 ≤ m) :
    let n := 4*m
    let control := 6*(n-1)+(19*m-9)
    let cached := 3*(n-1)+n+4*(n/2)+6*(n/2-1)+2
    cached+(7*m-8) = control ∧ cached < control := by
  dsimp only
  omega

/--
id: F3001
from: [I0440, I0152, I0201, E03078]
keywords: [communication, paired poles, fraction root, weighted quadratic, omitted endpoints]

Replacing a fraction descent by one deeper product descent and sending
the first children at the root leaves the block communication unchanged.
-/
theorem wire (b : ℕ) (hb : 2 ≤ b) :
    let common := 4 + ∑ d ∈ Finset.range (b-1), (2*(d+1)-1+4)
    let control := common + (2*(b-1)-1+4)
    let mixed := common + (2*b-1+2)
    control = mixed ∧ mixed = b*b+4*b+2 := by
  have s (n : ℕ) : (∑ d ∈ Finset.range n, (2*(d+1)-1+4)) = n*n+4*n := by
    induction n with
    | zero => simp
    | succ i ih =>
      rw [Finset.sum_range_succ, ih]
      rw [show 2*(i+1)-1+4 = 2*i+5 by omega]
      ring
  dsimp only
  rw [s]
  obtain ⟨k,rfl⟩ := Nat.exists_eq_add_of_le hb
  rw [show 2+k-1 = k+1 by omega]
  constructor
  · omega
  · rw [show 2*(2+k)-1+2 = 2*k+5 by omega]
    ring

end Akita.PoleCache
