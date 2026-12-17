import Akita.KeyWindow

/-! I0625. Undo a static column scale inside a post-write read.
The innovation arithmetic and its scalar amplitude constraints stay fixed. -/
namespace Akita.ChannelScale
open Finset DirectQuery SquaredRadius WideDirection
variable {I : Type*} [Fintype I]

/--
id: F4263
from: [I0625, F4254]
keywords: [channel gain, read scale, value precision, stabilizer]

At state gain 16, one head can use a different positive scale t per
column. The ratio uses the same factor a as the weighted read.
The shared factor sqrt 128 cancels on both sides.
-/
theorem physical (M G t a l : ℝ) (hm : 0 < M) (hg : 0 < G) (ht : 0 < t)
    (fit : a*t=64*G) :
    a*l/(M*1024*G) = l/(M*16*t) := by
  field_simp
  linear_combination 16 * l * fit

/--
id: F4264
from: [I0625, F2865, F4261]
keywords: [weighted energy, column scale, contractive query, Gated DeltaNet]

Use the sum of squared factors. Replacing each factor by the maximum
would forfeit the advantage of a few exceptional value columns.
-/
theorem weighted (a l : Head) (M : ℤ) (q : I → ℝ) (state : Fin 128 → I → ℝ)
    (unit : DeltaEnergy.sq q ≤ 1)
    (bound : ∀ i, DeltaEnergy.sq (state i) ≤ 4646000^2)
    (read : ∀ i, (l i : ℝ) = M*Readback.dot q (state i))
    (price : (M*4646000)^2*energy a ≤ QueryRadius.upper) :
    energy (fun i => a i*l i) ≤ QueryRadius.upper := by
  have each (i : Fin 128) : (a i*l i)^2 ≤ (M*4646000)^2*(a i)^2 := by
    have b := (WindowEnvelope.direction q (state i) unit).trans (bound i)
    have h : ((a i:ℝ)*l i)^2 ≤ ((M:ℝ)*4646000)^2*(a i:ℝ)^2 := by
      rw [read, mul_pow, mul_pow, mul_pow, mul_comm ((a i:ℝ)^2)]
      exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left b (sq_nonneg _)) (sq_nonneg _)
    exact_mod_cast h
  unfold energy at price ⊢
  rw [mul_sum] at price
  exact (sum_le_sum fun i _ => each i).trans price

/--
id: F4265
from: [I0625, F4156, F4264]
keywords: [mixed precision, normalization, direct query, uniqueness, energy, stabilizer]

Once energy is priced separately there is no prefix multiplier in
the stabilizer bound. Conditional on the physical read and prior
state this gives an internal, unique divisor and a signed word.
-/
theorem direct (a l : Head) (M G : ℤ) (q : I → ℝ) (state : Fin 128 → I → ℝ)
    (hm : 65536*257 ≤ M) (hg : 1 ≤ G) (stabilizer : M*G ≤ QueryRadius.budget)
    (unit : DeltaEnergy.sq q ≤ 1)
    (bound : ∀ i, DeltaEnergy.sq (state i) ≤ 4646000^2)
    (read : ∀ i, (l i : ℝ) = M*Readback.dot q (state i))
    (price : (M*4646000)^2*energy a ≤ QueryRadius.upper) :
    ∃ c : Certificate 128, c.x = (fun i => a i*l i) ∧ c.E = eps M G ∧ c.A = A ∧
      ∀ r : Certificate 128, r.x = (fun i => a i*l i) → r.E = eps M G → r.A = A →
        r.p.d = c.p.d ∧ r.h = c.h ∧ 65536 < r.p.d ∧ r.p.d ≤ 2^39 ∧
        0 < r.p.k ∧ r.p.k ≤ 23 ∧ (SparseDirection.support r.h).card = 0 := by
  exact QueryRadius.direct _ M 1 G hm le_rfl hg (by simpa using stabilizer) (weighted a l M q state unit bound read price)

/--
id: F4266
from: [I0625, E04463]
keywords: [static scale, radius, static allocation, clock mantissa, exponent window]

Sufficient tests at the largest possible mantissa cover every read
of the same head. The lower radius is used at the other endpoint.
-/
theorem plan (R G s : ℤ) (a : Head) (range : 257 ≤ s ∧ s ≤ 511)
    (hr : 128 ≤ R) (hg : 1 ≤ G)
    (cap : 512*511*R*G ≤ QueryRadius.budget)
    (price : (512*511*R*4646000)^2*energy a ≤ QueryRadius.upper) :
    65536*257 ≤ 512*s*R ∧ 512*s*R*G ≤ QueryRadius.budget ∧
      (512*s*R*4646000)^2*energy a ≤ QueryRadius.upper := by
  have up : 512*s*R ≤ 512*511*R := mul_le_mul_of_nonneg_right (by omega) (by omega)
  have lo : 65536*257 ≤ 512*s*R := by
    have h := mul_le_mul range.1 hr (by decide) (by omega)
    linarith only [h]
  refine ⟨lo,(mul_le_mul_of_nonneg_right up (by omega)).trans cap,?_⟩
  exact (mul_le_mul_of_nonneg_right
    (pow_le_pow_left₀ (by omega) (show 512*s*R*4646000 ≤ 512*511*R*4646000 by omega) 2)
    (sum_nonneg fun _ _ => sq_nonneg _)).trans price

/--
id: F4267
from: [I0625, F4266]
keywords: [column budget, quantization scales, squared amplitudes, query radius]

For each pair R and L below, every positive G through 1170 is covered
and L is the largest permitted integer cost under this sufficient test.
-/
theorem capacities (R L G : ℤ) (hg : 1 ≤ G ∧ G ≤ 1170)
    (size : (R,L) ∈ ([(896,136),(832,158),(768,185),(704,220),(640,267),
      (512,417),(448,545),(384,742),(256,1669),(224,2181),(128,6679)] : List (ℤ × ℤ))) :
    128 ≤ R ∧ 512*511*R*G ≤ QueryRadius.budget ∧
    (512*511*R*4646000)^2*L ≤ QueryRadius.upper ∧
    QueryRadius.upper < (512*511*R*4646000)^2*(L+1) := by
  simp only [List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at size
  unfold QueryRadius.upper QueryRadius.budget
  rcases size with h|h|h|h|h|h|h|h|h|h|h <;> obtain ⟨rfl,rfl⟩ := h <;> norm_num <;> omega

end Akita.ChannelScale
