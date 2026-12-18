import Akita.WordOutput

/-! I0650. Apply the old head Gram test to shifted outputs. -/
namespace Akita.ScaledGram
open Finset HeadDirectory WordOutput AffineChannels
variable {I : Type*} [Fintype I]

/--
id: F4467
from: [I0650, F3786, E04649]
keywords: [QKV, scaled half tie, norm of diagonal, rounding radius]

At different channel precisions only the squared length of the scale
vector matters for this bound on the joint rounding error.
-/
theorem error (x c : Head) (b : ℤ) (price : HeadDirectory.sq c ≤ (2*b)^2) :
    HeadDirectory.sq (fun i => c i * (65536*digit (x i)-x i)) ≤ (65536*b)^2 := by
  have t : HeadDirectory.sq (fun i => c i * (65536*digit (x i)-x i)) ≤ HeadDirectory.sq c * 32768^2 := by
    unfold HeadDirectory.sq
    rw [sum_mul]
    apply sum_le_sum
    intro i _
    rw [mul_pow]
    apply mul_le_mul_of_nonneg_left _ (sq_nonneg _)
    have h : |65536*digit (x i)-x i| ≤ 32768 := by
      unfold digit; rw [abs_le]; omega
    simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) h 2
  exact (t.trans (mul_le_mul_of_nonneg_right price (sq_nonneg _))).trans (by ring_nf; exact le_rfl)

/--
id: F4468
from: [I0650, F3786]
keywords: [head radius, integer triangle inequality, projection, error]

An integer certificate for the sum of two vectors avoids real roots.
-/
theorem add (x e y : Head) (a b : ℤ) (ha : 0 ≤ a) (hb : 0 ≤ b)
    (h : HeadDirectory.sq x ≤ (65536*a)^2) (q : HeadDirectory.sq e ≤ (65536*b)^2)
    (eq : ∀ i, 65536*y i=x i+e i) : HeadDirectory.sq y ≤ (a+b)^2 := by
  have k : (∑ i, x i*e i)^2 ≤ HeadDirectory.sq x * HeadDirectory.sq e := sum_mul_sq_le_sq_mul_sq univ x e
  have v : 0 ≤ HeadDirectory.sq e := sum_nonneg fun _ _ => sq_nonneg _
  have z := k.trans (mul_le_mul h q v (sq_nonneg _))
  have c : ∑ i, x i*e i ≤ (65536*a)*(65536*b) := by
    nlinarith only [z,mul_nonneg ha hb]
  have u : 65536^2 * HeadDirectory.sq y = HeadDirectory.sq x + HeadDirectory.sq e + 2 * ∑ i, x i * e i := by
    unfold HeadDirectory.sq
    rw [mul_sum,mul_sum,←sum_add_distrib,←sum_add_distrib]
    exact sum_congr rfl fun i _ => by rw [← mul_pow,eq]; ring
  nlinarith only [u,c,h,q]

/--
id: F4469
from: [I0650, F2800, F3785, F4467, F4468, E04649]
keywords: [Qwen3-4B-Instruct-2507, root directory, registered Gram matrix, mixed precision]

Use the Gram matrix of the effective weight rows cᵢWᵢ before rounding
but round at the shorter, unscaled projection. The original grid covers
the resulting normalized head under the two scalar tests.
-/
theorem covers (x : I → ℤ) (w : Fin 128 → I → ℤ) (c : Head) (L C a b h : ℤ)
    (hx : dot x x ≤ L^2) (hc : 0 ≤ C)
    (hw : (∑ i, ∑ j, (dot (fun t => c i*w i t) (fun t => c j*w j t))^2) ≤ C^2)
    (ha : 0 ≤ a) (hb : 0 ≤ b) (fit : L^2*C ≤ (65536*a)^2)
    (price : HeadDirectory.sq c ≤ (2*b)^2) (small : 32*(a+b)^2+4295 < (16776961:ℤ)^2)
    (root : h^2 ≤ 32*HeadDirectory.sq (fun i => c i*digit (dot x (w i)))+4295) :
    128*h ≤ 2147450881 ∧ ∃ j : ℕ, j ≤ 14 ∧ MassGrid.bandFits (128*h) (2^j) := by
  have t := projected x (fun i j => c i*w i j) L C hx hc hw
  have er := error (fun i => dot x (w i)) c b price
  have limit := add (fun i => dot x (fun j => c i*w i j))
    (fun i => c i * (65536*digit (dot x (w i))-dot x (w i))) (fun i => c i*digit (dot x (w i))) a b ha hb (t.trans fit) er (by
    intro i
    have e : dot x (fun j => c i*w i j)=c i*dot x (w i) := by
      unfold dot
      rw [mul_sum]
      exact sum_congr rfl fun _ _ => by ring
    dsimp only
    rw [e]
    ring)
  have top : h < 16776961 := by nlinarith only [root,limit,small]
  exact ⟨by omega,RootGrid.cover _ (by omega)⟩

end Akita.ScaledGram
