import Akita.RatioGrid

/-! I0686. Transport exact scores, canonical directions and their real
distortion to a uniform grid. -/
namespace Akita.RatioTransport
open Finset RatioDirection RatioGrid RatioScale
variable {I : Type} [Fintype I] {m : I → ℤ} {P Q : ℤ}

/--
id: F4786
from: [I0686, F4782, E04854, E04855]
keywords: [zero padding, repeated sums, local cost, multiplicity]

Every two-input local cost vanishing at the double zero sums
with its prescribed multiplicity, including over the reals.
-/
theorem sumRep {T : Type*} [AddCommMonoid T] (e : Cover m P Q)
    (x h : I → ℤ) (f : ℤ → ℤ → T) (zero : f 0 0=0) :
    ∑ j, f (rep e x j) (rep e h j) = ∑ i, e.n i • f (x i) (h i) := by
  simp [Slot,Fintype.sum_sum_type,Fintype.sum_sigma,rep,zero]

/--
id: F4787
from: [I0686, F4782, F4786, E04854]
keywords: [virtual width, squared norm, grid energy, score numerator]

The replicated dot product and the two squared norms acquire
known integer factors.
-/
theorem moments (e : Cover m P Q) (x h : I → ℤ) :
    num (src e x) (rep e h) = e.D*e.C*num x (out m h) ∧
    RatioDirection.norm (rep e h)=e.D*RatioDirection.norm (out m h) ∧
    RatioDirection.norm (src e x)=e.D*e.C^2*RatioDirection.norm x := by
  have sc (f : ℤ → ℤ → ℤ) (u v : I → ℤ) (zero : f 0 0=0) :
      ∑ j, f (rep e u j) (rep e v j) = ∑ i, e.D*(m i)^2*f (u i) (v i) := by
    rw [sumRep _ _ _ _ zero]
    simp only [nsmul_eq_mul,e.counts]
  unfold num RatioDirection.norm src
  refine ⟨?_,?_,?_⟩
  · rw [sc (fun a b => a*b) (out e.c x) h (by decide)]
    simp only [out,mul_sum]
    refine sum_congr rfl fun i _ => ?_
    rw [← e.step i]
    ring
  · rw [sc (fun a _ => a^2) h h (by decide),mul_sum]
    exact sum_congr rfl fun i _ => by unfold out; ring
  · rw [sc (fun a _ => a^2) (out e.c x) (out e.c x) (by decide),mul_sum]
    refine sum_congr rfl fun i _ => ?_
    unfold out
    rw [← e.step i]
    ring

/--
id: F4788
from: [I0686, F4784, F4785, F4787, E04854, E04855]
keywords: [rational target, product grid, certificate equivalence, scale transformation]

The original integer certificate and the certificate on copies
are equivalent. No divisibility of the returned fraction is required.
-/
theorem equivalent (e : Cover m P Q) (x h : I → ℤ) (p q : ℤ) (hq : 0 < Q) :
    admissible m x h P Q p q ↔ cert (src e x) (rep e h) e.R (e.C*p) q := by
  have a := moments e x h
  have pair : q*Q*num x (out m h)=p*(P+Q*RatioDirection.norm (out m h)) ↔
      q*num (src e x) (rep e h)=e.C*p*den e.R (rep e h) := by
    rw [a.1,den,a.2.1]
    constructor
    · intro w
      apply mul_left_cancel₀ hq.ne'
      linear_combination e.D*e.C*w-e.C*p*e.radius
    · intro w
      apply mul_left_cancel₀ (mul_pos e.posD e.posC).ne'
      linear_combination Q*w+e.C*p*e.radius
  constructor
  · rintro ⟨hp,pos,eq,n⟩
    refine ⟨mul_pos e.posC hp,pos,pair.mp eq,?_⟩
    rw [RatioGrid.nearest _ _ _ _ hp,n]
  · rintro ⟨hp,pos,eq,n⟩
    have pp := pos_of_mul_pos_right hp e.posC.le
    refine ⟨pp,pos,pair.mpr eq,cancel e ?_⟩
    rw [← RatioGrid.nearest _ _ _ _ pp,n]

/--
id: F4789
from: [I0685, I0686, F4773, F4786, E04854]
keywords: [relative distortion, channel resolution, loss transfer, Euclidean norm]

Each squared discrepancy on the original grid is multiplied by
the same positive D. No learned gain or channel distribution is needed.
-/
theorem error (e : Cover m P Q) (x h : I → ℤ) (a : ℝ) (ha : 0 < a) :
    loss (src e x) (rep e h) (e.C*a) = e.D*loss x (out m h) a := by
  have cp : (0:ℝ) < e.C := by exact_mod_cast e.posC
  unfold loss src
  rw [sumRep e (out e.c x) h (fun u v => ((u:ℝ)/(e.C*a)-v)^2) (by simp),mul_sum]
  refine sum_congr rfl fun i _ => ?_
  have ct : (e.n i:ℝ)=e.D*(m i:ℝ)^2 := by exact_mod_cast e.counts i
  have prod : (e.c i:ℝ)*m i=e.C := by exact_mod_cast e.step i
  rw [nsmul_eq_mul,ct]
  unfold out
  push_cast
  field_simp
  rw [← prod]
  ring

end Akita.RatioTransport
