import Akita.KnownTwist

/-! I0387. Average energy of every twisted coordinate.
Use evaluation at a root and at its inverse. -/
namespace Akita.TwistEnergy
open Finset
noncomputable section
variable {I T N F : Type*} [Field F] [Fintype I] [DecidableEq I] [Fintype T]
  [Fintype N] [DecidableEq N] {S : ℕ}

def Orth (a b : T → I → F) (q : F) :=
  ∀ i j, (∑ t, a t i*b t j) = if i=j then q else 0

def dot (a b : I → F) := ∑ i, a i*b i

/--
id: F2636
from: [I0387, F0809, F0811, E02748]
keywords: [second moment, orthogonality, diagonal covariance, contraction]

Diagonal paired second moments transport through arbitrary
linear readings, with no independence of the output rows. -/
theorem contract {a b : T → I → F} {q : F} (h : Orth a b q) (x y : I → F) :
    (∑ t, dot (a t) x*dot (b t) y) = q*dot x y := by
  simp only [dot,sum_mul_sum]
  rw [sum_comm,mul_sum]
  refine sum_congr rfl fun i _ => ?_
  rw [sum_comm]
  have f (j : I) : (∑ t, a t i*x i*(b t j*y j)) =
      (if i=j then q else 0)*(x i*y j) := by
    rw [← h,sum_mul]
    exact sum_congr rfl fun t _ => by ring
  simp_rw [f]
  simp [ite_mul]

def powers (S : ℕ) (z : F) (n : Fin S) := z^n.val

omit [Fintype I] in
/--
id: F2637
from: [I0387, F2067, E02745, E02748]
keywords: [geometric sum, distinct frequencies, root of unity, inverse powers]

Distinct frequencies with the same nonzero S-th power
give zero cross terms. -/
theorem chars (r : I → F) (inj : Function.Injective r) {d : F}
    (nz : d≠0) (pow : ∀ i, r i^S=d) :
    Orth (fun n i => powers S (r i) n) (fun n i => powers S (r i)⁻¹ n) (S:F) := by
  intro i j
  by_cases s : S=0
  · subst S
    simp
  have n (k) : r k≠0 := fun h => nz (by rw [← pow k,h,zero_pow s])
  simp only [powers,← mul_pow]
  rw [Fin.sum_univ_eq_sum_range (fun k => (r i*(r j)⁻¹)^k)]
  by_cases h : i=j
  · subst j
    simp [n]
  rw [if_neg h]
  have ne : r i * (r j)⁻¹ ≠ 1 := by
    rw [← div_eq_mul_inv,ne_eq,div_eq_one_iff_eq (n j)]
    exact inj.ne h
  apply (mul_eq_zero.mp (show (∑ k ∈ range S, (r i*(r j)⁻¹)^k)*(r i*(r j)⁻¹-1)=0 by
    rw [geom_sum_mul,mul_pow,inv_pow,pow,pow,mul_inv_cancel₀ nz,sub_self])).resolve_right
  exact sub_ne_zero.mpr ne

def signal (c : Fin S → F) (r : I → F) (i : I) := dot c (powers S (r i))

omit [Fintype I] in
/--
id: F2638
from: [I0387, F2636, F2637, E02748]
keywords: [shared random word, Frobenius conjugates, covariance, spectral energy]

One word at several distinct roots still has diagonal
second moments there, with a factor S. -/
theorem transformed {c : T → Fin S → F} {q : F} (h : Orth c c q)
    {r : I → F} (inj : Function.Injective r) {d : F} (nz : d≠0) (pow : ∀ i, r i^S=d) :
    Orth (fun t => signal (c t) r) (fun t => signal (c t) (fun i => (r i)⁻¹)) (q*S) := by
  intro i j
  unfold signal
  rw [contract h]
  change q*(∑ n, powers S (r i) n * powers S (r j)⁻¹ n) = _
  rw [chars r inj nz pow i j]
  simp [mul_ite]

/--
id: F2639
from: [I0387, F2637, E02748]
keywords: [Parseval, negacyclic evaluation, geometric sequence, coefficient energy]

The same character identity applies to a scaled list of
powers of any primitive S-th root. -/
theorem fourier (u v : F) (hu : u≠0) (vpow : v^S=1)
    (inj : Function.Injective (powers S v)) :
    Orth (fun n : Fin S => powers S (u*v^n.val))
      (fun n : Fin S => powers S (u*v^n.val)⁻¹) (S:F) := by
  intro i j
  have freq (l : Fin S) : powers S v l^S=1 := by
    unfold powers
    rw [← pow_mul,mul_comm,pow_mul,vpow,one_pow]
  calc
    _ = (∑ n : Fin S, powers S (powers S v i) n*powers S (powers S v j)⁻¹ n)*
        (u^i.val*(u^j.val)⁻¹) := by
      rw [sum_mul]
      refine sum_congr rfl fun n _ => ?_
      simp only [powers,mul_pow,inv_pow,← pow_mul]
      rw [Nat.mul_comm n.val i.val,Nat.mul_comm n.val j.val]
      simp only [mul_inv_rev]
      ring
    _ = _ := by
      rw [chars (powers S v) inj one_ne_zero freq i j]
      by_cases h : i=j
      · simp [h,pow_ne_zero _ hu]
      simp [h]

def bin (r : N → I → F) (w : I → Fin S → F) (c : Fin S → F) (n : N) :=
  dot (signal c (r n)) (fun i => dot (powers S (r n i)) (w i))

omit [DecidableEq N] in
/--
id: F2640
from: [I0387, F2617, F2636, F2638, F2639, E02745, E02748]
keywords: [Frobenius fold, shared signs, average squared norm, twisted channels]

The joint spectral second moment includes no factor counting
the number of chunks beyond their actual source energy. -/
theorem energy {c : T → Fin S → F} {q : F} (h : Orth c c q)
    (r : N → I → F)
    (inj : ∀ n, Function.Injective (r n))
    (pow : ∀ n i, r n i^S= -1)
    (basis : ∀ i, Orth (fun n => powers S (r n i)) (fun n => powers S (r n i)⁻¹) (S:F))
    (w : I → Fin S → F) :
    (∑ n, ∑ t, bin r w (c t) n*bin (fun a b => (r a b)⁻¹) w (c t) n) =
      q*S*((S:F)*∑ i, dot (w i) (w i)) := by
  have atBin (n : N) : (∑ t, bin r w (c t) n*bin (fun a b => (r a b)⁻¹) w (c t) n) =
      q*S*∑ i, dot (powers S (r n i)) (w i) * dot (powers S (r n i)⁻¹) (w i) :=
    contract (transformed h (inj n) (neg_ne_zero.mpr one_ne_zero) (pow n)) _ _
  simp_rw [atBin]
  rw [← mul_sum,sum_comm]
  apply congrArg (fun x => q*S*x)
  rw [mul_sum]
  exact sum_congr rfl fun i _ => contract (basis i) _ _

end
end Akita.TwistEnergy
