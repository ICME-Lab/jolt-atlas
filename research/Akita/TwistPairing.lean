import Akita.TwistCertificate
import Akita.SharedFibers

/-! I0391. Reduce a scalar inner product to a shorter scalar inner product. -/
namespace Akita.TwistPairing
open Finset Module Fold TwistedChannels Suffix
noncomputable section
variable {J R F T : Type*} [Fintype J] [CommRing R] [Field F] [Algebra F R]
  {D n : ℕ} (σ : ℕ → R →+* R) (ct : R →ₗ[F] F)
  (law : ∀ m l y, σ m (σ l y) = σ (m+l) y)
  (inv : ∀ l y, ct (σ l y) = ct y)

def dot (w x : J → R) := ∑ j, w j * x j
def evalLag (c : R) (q : Fin (2*D+1) → R) := ∑ l, σ l.val c * q l
def claim (c a : R) (q : Fin (2*D+1) → R) :=
  ct (σ D a * evalLag σ c q)

include law inv in
/--
id: F2651
from: [I0391, F1605, F2617, F2642, E02761]
keywords: [adjoint, constant coefficient, twisted fold, scalar product, Frobenius]

Transporting the linear functional gives the same fold
on the mask, here with an unrestricted multiplier. -/
theorem dual (z : J → R) (x : Block D → J → R) (a : R) :
    ct (dot z (TwistedChannels.fold σ a x)) =
      ct (σ D a * TwistedChannels.read σ x z) := by
  simp only [dot,TwistedChannels.fold,response,sum_apply,Pi.smul_apply,smul_eq_mul,
    twist,mul_sum,TwistedChannels.read,map_sum]
  rw [sum_comm]
  refine sum_congr rfl fun i _ => sum_congr rfl fun j _ => ?_
  rw [← inv (D-i.val) (z j * _),map_mul (σ _),map_mul (σ _),law,law,
    Nat.sub_add_cancel (Nat.le_of_lt_succ i.isLt)]
  congr 1
  ring

include law inv in
/--
id: F2652
from: [I0391, F2617, F2651, E02761]
keywords: [recursive fold, inner product, short weight, dense mask, lag]

The two folded vectors obey the new scalar claim. -/
theorem honest (w x : Block D → J → R) (c a : R) :
    ct (dot (TwistedChannels.fold σ c w) (TwistedChannels.fold σ a x)) =
      claim σ ct c a (lag σ w x) := by
  rw [dual σ ct law inv,expand σ law]
  rfl

include inv in
/--
id: F2653
from: [I0391, F2616, F2652, E02761]
keywords: [constant coefficient, scalar discrepancy, middle lag]

Even a single false scalar forces a nonzero middle error. -/
theorem wrong (w x : Block D → J → R) (q : Fin (2*D+1) → R)
    (bad : ct (q (middle D)) ≠ ct (KnownTwist.trueDot w x)) :
    (q - lag σ w x) (middle D) ≠ 0 := by
  rw [Pi.sub_apply,diagonal]
  intro h
  exact bad ((congrArg ct (sub_eq_zero.mp h)).trans (inv D _))

variable [NeZero n] (b : Basis (Fin n) F R) (u : R)
  (power : ∀ i, b i = u^i.val) (rel : u^n = -1)
  (a : (Fin n → F) → R) (dense : ∀ v, σ D (a v) = ∑ i, v i • (u^(n-i.val)))

omit [Fintype J] in
include power rel dense in
/--
id: F2654
from: [I0391, F0945, F2091, F2207, E02761]
keywords: [negacyclic, constant coefficient, uniform mask, conditional error]

A fresh companion word loses one field unit for
any nonzero ring discrepancy including a zero divisor. -/
theorem project [Fintype F] (y : R) (ne : y ≠ 0)
    (ok : Finset (Fin n → F))
    (h : ∀ v ∈ ok, b.coord 0 (σ D (a v) * y) = 0) :
    bound (Q F) 1 ok := by
  have ex : ∃ i, b.repr y i ≠ 0 := by
    by_contra! no
    apply ne
    exact b.repr.injective (by ext i; simp [no])
  obtain ⟨i,hi⟩ := ex
  apply Reciprocals.affine 0 (fun j => -b.repr y j) i (neg_ne_zero.mpr hi)
  intro v hv
  have eq := h v hv
  rw [zero_add]
  change ∑ j, v j * (-b.repr y j) = 0
  simpa only [dense,sum_mul,smul_mul_assoc,map_sum,map_smul,
    RotatedMasks.coordinate b u power rel,smul_eq_mul] using eq

include law power rel dense in
/--
id: F2655
from: [I0391, F0534, F2617, F2652, F2653, F2654, E02761]
keywords: [interactive error, adaptive challenge, twisted pairing, recursive reduction]

For a wrong lag vector with a short-challenge loss already
bounded by L field units, the new scalar claim is true on at most
L+1 units of the independent challenge pairs. -/
theorem step [Fintype F] [DecidableEq F] [Fintype T] [DecidableEq T]
    (fixes : ∀ l y, b.coord 0 (σ l y) = b.coord 0 y)
    (w x : Block D → J → R) (q : Fin (2*D+1) → R) (c : T → R)
    (bad : Finset T) (L : ℕ) (first : bound (Q F) L bad)
    (small : ∀ t, t ∉ bad → evalLag σ (c t) (q - lag σ w x) ≠ 0)
    (ok : Finset (T × (Fin n → F)))
    (yes : ∀ p ∈ ok, claim σ (b.coord 0) (c p.1) (a p.2) q =
      b.coord 0 (dot (TwistedChannels.fold σ (c p.1) w) (TwistedChannels.fold σ (a p.2) x))) :
    bound (Q F) (L+1) ok := by
  apply Suffix.join ok bad _ _ _ first
  intro t ht
  apply project σ b u power rel a dense _ (small t ht)
  intro v hv
  have eq := yes (t,v) (mem_filter.mp hv).2
  rw [honest σ (b.coord 0) law fixes] at eq
  simp only [evalLag,Pi.sub_apply,mul_sub,sum_sub_distrib,map_sub]
  exact sub_eq_zero.mpr eq

end
end Akita.TwistPairing
