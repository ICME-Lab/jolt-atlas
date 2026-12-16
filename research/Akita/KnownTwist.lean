import Akita.ShortKernelGrid

/-! I0386. Condition on a registered known source. Keep the
mass of large honest responses separate from the kernel cutoff. -/
namespace Akita.KnownTwist
open Finset Module Fold TwistedChannels ShortKernelGrid
noncomputable section
variable {p m D : ℕ} {E R B J V I T : Type*} [Fact p.Prime]
  [CommRing R] [CharP R p] [Field E] [CharP E p] [Fintype J]
  [AddCommGroup V] [Module R V]
local instance : Algebra (ZMod p) E := ZMod.algebra E p

/--
id: F2631
from: [I0386, F0010, F2071, E02744]
keywords: [row contraction, split component, fixed residual, conditional error]

An earlier independent row challenge can be counted
entirely in the component witnessing one original discrepancy. -/
theorem row [Fintype T] [Fintype I] [DecidableEq I]
    (π : R →+* E) (a : T → R) (units : ∀ j k, j≠k → IsUnit (a j-a k))
    (v w : I → R) (bad : π ∘ v ≠ π ∘ w)
    (ok : Finset (I → T)) (eq : ∀ t ∈ ok, π (response (a ∘ t) v)=π (response (a ∘ t) w)) :
    ok.card*Fintype.card T ≤ Fintype.card (I → T) := by
  apply collision_count (π ∘ a) _ bad ok
  · intro t ht
    simpa [response,Function.comp_def,map_sum] using eq t ht
  intro j k ne
  simpa using (units j k ne).map π

omit [Fintype J] in
/--
id: F2632
from: [I0386, F2131, F2619, E02744]
keywords: [known source, unequal caps, short kernel, inner image]

The adversarial cap and the bound used for the known
honest response need not coincide. -/
theorem same (H : (J → R) →ₗ[R] V) (size : (J → R) → ℕ)
    (sub : ∀ x y, size (x-y) ≤ size x+size y)
    {M N : ℕ} (no : SharedSecant.Clean H size (M+N)) {x y : J → R}
    (hx : size x ≤ M) (hy : size y ≤ N) (h : H x=H y) : x=y := by
  apply sub_eq_zero.mp
  exact no _ (by rw [map_sub,h,sub_self]) ((sub _ _).trans (Nat.add_le_add hx hy))

def trueDot (w x : Block D → J → R) := ∑ i, ∑ j, w i j*x i j

/--
id: F2633
from: [I0386, F2616, F2627, E02744]
keywords: [middle lag, false claim, field factor, Frobenius injectivity]

A false application value in the chosen factor makes
the middle error coefficient nonzero there. -/
theorem wrong (π : R →+* E) (w x : Block D → J → R) (v : R)
    (bad : π v≠π (trueDot w x)) (q : Fin (2*D+1) → R)
    (mid : q (middle D)=iterateFrobenius R p D v) :
    π ((q-lag (fun j => iterateFrobenius R p j) w x) (middle D)) ≠ 0 := by
  rw [Pi.sub_apply,mid,diagonal,map_sub,π.map_iterateFrobenius,π.map_iterateFrobenius]
  exact sub_ne_zero.mpr ((iterateFrobenius E p D).injective.ne bad)

/--
id: F2634
from: [I0386, F2617, F2633, E02744]
keywords: [lag residual, exact response, Frobenius shifts, linearized polynomial]

Once the submitted vector is identified with the true fold,
the exact reading forces a zero of the lag error polynomial. -/
theorem residual (w x : Block D → J → R) (c : R)
    (q : Fin (2*D+1) → R)
    (eq : TwistedChannels.read (fun j => iterateFrobenius R p j) x (TwistedChannels.fold (fun j => iterateFrobenius R p j) c w) =
      ∑ i, iterateFrobenius R p i.val c*q i) :
    (∑ i, iterateFrobenius R p i.val c * (q-lag (fun j => iterateFrobenius R p j) w x) i)=0 := by
  have law (a b : ℕ) (y : R) :
      iterateFrobenius R p a (iterateFrobenius R p b y)=iterateFrobenius R p (a+b) y := by
    simp only [iterateFrobenius_def,pow_add,← pow_mul]
    rw [mul_comm]
  simp only [Pi.sub_apply,mul_sub,sum_sub_distrib,← eq]
  exact sub_eq_zero.mpr (expand _ law w x c)

/--
id: F2635
from: [I0386, F2619, F2629, F2632, F2633, F2634, E02744]
keywords: [short challenge, known weights, size exceptions, conditional soundness]

For exact image and lag tests, every wrong fixed value in
one component is caught outside the pivot allowance and
the explicitly charged exceptional set. -/
theorem count [Fintype E] [Fintype B] [Nonempty B]
    (d : B → ℤ) (inj : Function.Injective d) (near : Near p d)
    (r : ZMod p) (root : r^2= -1) (b : Basis (Fin m) (ZMod p) E)
    (π : R →+* E) (c : Word m B → R) (component : ∀ t, π (c t)=project b r d t)
    (w x : Block D → J → R) (v : R) (bad : π v≠π (trueDot w x))
    (q : Fin (2*D+1) → R) (mid : q (middle D)=iterateFrobenius R p D v)
    (H : (J → R) →ₗ[R] V) (size : (J → R) → ℕ)
    (sub : ∀ a b, size (a-b) ≤ size a+size b)
    (M N : ℕ) (no : SharedSecant.Clean H size (M+N))
    (ok ex : Finset (Word m B)) (z : Word m B → J → R)
    (known : ∀ t ∈ ok, t ∉ ex → size (TwistedChannels.fold (fun j => iterateFrobenius R p j) (c t) w) ≤ N)
    (check : ∀ t ∈ ok, size (z t) ≤ M ∧
      H (z t)=H (TwistedChannels.fold (fun j => iterateFrobenius R p j) (c t) w) ∧
      TwistedChannels.read (fun j => iterateFrobenius R p j) x (z t)=∑ i, iterateFrobenius R p i.val (c t)*q i) :
    ok.card ≤ Fintype.card B ^ (2*(2*D)) + ex.card := by
  classical
  have small : (ok \ ex).card ≤ Fintype.card B ^ (2*(2*D)) := by
    apply ShortKernelGrid.bound d inj near r root b π c component _ _ (wrong π w x v bad q mid)
    intro t ht
    obtain ⟨ho,he⟩ := mem_sdiff.mp ht
    obtain ⟨sz,hz,eq⟩ := check t ho
    rw [same H size sub no sz (known t ho he) hz] at eq
    exact residual w x _ q eq
  have le := card_le_card (show ok ⊆ (ok \ ex) ∪ ex from by
    intro t ht
    by_cases h : t ∈ ex
    · exact mem_union_right _ h
    exact mem_union_left _ (mem_sdiff.mpr ⟨ht,h⟩))
  exact le.trans ((card_union_le ..).trans (Nat.add_le_add_right small _))

end
end Akita.KnownTwist
