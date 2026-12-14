import Akita.Extraction
import Akita.Projection

/-! A set-theoretic alternative to one common center. It may consume
two branches per coordinate, with no claim on the cost of finding them. -/

namespace Akita.Fold
open Function Fintype
variable {K C : Type*} [Fintype K] [DecidableEq K] [Fintype C]

/--
id: F0040
from: [I0049, F0034, F0035]
keywords: [dense acceptance, fork extraction, neighboring branches]

Above density 1/q every slot has some pair of neighboring branches.
The pairs need not have a common center.
-/
theorem pairs_exist (ok : Finset (K → C)) (many : card (K → C) < ok.card * card C) (k : K) :
    ∃ t ∈ ok, ∃ s ∈ ok, Neighbor k t s := by
  classical
  by_contra no
  let pack : (↥ok × C) → K → C := fun p => update p.1.val k p.2
  have inj : Injective pack := by
    rintro ⟨t,u⟩ ⟨s,v⟩ eq
    change update t.val k u = update s.val k v at eq
    have off (j) (hj : j ≠ k) : t.val j = s.val j := by
      simpa [update_of_ne hj] using congrFun eq j
    have onK : t.val k = s.val k := by
      by_contra ne
      exact no ⟨t,t.property,s,s.property,off,ne⟩
    have ts : t.val = s.val := funext fun j => if hj : j = k then hj ▸ onK else off j hj
    exact Prod.ext (Subtype.ext ts) (by simpa using congrFun eq k)
  apply many.not_ge
  simpa only [card_prod, card_coe] using card_le_of_injective pack inj

variable {R X V W : Type*} [Ring R] [AddCommGroup X] [Module R X]
  [AddCommGroup V] [Module R V] [AddCommGroup W] [Module R W]

/--
id: F0041
from: [I0049, F0036, F0040]
keywords: [dense acceptance, fork extraction, fixed inner images]

Simultaneously extract fixed inner images and point-dependent
partials. The latter are fixed only within this particular fiber.
-/
theorem extract_dense (a : C → R) (units : ∀ j k, j ≠ k → IsUnit (a j - a k))
    (ok : Finset (K → C)) (many : card (K → C) < ok.card * card C)
    (z : (K → C) → X) (H : X →ₗ[R] V) (u : K → V)
    (L : X →ₗ[R] W) (e : K → W)
    (test : ∀ t ∈ ok, H (z t) = response (a ∘ t) u ∧ L (z t) = response (a ∘ t) e) :
    ∃ x : K → X, ∀ i, H (x i) = u i ∧ L (x i) = e i ∧
      ∃ t ∈ ok, ∃ s ∈ ok, Neighbor i t s ∧ z t - z s = (a (t i) - a (s i)) • x i := by
  have one (i : K) : ∃ v : X, H v = u i ∧ L v = e i ∧
      ∃ t ∈ ok, ∃ s ∈ ok, Neighbor i t s ∧ z t - z s = (a (t i) - a (s i)) • v := by
    obtain ⟨t, ht, s, hs, hn⟩ := pairs_exist ok many i
    have hu := units _ _ hn.2
    let v := (↑hu.unit⁻¹ : R) • (z t - z s)
    have eq : z t - z s = (a (t i) - a (s i)) • v := by
      unfold v
      rw [smul_smul, hu.mul_val_inv, one_smul]
    have off (j) (hj : j ≠ i) : (a ∘ t) j = (a ∘ s) j := congrArg a (hn.1 j hj)
    exact ⟨v, fork_relation H off hu eq (test t ht).1 (test s hs).1,
      fork_relation L off hu eq (test t ht).2 (test s hs).2, t, ht, s, hs, hn, eq⟩
  exact Classical.axiomOfChoice one

/--
id: F0042
from: [I0049, F0038, F0039, F0041]
keywords: [dense acceptance, fork extraction, joint source blocks]

For joint source blocks take H to be the product of inner maps
and L the projected cross-relation. The left alternative solves every
unprojected equation. The right gives two distinct weak sources with the
same inner images. No equality between their partials is used.
-/
theorem joint_extract {E A U Y : Type*} [Ring E] [AddCommGroup Y] [Module E Y]
    [Nonempty C] [Fintype U] [DecidableEq U] [Fintype A]
    (a : C → R) (units : ∀ j k, j ≠ k → IsUnit (a j - a k))
    (w : A → E) (wu : ∀ j k, j ≠ k → IsUnit (w j - w k))
    (ok : (U → A) → Finset (K → C)) (z : (U → A) → (K → C) → X)
    (H : X →ₗ[R] V) (u : K → V) (L : (U → A) → X →ₗ[R] W) (e : (U → A) → K → W)
    (r : (K → X) → U → Y)
    (spec : ∀ b x, (∀ i, L b (x i) = e b i) → response (w ∘ b) (r x) = 0)
    (test : ∀ b, ∀ t ∈ ok b, H (z b t) = response (a ∘ t) u ∧
      L b (z b t) = response (a ∘ t) (e b))
    (many : card (U → A) * card (K → C) * (card A + (card C - 1)) <
      (∑ b, (ok b).card) * card C * card A) :
    let got := fun b (x : K → X) => ∀ i, H (x i) = u i ∧ L b (x i) = e b i ∧
      ∃ t ∈ ok b, ∃ s ∈ ok b, Neighbor i t s ∧
        z b t - z b s = (a (t i) - a (s i)) • x i
    (∃ b x, got b x ∧ r x = 0) ∨ ∃ b c x y, got b x ∧ got c y ∧ x ≠ y := by
  intro got
  refine projected_dichotomy w wu r ok got ?_ many
  intro b large
  obtain ⟨x,hx⟩ := extract_dense a units _ large (z b) H u (L b) (e b) (test b)
  exact ⟨x,hx,spec b x (fun i => (hx i).2.1)⟩

end Akita.Fold
