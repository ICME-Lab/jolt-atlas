import Akita.Fold

/-! A proposed paired draw. Source openings, commitments and responses
remain distinct. The calculation below uses a common block index, a common
challenge action, and one slot per block within each response. It does not
construct a fork from an accepting cryptographic transcript. -/

namespace Akita.Fold
open LinearMap
variable {R I X Y W : Type*} [Ring R] [Fintype I]
  [AddCommGroup X] [Module R X] [AddCommGroup Y] [Module R Y]
  [AddCommGroup W] [Module R W]

/--
id: F0019
from: [I0043, F0005]
keywords: [paired responses, Fold, affine residual]

The two responses directly test the folded residual. The known offset
can vary across blocks, including at the final, partially filled block.
-/
theorem paired_residual (F : X →ₗ[R] W) (G : Y →ₗ[R] W) (k : I → W)
    (x : I → X) (y : I → Y) (c : I → R) :
    G (response c y) - F (response c x) - response c k =
      response c (fun i => G (y i) - F (x i) - k i) := by
  simp only [response, map_sum, map_smul, smul_sub, Finset.sum_sub_distrib]

/--
id: F0020
from: [I0043, F0008, F0019]
keywords: [paired responses, Fold, unit difference fork]

A unit-difference fork isolates the two components at the same slot.
The two response differences must correspond to the authenticated sources.
Each pair of branches must give the exact projected vector equations.
-/
theorem paired_fork (F : X →ₗ[R] W) (G : Y →ₗ[R] W) (k : I → W) {c d : I → R} {i : I}
    (same : ∀ j, j ≠ i → c j = d j) (unit : IsUnit (c i - d i))
    {s s' x : X} {t t' y : Y}
    (sx : s - s' = (c i - d i) • x) (ty : t - t' = (c i - d i) • y)
    (hc : G t - F s = response c k) (hd : G t' - F s' = response d k) :
    G y - F x = k i := by
  apply unit.smul_left_cancel.mp
  rw [smul_sub, ← map_smul, ← map_smul, ← ty, ← sx, map_sub, map_sub,
    sub_sub_sub_comm, hc, hd, response_sub c d i same]

/--
id: F0021
from: [I0043, F0010, F0019]
keywords: [paired responses, Fold, soundness error]

For fixed sources violating the blockwise equation, the exact paired
test succeeds for at most a 1/|C| fraction of the full product of challenges.
-/
theorem paired_count {C : Type*} [Fintype C] [DecidableEq I]
    (F : X →ₗ[R] W) (G : Y →ₗ[R] W) (k : I → W) (x : I → X) (y : I → Y)
    (bad : ∃ i, G (y i) - F (x i) ≠ k i)
    (a : C → R) (units : ∀ u v, u ≠ v → IsUnit (a u - a v))
    (ok : Finset (I → C)) (test : ∀ r ∈ ok,
      G (response (a ∘ r) y) - F (response (a ∘ r) x) = response (a ∘ r) k) :
    ok.card * Fintype.card C ≤ Fintype.card (I → C) := by
  apply collision_count a units (x := fun i => G (y i) - F (x i)) (y := k) _ ok
  · intro r hr
    simpa only [response, map_sum, map_smul, smul_sub,
      Finset.sum_sub_distrib] using test r hr
  · obtain ⟨i, hi⟩ := bad
    exact fun h => hi (congrFun h i)

/--
id: F0022
from: [I0043, F0019]
keywords: [paired responses, Fold, shared challenge]

The direct comparison cannot simply keep the original independent draws.
Already for the identity relation it works on all inputs iff the draws agree.
-/
theorem same_draw_iff (c d : I → R) :
    (∀ x : I → R, response c x = response d x) ↔ c = d := by
  classical
  constructor
  · intro h
    funext i
    simpa [response, Pi.single_apply, mul_ite] using h (Pi.single i 1)
  · rintro rfl _
    rfl

/--
id: F0023
from: [I0043, F0008, F0022]
keywords: [paired responses, Fold, independent challenges]

Alternative with separate challenge draws. A common bound target e
and its offset version e+k are needed on the two sides. No shared draw
is needed if the two independent checks each admit the indicated fork.
-/
theorem independent_forks (F : X →ₗ[R] W) (G : Y →ₗ[R] W) (k e : I → W)
    {c c' d d' : I → R} {i : I}
    (sc : ∀ j, j ≠ i → c j = c' j) (uc : IsUnit (c i - c' i))
    (sd : ∀ j, j ≠ i → d j = d' j) (ud : IsUnit (d i - d' i))
    {s s' x : X} {t t' y : Y}
    (sx : s - s' = (c i - c' i) • x) (ty : t - t' = (d i - d' i) • y)
    (hc : F s = response c e) (hc' : F s' = response c' e)
    (hd : G t = response d (e + k)) (hd' : G t' = response d' (e + k)) :
    G y - F x = k i := by
  rw [fork_relation F sc uc sx hc hc', fork_relation G sd ud ty hd hd',
    Pi.add_apply, add_sub_cancel_left]

end Akita.Fold
