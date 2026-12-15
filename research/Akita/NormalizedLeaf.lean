import Akita.PairedTrees
import Mathlib.Tactic.FieldSimp

/-! I0245. Change public lifts without changing the rational function.
Both coordinates must follow the same rescaling through the tree. -/
namespace Akita.NormalizedLeaf
noncomputable section
open PairedTrees Finset
variable {F I : Type*} [Field F]

def rescale (c : F) (a : F × F) := (c*a.1,c*a.2)
def weight (c : I → F) : PairedTrees.Tree I → F
  | .leaf i => c i
  | .node l r => weight c l * weight c r

/--
id: F1619
from: [I0245]
keywords: [fraction addition, homogeneous coordinates, rescaling, LogUp-GKR]

The standard addition gate is homogeneous in each raw input pair. -/
theorem gate (c d : F) (a b : F × F) :
    TreeEndpoints.join (rescale c a) (rescale d b) =
      rescale (c*d) (TreeEndpoints.join a b) := by
  apply Prod.ext <;> simp only [rescale, TreeEndpoints.join] <;> ring

/--
id: F1620
from: [I0245, F1619]
keywords: [binary fraction tree, multiplicative weight, raw root, padding]

Every occurrence contributes its scale exactly once, including
repeated indices. Setting the scale to one preserves padding. -/
theorem tree (c : I → F) (f : I → F × F) (t : PairedTrees.Tree I) :
    reduce (fun i => rescale (c i) (f i)) t = rescale (weight c t) (reduce f t) := by
  induction t with
  | leaf i => rfl
  | node l r il ir => rw [reduce, reduce, il, ir, weight, gate]

/--
id: F1621
from: [I0245, F1620]
keywords: [fraction tree, pole preservation, root ratio, nonzero scale]

The zero denominator condition is preserved. The two root ratios
coincide whenever the verifier accepts the denominator. -/
theorem ratio (c : I → F) (f : I → F × F) (t : PairedTrees.Tree I) (nz : ∀ i, c i ≠ 0) :
    let a := reduce (fun i => rescale (c i) (f i)) t
    let b := reduce f t
    (a.2 = 0 ↔ b.2 = 0) ∧ a.1/a.2 = b.1/b.2 := by
  have ne : weight c t ≠ 0 := by
    induction t with
    | leaf i => exact nz i
    | node l r il ir => exact mul_ne_zero il ir
  rw [tree]
  simp only [rescale, mul_eq_zero, ne, false_or]
  exact ⟨trivial, mul_div_mul_left _ _ ne⟩

/--
id: F1622
from: [I0245]
keywords: [virtual low digit, normalized denominator, shared projection]

A public inverse lift removes the varying factor on the raw product
from the denominator. Its effect remains on the other terms. -/
theorem leaf (z t x h b g : F) (ht : t ≠ 0) :
    rescale t⁻¹ (1,z-(t*(x+h)-b*g)) = (t⁻¹,t⁻¹*(z+b*g)-h-x) := by
  apply Prod.ext
  · exact mul_one _
  · simp only [rescale]
    field_simp
    ring

/--
id: F1623
from: [I0245, F1622]
keywords: [fraction leaf, virtual input, terminal projection, weighted sum]

At the terminal, the low denominator and the non-model terms determine
one projection with the original weights, for arbitrary public lifts. -/
theorem terminal (s : Finset I) (v t x h g : I → F) (z b : F)
    (nz : ∀ i ∈ s, t i ≠ 0) :
    (∑ i ∈ s, v i * (rescale (t i)⁻¹ (1,z-(t i*(x i+h i)-b*g i))).2) =
      (∑ i ∈ s, v i * ((t i)⁻¹*(z+b*g i)-h i)) - ∑ i ∈ s, v i*x i := by
  rw [← sum_sub_distrib]
  apply sum_congr rfl
  intro i hi
  rw [leaf _ _ _ _ _ _ (nz i hi)]
  exact mul_sub _ _ _

/--
id: F1624
from: [I0245]
keywords: [routed gate, up projection, layer scalars, rank obstruction]

If two columns of layer multipliers come from a common layer vector
with a scalar per role, every two-layer minor vanishes. -/
theorem minor (g u x y : F) :
    (g*x)*(u*y) - (u*x)*(g*y) = 0 := by
  ring

end
end Akita.NormalizedLeaf
