import Akita.ProjectedFractions
import Akita.GuardedHistogram
import Akita.BlockWeights

/-! I0749. Transfer the final mixed evaluation to linear obligations.
The two cross claims are fixed before the projection. -/
namespace Akita.ScalarLeaf
open Finset Suffix EndpointRisk ProjectedFractions
variable {F : Type} {I : Type*} [Field F] {n : ℕ}

/--
id: F5567
from: [I0749, F2005]
keywords: [shifted scalar, sibling projection, gate equality, product sum]

The third coefficient of the suffix projection is a sum of
pointwise products, even for padded and differently typed keys.
-/
theorem projected (s : Finset I) (w k l a b : I → F) (z t : F) :
    (∑ i ∈ s, w i*((z-k i+t*a i)*(z-l i+t*b i))) =
    (∑ i ∈ s, w i*((z-k i)*(z-l i))) +
    t*(∑ i ∈ s, w i*((z-k i)*b i+(z-l i)*a i)) +
    t^2*∑ i ∈ s, w i*(a i*b i) :=
  ProjectedFractions.combine s w (fun i => z-k i) (fun i => z-l i) a b t

/--
id: F5568
from: [I0749, F5553]
keywords: [linear transfer, scalar endpoint, key coefficient, leaf weight]

One fresh multiplier prices the linear terminal. No division by
the old projection or the new low coordinate is needed.
-/
theorem terminal (z g t r k l a b : F) :
    g*(z-((1-r)*(z-k+t*a)+r*(z-l+t*b))) =
    g*((1-r)*k+r*l)+(-g*t)*(a+r*(b-a)) := by
  rw [(GuardedHistogram.sibling z k l a b r).2]
  ring

/--
id: F5569
from: [I0749, F0931, F2007, F1229]
keywords: [last weighted layer, adaptive challenge, error bound, mixed siblings]

Condition on two fixed discrepancy triples with at least one wrong
primary coordinate. Curvatures and the two terminal errors may depend
on the transcript up to their own draws. A nonzero final product
discrepancy must give at least one wrong scalar sibling. Charge the
final line test once. Later linear obligations are separate.
-/
theorem risk [Fintype F] [DecidableEq F] (a b : F × F × F)
    (k : F → F) (next : F → F → Tail F n)
    (bad : (a.1≠0 ∨ a.2.1≠0) ∨ (b.1≠0 ∨ b.2.1≠0))
    (u v : F × V F (n+1) → F)
    (ends : ∀ t r, follow (form a t) (form b t) (k t) (next t) r ≠ 0 →
      u (t,r) ≠ 0 ∨ v (t,r) ≠ 0)
    (s : Finset ((F × V F (n+1)) × F))
    (ok : ∀ x r, (x,r) ∈ s → (1-r)*u x+r*v x=0) :
    bound (Q F) (2+(n+1)*2+1) s := by
  let done : F × V F (n+1) → Prop := fun p =>
    follow (form a p.1) (form b p.1) (k p.1) (next p.1) p.2 = 0
  classical
  refine EndpointRisk.push s done _ _ _ ?_ ?_
  · exact ProjectedFractions.stage a b k next bad _ fun _ _ h => (mem_filter.mp h).2
  rintro ⟨t,r⟩ h
  exact PackedForest.errors _ _ (ends t r h) _ fun _ e => ok _ _ (mem_filter.mp e).2

/--
id: F5570
from: [I0749, F5510]
keywords: [row affine, projected values, pair product, prefix moment]

Three prefix moments suffice on any run where both values use
the same row. The weights may already include a parity selector.
-/
theorem moments (s : Finset I) (w v u : I → F) (a b : F) :
    (∑ i ∈ s, w i*((a+b*v i)*(a+b*u i))) =
      a^2*(∑ i ∈ s, w i) + a*b*(∑ i ∈ s, w i*(v i+u i)) +
      b^2*(∑ i ∈ s, w i*(v i*u i)) := by
  rw [mul_sum,mul_sum,mul_sum,← sum_add_distrib,← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  ring

/--
id: F5571
from: [I0749, F5510]
keywords: [causal reflection, split pair, adjacent value, prefix scan]

A sequence of 2h keys has h adjacent pairs. A pair fully in the
upper row belongs to the first prefix. A pair fully in its reflection
belongs to the reverse prefix. The unique remaining case straddles
an even diagonal, where the reflected key is one before that row.
-/
theorem split (h t j : ℕ) (time : t < 2*h) (pair : j < h) :
    (2*j+1 ≤ t ↔ j < (t+1)/2) ∧
    (t < 2*j ↔ h-1-j < (2*h-1-t)/2) ∧
    (2*j ≤ t ∧ t < 2*j+1 ↔ t%2=0 ∧ j=t/2) ∧
    (2*j=t → 2*h-1-(2*j+1) = (2*h-1-t)-1 ∧ 0 < 2*h-1-t) ∧
    (2*h-1-2*j = 2*(h-1-j)+1 ∧ 2*h-1-(2*j+1) = 2*(h-1-j)) := by
  omega

/--
id: F5572
from: [I0749, F5571]
keywords: [reflected run, row split, key pair, constant cost crossing]

The actual reflected pair product has the two run formulas and
the single cross-row value used in the correction. The second
prefix is indexed in reversed order and its product commutes.
-/
theorem reversed (h t j : ℕ) (time : t < 2*h) (pair : j < h) (w : ℕ → ℕ → F) :
    let v := fun k => if k ≤ t then w t k else w (2*h-1-t) (2*h-1-k)
    let p := fun r i => w r (2*i)*w r (2*i+1)
    v (2*j)*v (2*j+1) =
      if j < (t+1)/2 then p t j
      else if h-1-j < (2*h-1-t)/2 then p (2*h-1-t) (h-1-j)
      else w t t * w (2*h-1-t) (2*h-1-t-1) := by
  obtain ⟨l,r,_,boundary,k₀,k₁⟩ := split h t j time pair
  dsimp only
  by_cases hi : 2*j+1 ≤ t
  · rw [if_pos (l.mp hi), if_pos (by omega : 2*j ≤ t), if_pos hi]
  rw [if_neg (mt l.mpr hi), if_neg hi]
  by_cases lo : t < 2*j
  · rw [if_pos (r.mp lo), if_neg (by omega : ¬2*j ≤ t), k₀, k₁, mul_comm]
  have eq : 2*j=t := by omega
  rw [if_neg (mt r.mpr lo), if_pos (le_of_eq eq), (boundary eq).1, eq]

/--
id: F5573
from: [I0749, F2011]
keywords: [operation ledger, rank one, wire count, mixed leaf]

The two extra incoming fields replace two raw outgoing fields.
Count products in the schedule of F2011, with no four-array
reconstruction. Recomputing the cross term costs two more
products per parent including the suffix factor.
-/
theorem ledger (m : ℕ) (pos : 1 ≤ m) (d : ℕ) (hd : 1 ≤ d) :
    let direct := 2*m+7*m+10*(m-1)+1
    let scalar := 4*m+4*m+6*(m-1)
    (scalar+4*m < direct ↔ 3<m) ∧
    (scalar+2*m < direct ↔ 1<m) ∧
    (∀ extra, scalar+extra < direct ↔ extra+3 < 5*m) ∧
    2+(1+2*(d-1))+2=2*d+3 := by
  dsimp only
  refine ⟨?_, ?_, fun extra => ?_, ?_⟩ <;> omega

end Akita.ScalarLeaf
