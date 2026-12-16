import Akita.EndpointRisk
import Akita.SupportProduct

/-! I0373. Begin a binary product reduction with both comparisons
as known zero endpoints and retain the signed role coordinate. -/
namespace Akita.RootDifference
open Finset LowProjection TreeEndpoints WeightedRound Suffix
variable {F : Type*} [Field F]

def gate (a b c d x : F) := mix x a c * mix x b d
def curve (a b c d : F) := (c-a)*(d-b)

/--
id: F2571
from: [I0373, F0722, F0734, F2570, E02703]
keywords: [comparison, two trials, weighted sumcheck, GKR, known endpoints]

Bind the trial coordinate first. If the compared roots agree in
both trials only the difference of the curvatures remains.
-/
theorem trials (a b c d e f g h t : F) :
    gate e f g h t - gate a b c d t =
      quad t (e*f-a*b) (g*h-c*d) (curve e f g h-curve a b c d) := by
  unfold quad curve gate mix
  ring

/--
id: F2572
from: [I0373, F0732, F0733, F2571, E02696, E02703]
keywords: [zero mass, side bit, signed weights, quadratic update, difference]

For the side bit the carried value is the endpoint difference.
The two new symbols are the constant and curvature.
-/
theorem sides (a b c d t : F) :
    gate a b c d t = update 0 (a*b) (c*d-a*b) (curve a b c d) t := by
  unfold gate mix update curve
  ring

/--
id: F2573
from: [I0373, F0729, F0730, F0738, E02703]
keywords: [quadratic error, slope discrepancy, bad challenge, signed weights]

A wrong constant or slope forces a discrepancy in at least
one endpoint and can agree with the true value at most twice.
-/
theorem few [DecidableEq F] (c d k C D K : F) (bad : c ≠ C ∨ d ≠ D)
    (s : Finset F) (ok : ∀ x ∈ s, update 0 c d k x = update 0 C D K x) :
    s.card ≤ 2 := by
  by_cases h : c=C
  · refine roots 1 (c+d) d k (wire 0 C D K) (degreeBound ..) ?_ s ?_
    · have := bad.resolve_left (not_not.mpr h)
      simpa [evalWire,update,h] using this
    · intro t ht
      rw [evalWire,← ok t ht]
      unfold update
      ring
  · refine roots 0 c d k (wire 0 C D K) (degreeBound ..) ?_ s ?_
    · simpa [evalWire,update] using h
    · intro t ht
      rw [evalWire,ok t ht]

/--
id: F2574
from: [I0373, F0534, F2571, F2572, F2573, E02703]
keywords: [interactive soundness, adaptive message, side projection, two trials]

A false endpoint in either comparison survives to the common
child gate except on at most four field units of the two draws.
The second constant and curvature may depend on the first draw.
-/
theorem risk [Fintype F] [DecidableEq F]
    (a b k m : F) (bad : a ≠ 0 ∨ b ≠ 0)
    (c C h H : F → F) (s : Finset (F × F))
    (ok : ∀ r ∈ s, update 0 (c r.1) (quad r.1 0 0 m) (h r.1) r.2 =
      update 0 (C r.1) (quad r.1 a b k) (H r.1) r.2) :
    bound (Fintype.card F) 4 s := by
  let u := univ.filter (fun x => quad x 0 0 m = quad x a b k)
  refine Suffix.join s u _ 2 2 ?_ ?_
  · apply Nat.mul_le_mul_right
    have e : (0:F) ≠ a ∨ (0:F) ≠ b-a := by
      by_cases h : 0=a
      · exact Or.inr (by simpa [← h] using (bad.resolve_left (not_not.mpr h.symm)).symm)
      exact Or.inl h
    apply few 0 0 m a (b-a) k e
    intro x hx
    simpa [quad,update] using (mem_filter.mp hx).2
  · intro x hx
    apply Nat.mul_le_mul_right
    apply few (c x) (quad x 0 0 m) (h x) (C x) (quad x a b k) (H x)
    · exact Or.inr fun e => hx (mem_filter.mpr ⟨mem_univ _,e⟩)
    intro y hy
    exact ok (x,y) (mem_filter.mp hy).2

/--
id: F2575
from: [I0373, F0739, F1226, E02703]
keywords: [product tree, proof size, degree budget, trial axis, role axis]

With k retained high bits and a known first pair in every layer,
the field count includes the two child values. The round degree
count excludes any subsequent one-point terminal projection.
-/
theorem cost (d k : ℕ) (hk : 0<k) :
    (∑ i ∈ range d, (1+2*(k+i-1)+2)) = d*(d+2*k) ∧
    (∑ i ∈ range d, 2*(k+i)) = d*(d+2*k-1) := by
  induction d with
  | zero => simp
  | succ d ih =>
    rw [sum_range_succ,sum_range_succ,ih.1,ih.2]
    have l : 0 < d + 2*k := by omega
    have e : 0 < k+d := by omega
    obtain ⟨r,hr⟩ := Nat.exists_eq_succ_of_ne_zero (ne_of_gt l)
    obtain ⟨s,hs⟩ := Nat.exists_eq_succ_of_ne_zero (ne_of_gt e)
    have g : d+1+2*k = (d+2*k)+1 := by omega
    rw [g,hr,hs,Nat.add_sub_cancel,Nat.succ_sub_one,Nat.succ_sub_one]
    constructor <;> nlinarith

end Akita.RootDifference
