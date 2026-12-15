import Akita.TreeLedger
import Akita.DeviceLevel

/-! I0201. Remove only the interpolation draws between adjacent weighted
levels. Keep the projection coefficient of every fraction layer fresh. -/
namespace Akita.DirectEdges
open TreeEndpoints WeightedRound DeviceLevel Finset Suffix EndpointRisk
variable {F : Type*} [Field F]

/--
id: F1316
from: [I0201, F1309, F1310, F1221]
keywords: [GKR, first message, retained endpoints]

At the first coordinate of a scalar product level, both true endpoints and the curvature determine the folded claim at the suffix.
-/
theorem direct (t : F) (xs : List F) (v : Rows F) :
    quad t (side xs v 0) (side xs v 1) (lead xs v) =
    QuotientReads.bind xs (val (next v t)) 0 := by
  rw [← DeviceLevel.change 0, DeviceLevel.old, EndpointRisk.first]
  rfl

variable [DecidableEq F] {S : Type*}

/--
id: F1317
from: [I0201, F1311, F1309, F1221]
keywords: [Fiat-Shamir, weighted sumcheck, challenge elimination]

For any initial sponge state and group transition the scalar level with its true old claim runs directly from the curvature and the ordered endpoints, independently of the interpolation coordinate. This does not compare two different initial sponge states.
-/
theorem skipDraw (draw : S → List F → S × F) (x : F) (xs : List F)
    (v : Rows F) (s : S) :
    DeviceLevel.run draw true (x::xs) v (QuotientReads.bind (x::xs) (val v) 0) s true =
    let out := draw s [lead xs v]
    record [lead xs v] out.2 (DeviceLevel.run draw true xs (next v out.2)
      (quad out.2 (side xs v 0) (side xs v 1) (lead xs v)) out.1 false) := by
  rw [DeviceLevel.run, agree, DeviceLevel.old, EndpointRisk.first]
  rfl

omit [DecidableEq F] in
/--
id: F1318
from: [I0201]
keywords: [GKR, compressed product, field division]

For a nonzero gate product the first child is nonzero and determines the other child.
-/
theorem scalarRecover (p a b : F) (hp : p ≠ 0) (gate : p = a*b) :
    a ≠ 0 ∧ p / a = b := by
  have ha : a ≠ 0 := fun h => hp (by simp [gate,h])
  exact ⟨ha,(div_eq_iff ha).2 (by rw [gate,mul_comm])⟩

omit [DecidableEq F] in
/--
id: F1319
from: [I0201]
keywords: [homogeneous coordinates, product tree, inversion]

After multiplying the denominator by the retained first child, the first scalar update uses no inverse. A nonzero denominator is needed to interpret the scaled result.
-/
theorem scalarScale (p a b d k t : F) (gate : p = d*(a*b)) :
    d*a*quad t a b k = (1-t)*d*a*a + t*p + t*(t-1)*k*d*a := by
  rw [gate]
  unfold quad
  ring

omit [DecidableEq F] in
/--
id: F1320
from: [I0201]
keywords: [weighted sumcheck, projective coordinates]

Subsequent updates can maintain a fixed common denominator.
-/
theorem scaleRound (x c d m k t : F) :
    d*update x c m k t = d*c + d*((t-x)*m+t*(t-1)*k) := by
  unfold WeightedRound.update
  ring

omit [DecidableEq F] in
/--
id: F1321
from: [I0201]
keywords: [zero product, endpoint ambiguity]

A zero first child gives equal products for different second children.
-/
theorem cannotDrop (b v : F) (diff : b ≠ v) :
    (0:F)*b = 0*v ∧ ((0:F),b) ≠ (0,v) := by
  simp [diff]

omit [DecidableEq F] in
/--
id: F1322
from: [I0201]
keywords: [LogUp, fraction gate, symmetry]

Swapping raw fraction inputs preserves the projected gate.
-/
theorem swapGate (t : F) (a b : F × F) :
    proj t (TreeEndpoints.join a b) = proj t (TreeEndpoints.join b a) := by
  simp only [proj, TreeEndpoints.join]
  ring

omit [DecidableEq F] in
/--
id: F1323
from: [I0201]
keywords: [fraction gate, pivot, numerator]

With a nonzero right denominator the projected gate determines the left numerator.
-/
theorem recover (p n d v w r : F) (nz : w ≠ 0)
    (gate : p = proj r (TreeEndpoints.join (n,d) (v,w))) :
    (p-d*(v+r*w))/w = n := by
  rw [div_eq_iff nz,gate]
  simp only [proj,TreeEndpoints.join]
  ring

omit [DecidableEq F] in
/--
id: F1324
from: [I0201, F1322, F1323]
keywords: [fraction gate, pivot, zero denominator]

When the right denominator vanishes and the gate is nonzero the left pivot recovers the right numerator.
-/
theorem second (p n d v r : F) (hp : p ≠ 0)
    (gate : p = proj r (TreeEndpoints.join (n,d) (v,0))) :
    d ≠ 0 ∧ (p-(0:F)*(n+r*d))/d = v := by
  have hd : d ≠ 0 := fun h => hp (by simp [gate,proj,TreeEndpoints.join,h])
  exact ⟨hd,recover _ _ _ _ _ _ hd (gate.trans (swapGate ..))⟩

omit [DecidableEq F] in
/--
id: F1325
from: [I0201]
keywords: [projective coordinates, fraction gate, fresh projection]

A scaled gate and a nonzero pivot allow an inversion-free update at a different projection. The identity itself also holds when the scale vanishes.
-/
theorem fractionScale (p c n d v w r u t k : F)
    (gate : p = c*proj r (TreeEndpoints.join (n,d) (v,w))) :
    c*w*quad t (proj u (n,d)) (proj u (v,w)) k =
      (1-t)*(p-c*d*(v+r*w)+c*w*u*d) + t*c*w*(v+u*w) + t*(t-1)*c*w*k := by
  rw [gate]
  simp only [quad,proj,TreeEndpoints.join]
  ring

omit [DecidableEq F] in
/--
id: F1326
from: [I0201]
keywords: [LogUp, adaptive projection, counterexample]

If a projection is already known, a nonzero raw error can be chosen in its kernel.
-/
theorem fixedProjection (r : F) :
    ∃ a : F × F, a ≠ 0 ∧ proj r a = 0 := by
  exact ⟨(-r,1),by simp,by simp [proj]⟩

variable {B : Type*} [Fintype F] [Fintype B] [DecidableEq B] {n : ℕ}

/--
id: F1327
from: [I0201, F1027, F1226, F1229]
keywords: [adaptive soundness, GKR, interior edge]

Retaining the ordered children without an interpolation draw costs at most two units per scalar round plus the conditional cost of a false continuation.
-/
theorem scalarStep (a b k : F) (tail : F → Tail F n)
    (bad : a ≠ 0 ∨ b ≠ 0) (s : Finset (V F (n+1) × B))
    (l r u v : V F (n+1) → F) (cost : ℕ)
    (pass : ∀ p t, (p,t) ∈ s → follow a b k tail p = l p*r p - u p*v p)
    (child : ∀ p, l p ≠ u p ∨ r p ≠ v p → bound (Q F) cost (sectionAt s p)) :
    bound (Q F) ((n+1)*2 + cost) s := by
  refine push s (fun p => follow a b k tail p = 0) _ _ _
    (EndpointRisk.scalar a b k tail bad _ (fun _ h => (mem_filter.mp h).2)) ?_
  intro p still
  by_cases havePair : l p ≠ u p ∨ r p ≠ v p
  · exact child p havePair
  push Not at havePair
  refine ComparisonRisk.none _ _ _ ?_
  intro t ht
  exact still (by simpa [havePair.1,havePair.2] using pass p t (mem_filter.mp ht).2)

/--
id: F1328
from: [I0201, F1027, F1228, F1229]
keywords: [adaptive soundness, LogUp-GKR, interior edge]

A fresh projection after fixing raw children adds at most one unit to the scalar bound without any interpolation draw.
-/
theorem fractionStep (a b : F × F) (k : F → F) (tail : F → F → Tail F n)
    (bad : a ≠ 0 ∨ b ≠ 0) (s : Finset ((F × V F (n+1)) × B))
    (l r u v : (F × V F (n+1)) → F × F) (cost : ℕ)
    (pass : ∀ p t, (p,t) ∈ s →
      follow (proj p.1 a) (proj p.1 b) (k p.1) (tail p.1) p.2 =
      proj p.1 (TreeEndpoints.join (l p) (r p)) - proj p.1 (TreeEndpoints.join (u p) (v p)))
    (child : ∀ p, l p ≠ u p ∨ r p ≠ v p → bound (Q F) cost (sectionAt s p)) :
    bound (Q F) (1+(n+1)*2 + cost) s := by
  refine push s (fun p =>
    follow (proj p.1 a) (proj p.1 b) (k p.1) (tail p.1) p.2 = 0) _ _ _
    (EndpointRisk.fraction a b k tail bad _ (fun _ _ h => (mem_filter.mp h).2)) ?_
  intro p still
  by_cases havePair : l p ≠ u p ∨ r p ≠ v p
  · exact child p havePair
  push Not at havePair
  refine ComparisonRisk.none _ _ _ ?_
  intro t ht
  exact still (by simpa [havePair.1,havePair.2] using pass p t (mem_filter.mp ht).2)

open TreeLedger

/--
id: F1329
from: [I0201]
keywords: [communication, product tree, encoded width]

Each selected nonterminal gate saves one extension element when its check determines one child coordinate.
-/
theorem savings (f : Bool) (k n : ℕ) (regular : Finset ℕ)
    (valid : regular ⊆ Ico k (n-1)) :
    (∑ d ∈ Ico k n, (fields f d - if d ∈ regular then 1 else 0)) +
        regular.card = sent f k n := by
  have h : regular ⊆ Ico k n := valid.trans (Ico_subset_Ico_right (by omega))
  have h' : ∑ d ∈ Ico k n, (if d ∈ regular then 1 else 0 : ℕ) = regular.card := by
    rw [← sum_filter,filter_mem_eq_inter,inter_eq_right.mpr h]
    simp
  rw [← h', ← sum_add_distrib]
  refine sum_congr rfl fun d _ => Nat.sub_add_cancel ?_
  cases f <;> simp [fields] <;> split <;> omega

/--
id: F1330
from: [I0201, F1240]
keywords: [soundness accounting, communication, product tree]

Even after saving one field on each eligible edge the local field count covers the tree charge and one final interpolation.
-/
theorem reserve (f : Bool) (k n : ℕ) (live : k < n) (regular : Finset ℕ)
    (valid : regular ⊆ Ico k (n-1)) :
    charge f k n + 1 + regular.card ≤ sent f k n := by
  have h := card_le_card valid
  rw [Nat.card_Ico] at h
  have h' : 1 + regular.card ≤ (n-k)*(1+f.toNat) := by
    cases f <;> simp <;> omega
  exact le_trans (by omega : charge f k n + 1 + regular.card ≤
    charge f k n + (n-k)*(1+f.toNat)) (span f k n)

def crossings (k n : ℕ) := n - 1 - k

/--
id: F1331
from: [I0201]
keywords: [Qwen3-0.6B, CUDA, synchronization, communication]

On these specific depth intervals 241 interior draws can be targeted. Saving one field on every such edge would remove 3,856 bytes.
-/
theorem fullHeight :
    let s := crossings
    s 2 25 + 7*s 22 27 + s 19 24 + s 18 23 + s 17 22 +
      s 0 23 + s 0 22 + s 7 23 + s 0 28 + s 5 21 + s 0 24 = 185 ∧
    s 0 16 + s 3 24 + 7*s 21 25 = 56 ∧
    (185+56)*16 = 3856 ∧ (8466-241)*16 = 131600 := by decide

end Akita.DirectEdges
