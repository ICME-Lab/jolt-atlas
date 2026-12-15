import Akita.EndpointRisk

/-! I0195. Charge an accepted path only when a false claim reaches
a correct child read. The suffix may depend on the full preceding tape. -/
namespace Akita.TreeLedger
open Suffix EndpointRisk TreeEndpoints Finset
variable {F B : Type*} [Field F] [Fintype F] [DecidableEq F]
  [Fintype B] [DecidableEq B] {n : ℕ}

abbrev Level (F : Type*) (n : ℕ) := F × V F (n+1)
abbrev Raw (F : Type*) (n : ℕ) := F × F × V F (n+1)

/--
id: F1233
from: [I0195, F1027, F1229, F1231]
keywords: [weighted sumcheck, product tree, adaptive continuation]

A passing product equation with a false previous pair either discharges its discrepancy in d positive rounds or leaves a false pair for the adaptive suffix. The bound is 2d plus the suffix cost.
-/
theorem scalarStep (a b : F) (k : F → F) (next : F → F → Tail F n)
    (bad : a ≠ 0 ∨ b ≠ 0) (s : Finset (Level F n × B))
    (l r u v : Level F n → F) (cost : ℕ)
    (pass : ∀ p t, (p,t) ∈ s →
      follow a b (k p.1) (next p.1) p.2 = l p*r p - u p*v p)
    (child : ∀ p, l p ≠ u p ∨ r p ≠ v p → bound (Q F) cost (sectionAt s p)) :
    bound (Q F) ((n+1)*2 + cost) s := by
  refine push s (fun p => follow a b (k p.1) (next p.1) p.2 = 0) _ _ _
    (scalarTail a b k next bad _ (fun _ _ h => (mem_filter.mp h).2)) ?_
  intro p still
  by_cases havePair : l p ≠ u p ∨ r p ≠ v p
  · exact child p havePair
  push Not at havePair
  refine ComparisonRisk.none _ _ _ ?_
  intro t ht
  exact still (by simpa [havePair.1,havePair.2] using pass p t (mem_filter.mp ht).2)

/--
id: F1234
from: [I0195, F1027, F1229, F1232]
keywords: [LogUp-GKR, adaptive continuation, fraction projection]

A passing projected fraction equation gives the same propagation with an extra unit for the fresh projection.
-/
theorem fractionStep (a b : F × F) (k : F → F → F) (next : F → F → F → Tail F n)
    (bad : a ≠ 0 ∨ b ≠ 0) (s : Finset (Raw F n × B))
    (l r u v : Raw F n → F × F) (cost : ℕ)
    (pass : ∀ p t, (p,t) ∈ s →
      follow (proj p.2.1 a) (proj p.2.1 b) (k p.1 p.2.1) (next p.1 p.2.1) p.2.2 =
      proj p.2.1 (TreeEndpoints.join (l p) (r p)) - proj p.2.1 (TreeEndpoints.join (u p) (v p)))
    (child : ∀ p, l p ≠ u p ∨ r p ≠ v p → bound (Q F) cost (sectionAt s p)) :
    bound (Q F) (1+(n+1)*2 + cost) s := by
  refine push s (fun p =>
    follow (proj p.2.1 a) (proj p.2.1 b) (k p.1 p.2.1) (next p.1 p.2.1) p.2.2 = 0) _ _ _
    (fractionTail a b k next bad _ (fun _ _ _ h => (mem_filter.mp h).2)) ?_
  intro p still
  by_cases havePair : l p ≠ u p ∨ r p ≠ v p
  · exact child p havePair
  push Not at havePair
  refine ComparisonRisk.none _ _ _ ?_
  intro t ht
  exact still (by simpa [havePair.1,havePair.2] using pass p t (mem_filter.mp ht).2)

omit [DecidableEq B] in
/--
id: F1235
from: [I0195, F1027]
keywords: [GKR, product root, depth zero]

With no variables to sum, a false scalar root that satisfies the product equation already has a false child.
-/
theorem scalarStart (a : F) (ne : a ≠ 0) (s : Finset B)
    (l r u v : F) (cost : ℕ)
    (pass : ∀ t ∈ s, a = l*r - u*v)
    (child : l ≠ u ∨ r ≠ v → bound (Q F) cost s) :
    bound (Q F) cost s := by
  by_cases e : l ≠ u ∨ r ≠ v
  · exact child e
  push Not at e
  exact ComparisonRisk.none s _ _ fun t ht => ne (by simpa [e.1,e.2] using pass t ht)

/--
id: F1236
from: [I0195, F1027, F1227, F1229]
keywords: [GKR, fraction root, depth zero]

The projected raw root test with no sumcheck rounds costs at most one unit plus the child bound.
-/
theorem fractionStart (a : F × F) (ne : a ≠ 0) (s : Finset (F × B))
    (l r u v : F → F × F) (cost : ℕ)
    (pass : ∀ p t, (p,t) ∈ s →
      proj p a = proj p (TreeEndpoints.join (l p) (r p)) - proj p (TreeEndpoints.join (u p) (v p)))
    (child : ∀ p, l p ≠ u p ∨ r p ≠ v p → bound (Q F) cost (sectionAt s p)) :
    bound (Q F) (1 + cost) s := by
  refine push s (fun p => proj p a = 0) _ _ _
    (project a ne _ fun _ h => (mem_filter.mp h).2) ?_
  intro p still
  by_cases h : l p ≠ u p ∨ r p ≠ v p
  · exact child p h
  push Not at h
  refine ComparisonRisk.none _ _ _ ?_
  intro t ht
  exact still (by simpa [h.1,h.2] using pass p t (mem_filter.mp ht).2)

/--
id: F1237
from: [I0195, F0931, F1229]
keywords: [GKR, terminal fold, scalar interpolation]

At the last scalar pair, discarding the separate endpoints costs one field unit plus the remaining bound.
-/
theorem lastScalar (a b : F) (ne : a ≠ 0 ∨ b ≠ 0) (s : Finset (F × B)) (cost : ℕ)
    (child : ∀ t, (1-t)*a+t*b ≠ 0 → bound (Q F) cost (sectionAt s t)) :
    bound (Q F) (1+cost) s :=
  push s (fun t => (1-t)*a+t*b = 0) _ _ _
    (PackedForest.errors _ _ ne _ (fun _ h => (mem_filter.mp h).2)) child

/--
id: F1238
from: [I0195, F1160, F1229]
keywords: [LogUp, terminal fold, raw fractions]

At the last pair of fractions with raw interpolation, at most one extra field unit covers a simultaneous disappearance of both errors.
-/
theorem lastFraction (a b c d : F × F) (ne : a ≠ c ∨ b ≠ d) (s : Finset (F × B)) (cost : ℕ)
    (child : ∀ t, line t a b ≠ line t c d → bound (Q F) cost (sectionAt s t)) :
    bound (Q F) (1+cost) s := by
  refine push s (fun t => line t a b = line t c d) _ _ _ ?_ child
  exact CutFractions.pairRisk (fun _ : Unit => a) (fun _ => b) (fun _ => c) (fun _ => d)
    univ ⟨(),mem_univ _,ne⟩ _ (fun _ h _ _ => (mem_filter.mp h).2)

def units (f : Bool) (d : ℕ) := d*2 + f.toNat
def fields (f : Bool) (d : ℕ) := (2*d-1) + 2*(1+f.toNat)
def charge (f : Bool) (k n : ℕ) := ∑ d ∈ Ico k n, units f d
def sent (f : Bool) (k n : ℕ) := ∑ d ∈ Ico k n, fields f d

/--
id: F1239
from: [I0195]
keywords: [communication, GKR, soundness cost]

A weighted level's scalar payload covers its local discrepancy cost and at least one additional unit.
-/
theorem level (f : Bool) (d : ℕ) :
    units f d + 1 + f.toNat ≤ fields f d := by
  cases f <;> simp [units,fields] <;> omega

/--
id: F1240
from: [I0195, F1239]
keywords: [communication, GKR, retained endpoints]

Adding the per-level slack over a whole interval gives one unit per scalar level or two per fraction level.
-/
theorem span (f : Bool) (k n : ℕ) :
    charge f k n + (n-k)*(1+f.toNat) ≤ sent f k n := by
  have h := sum_le_sum (s := Ico k n) (fun d _ => level f d)
  simpa [charge,sent,add_assoc,sum_add_distrib,Nat.card_Ico] using h

/--
id: F1241
from: [I0195, F1240]
keywords: [GKR, terminal fold, sumcheck communication]

Every nonempty descent has room for its last interpolation in the weighted-level payload.
-/
theorem leaf (f : Bool) (k n : ℕ) (live : k < n) :
    charge f k n + 1 ≤ sent f k n := by
  have h : 1 ≤ (n-k)*(1+f.toNat) := Nat.one_le_iff_ne_zero.mpr
    (mul_ne_zero (by omega) (by omega))
  exact (Nat.add_le_add_left h _).trans (span f k n)

/--
id: F1242
from: [I0195]
keywords: [closed form, sumcheck, LogUp-GKR]

The total local charge from depth k up to but excluding depth n equals (n−k)(n+k+f−1), with f equal to one only for raw fractions.
-/
theorem cost (f : Bool) (k n : ℕ) (le : k ≤ n) :
    charge f k n = (n-k)*(n+k+f.toNat-1) := by
  induction n, le using Nat.le_induction with
  | base => simp [charge]
  | succ n hi ih =>
    simp only [charge, sum_Ico_succ_top hi, units] at ih ⊢
    rw [ih]
    by_cases z : n = 0
    · subst n
      have : k = 0 := by omega
      cases f <;> simp [this]
    have e : n+1-k = n-k+1 := by omega
    have i : n+1+k+f.toNat-1 = (n+k+f.toNat-1)+1 := by omega
    rw [e,i]
    let a := n-k
    let b := n+k+f.toNat-1
    have t : a+b+1 = n*2+f.toNat := by unfold a b; omega
    change a*b+(n*2+f.toNat) = (a+1)*(b+1)
    rw [← t]
    ring

def count (f : Bool) (k n : ℕ) := (n-k)*(n+k+f.toNat-1)

/--
id: F1243
from: [I0195, F1242, F1218]
keywords: [Qwen3-0.6B, conditional soundness, attention, residual]

At the specified depths the scalar and fraction descents cost 6,018 and 2,111 units, with 41 further units for root projections and final folds. Five score reductions cost another 237 under their separate guards.
-/
theorem measuredDepths :
    let s := count false
    let g := count true
    s 2 25 + 7*s 22 27 + s 19 24 + s 18 23 + s 17 22 +
      s 0 23 + s 0 22 + s 7 23 + s 0 28 + s 5 21 + s 0 24 = 6018 ∧
    g 0 16 + g 3 24 + 7*g 21 25 = 2111 ∧
    (2+7+5+3) + (17-1) + (9-1) = 41 ∧
    6018 + 2111 + 41 = 8170 ∧
    2*(22*2+1) + 3*(24*2+1) = 237 := by decide

/--
id: F1244
from: [I0195, F1038, F1195, F1243]
keywords: [Qwen3-0.6B, comparison budget, conditional soundness]

After the stated comparison, tree, score and model allowances, the exact integer room below the ideal one-attempt threshold is 13,622,749 field units.
-/
theorem reserve :
    let n := ComparisonRisk.largest 1024 4 32768
    let used := 8170 + 237 + 331
    let q := (2^64-59)^2
    (n+used+13622749)*2^100 ≤ q ∧ q < (n+used+13622750)*2^100 := by
  exact ⟨ComparisonRisk.limit.1,ComparisonRisk.limit.2.1⟩

end Akita.TreeLedger
