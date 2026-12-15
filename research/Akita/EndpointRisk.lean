import Akita.CutFractions
import Akita.WeightedRound
import Akita.ComparisonRisk

/-! I0194. In a weighted tree level the first transmitted curvature
retains both parent endpoints. The child challenge can be conditioned on. -/
namespace Akita.EndpointRisk
open Finset WeightedRound Polynomial Tagged Suffix
variable {F : Type*} [Field F] {n : ℕ}

/--
id: F1220
from: [I0194]
keywords: [sumcheck, quadratic discrepancy, difference basis]

Subtracting two updates at the same address propagates the differences of the running claims, slopes and curvatures.
-/
theorem subtract (x a b c d k l t : F) :
    update x a c k t - update x b d l t = update x (a-b) (c-d) (k-l) t := by
  unfold WeightedRound.update
  ring

/--
id: F1221
from: [I0194, F0733]
keywords: [GKR, endpoint reuse, weighted sumcheck]

The first polynomial with the known difference evaluates independently of the old interpolating coordinate for a fixed curvature.
-/
theorem first (x a b k t : F) :
    update x ((1-x)*a+x*b) (b-a) k t = a + t*(b-a) + t*(t-1)*k := by
  exact carry ..

/--
id: F1222
from: [I0194, F0729, F1221]
keywords: [endpoint reuse, nonzero polynomial, soundness]

A nonzero error in either endpoint forces a nonzero discrepancy for every choice of the previous coordinate and curvature.
-/
theorem nonzero (x a b k : F) (bad : a ≠ 0 ∨ b ≠ 0) :
    wire x ((1-x)*a+x*b) (b-a) k ≠ 0 := by
  intro h
  have at0 := congrArg (fun p : F[X] => p.eval 0) h
  have at1 := congrArg (fun p : F[X] => p.eval 1) h
  simp [evalWire, first] at at0 at1
  exact bad.elim (fun e => e at0) (fun e => e at1)

/--
id: F1223
from: [I0194, F1222]
keywords: [sumcheck, counterexample, child fold]

For every fixed coordinate there are distinct endpoints with zero interpolated discrepancy whose next polynomial is still nonzero for all curvatures.
-/
theorem cancellation (x : F) :
    ∃ a b : F, (a ≠ 0 ∨ b ≠ 0) ∧ (1-x)*a + x*b = 0 ∧
      ∀ k, wire x ((1-x)*a+x*b) (b-a) k ≠ 0 := by
  have bad : x ≠ 0 ∨ x-1 ≠ 0 := by
    by_cases z : x = 0
    · exact Or.inr (by simp [z])
    · exact Or.inl z
  exact ⟨x,x-1,bad,by ring,fun k => nonzero _ _ _ _ bad⟩

/-- The differences of the honest and submitted coefficients at a node
are fixed before that node's fresh draw. -/
inductive Tail (F : Type*) : ℕ → Type _
  | done : Tail F 0
  | step {m : ℕ} (x d k : F) (next : F → Tail F m) : Tail F (m+1)

def run : {m : ℕ} → Tail F m → F → V F m → F
  | 0, .done, z, _ => z
  | _+1, .step x d k next, z, r =>
    run (next (r 0)) (update x z d k (r 0)) (Fin.tail r)

variable [Fintype F] [DecidableEq F]

noncomputable def game : {m : ℕ} → Tail F m → F → Play F 2 m
  | 0, .done, _ => .done
  | _+1, .step x d k next, z =>
    .step (wire x z d k) (degreeBound ..) (fun r => game (next r) (update x z d k r))

omit [Fintype F] in
/--
id: F1224
from: [I0194, F0729, F0731]
keywords: [adaptive sumcheck, weighted sumcheck, root counting]

In an adaptive sequence of weighted updates, going from a false scalar to a true scalar requires a root on the actual path.
-/
theorem lost (m : Tail F n) (z : F) (r : V F n)
    (wrong : z ≠ 0) (ends : run m z r = 0) : 0 < miss (game m z) r := by
  induction m generalizing z with
  | done => exact (wrong (by simpa [run] using ends)).elim
  | step x d k next ih =>
    have ne : wire x z d k ≠ 0 := by
      intro h
      have c := functional x z d k
      rw [h] at c
      exact wrong (by simpa using c.symm)
    simp only [game,miss]
    split
    · exact Nat.one_pos
    · rename_i no
      refine ih (r 0) _ (Fin.tail r) ?_ (by simpa [run] using ends)
      intro e
      exact no ((Polynomial.mem_roots ne).mpr (by simpa [IsRoot,evalWire] using e))

def follow (a b k : F) (next : F → Tail F n) (r : V F (n+1)) :=
  run (next (r 0)) (a + r 0*(b-a) + r 0*(r 0-1)*k) (Fin.tail r)

omit [Fintype F] in
/--
id: F1225
from: [I0194, F0729, F1221, F1222, F1224]
keywords: [endpoint reuse, adaptive sumcheck, root counting]

The first discrepancy can be a false pair with a correct interpolated value. Reaching zero still requires a root.
-/
theorem retained (x a b k : F) (next : F → Tail F n) (r : V F (n+1))
    (bad : a ≠ 0 ∨ b ≠ 0) (ends : follow a b k next r = 0) :
    0 < miss (game (.step x (b-a) k next) ((1-x)*a+x*b)) r := by
  simp only [game,miss]
  split
  · exact Nat.one_pos
  · rename_i no
    refine lost _ _ _ ?_ (by simpa [first, follow] using ends)
    intro e
    exact no ((Polynomial.mem_roots (nonzero x a b k bad)).mpr (by simpa [IsRoot, evalWire] using e))

/--
id: F1226
from: [I0194, F0178, F1225]
keywords: [GKR, sumcheck soundness, adaptive discrepancy]

A false pair survives as a nonzero discrepancy through d positive rounds except on at most 2d field units of the random tape.
-/
theorem scalar (a b k : F) (next : F → Tail F n)
    (bad : a ≠ 0 ∨ b ≠ 0) (s : Finset (V F (n+1)))
    (ok : ∀ r ∈ s, follow a b k next r = 0) :
    bound (Q F) ((n+1)*2) s := by
  let t := game (.step 0 (b-a) k next) ((1-(0:F))*a+0*b)
  have h : s.card ≤ ∑ r, miss t r := by
    calc
      _ = ∑ _ ∈ s, 1 := by simp
      _ ≤ ∑ r ∈ s, miss t r := sum_le_sum fun r hr => retained 0 a b k next r bad (ok r hr)
      _ ≤ _ := sum_le_sum_of_subset_of_nonneg (subset_univ _) (fun _ _ _ => Nat.zero_le _)
  unfold bound Q V
  rw [Fintype.card_fun,Fintype.card_fin]
  exact (Nat.mul_le_mul_right _ h).trans (adaptive t)

open TreeEndpoints

/--
id: F1227
from: [I0194, F0931]
keywords: [LogUp, numerator, denominator, affine projection]

A fixed incorrect numerator or denominator disappears at at most one projection coefficient.
-/
theorem project (a : F × F) (ne : a ≠ 0) (s : Finset F)
    (ok : ∀ t ∈ s, proj t a = 0) : bound (Q F) 1 s := by
  have h : a.1 ≠ 0 ∨ a.1 + a.2 ≠ 0 := by
    by_contra e
    push Not at e
    exact ne (Prod.ext e.1 (by simpa [e.1] using e.2))
  refine PackedForest.errors _ _ h s ?_
  intro r hr
  have t := ok r hr
  unfold proj at t
  linear_combination t

/--
id: F1228
from: [I0194, F0534, F1226, F1227]
keywords: [LogUp-GKR, projection, adaptive sumcheck]

A false pair of raw fractions costs at most 1+2d field units including the fresh projection and all d positive rounds.
-/
theorem fraction (a b : F × F) (k : F → F) (next : F → F → Tail F n)
    (bad : a ≠ 0 ∨ b ≠ 0) (s : Finset (F × V F (n+1)))
    (ok : ∀ t r, (t,r) ∈ s → follow (proj t a) (proj t b) (k t) (next t) r = 0) :
    bound (Q F) (1+(n+1)*2) s := by
  let lost := univ.filter (fun t : F => proj t a = 0 ∧ proj t b = 0)
  refine Suffix.join s lost _ _ _ ?_ ?_
  · rcases bad with h|h
    · exact project a h lost fun _ e => (mem_filter.mp e).2.1
    · exact project b h lost fun _ e => (mem_filter.mp e).2.2
  intro t ht
  refine scalar _ _ (k t) (next t) ?_ _ (fun _ e => ok t _ (mem_filter.mp e).2)
  by_contra ne
  push Not at ne
  exact ht (mem_filter.mpr ⟨mem_univ _,ne⟩)

variable {A B : Type*} [Fintype A] [DecidableEq A] [Fintype B] [DecidableEq B]

/--
id: F1229
from: [I0194, F0534]
keywords: [conditional soundness, composition, continuation]

An adaptive continuation needs its error bound only in sections where the preceding discrepancy was not discharged.
-/
theorem push (s : Finset (A × B)) (discharged : A → Prop) [DecidablePred discharged]
    (a b : ℕ) (q : ℕ) (level : bound q a (univ.filter discharged))
    (next : ∀ r, ¬discharged r → bound q b (sectionAt s r)) :
    bound q (a+b) s := by
  refine Suffix.join s _ _ _ _ level fun r h => next r ?_
  exact fun e => h (mem_filter.mpr ⟨mem_univ _, e⟩)

/--
id: F1230
from: [I0194, F0534]
keywords: [interactive proof, conditional soundness, sections]

A uniform bound conditional on each value of a preceding challenge retains its cost under the whole product experiment.
-/
theorem ignoreFold (s : Finset (A × B)) (d q : ℕ)
    (all : ∀ r, bound q d (sectionAt s r)) : bound q d s := by
  simpa using Suffix.join s ∅ q 0 d (by simp [bound]) (fun r _ => all r)

/--
id: F1231
from: [I0194, F1226, F1230]
keywords: [GKR, retained endpoints, child fold, conditional soundness]

The curvature and all later messages may adapt to the old child fold at no additional cost when both scalar endpoints are retained.
-/
theorem scalarTail (a b : F) (k : F → F) (next : F → F → Tail F n)
    (bad : a ≠ 0 ∨ b ≠ 0) (s : Finset (F × V F (n+1)))
    (ok : ∀ x r, (x,r) ∈ s → follow a b (k x) (next x) r = 0) :
    bound (Q F) ((n+1)*2) s :=
  ignoreFold s _ _ fun x => scalar a b (k x) (next x) bad _
    (fun r e => ok x r (mem_filter.mp e).2)

/--
id: F1232
from: [I0194, F1228, F1230]
keywords: [LogUp-GKR, retained endpoints, child fold, conditional soundness]

The same conclusion holds with an additional fresh projection of raw numerator and denominator errors fixed before the two draws.
-/
theorem fractionTail (a b : F × F) (k : F → F → F) (next : F → F → F → Tail F n)
    (bad : a ≠ 0 ∨ b ≠ 0) (s : Finset (F × F × V F (n+1)))
    (ok : ∀ x t r, (x,t,r) ∈ s → follow (proj t a) (proj t b) (k x t) (next x t) r = 0) :
    bound (Q F) (1+(n+1)*2) s :=
  ignoreFold s _ _ fun x => fraction a b (k x) (next x) bad _
    (fun t r e => ok x t r (mem_filter.mp e).2)

end Akita.EndpointRisk
