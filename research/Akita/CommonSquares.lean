import Akita.SignProducts
import Akita.EntryPrices

/-! I0360. Project four square claims through two physical
address coordinates and one adaptively chosen scalar. -/
namespace Akita.CommonSquares
open Finset RowCheck Suffix EntryPrices WeightedRound
open LowProjection (mix)
noncomputable section
variable {F I : Type*} [Field F] {d : ℕ}

def test (a b c h s p : F) (k : F) :=
  (1-p)^2*(a-s^2*c) + p^2*(b-s^2*h) + 2*p*(1-p)*k

/--
id: F2491
from: [I0360, F0406, F0809, F2003, F2489, E02649]
keywords: [RMSNorm, four energies, sign, adaptive cross sum, difference of squares]

After s one weighted sum of two cross products suffices.
All terms have the same Boolean row weights. -/
theorem gates (t : Finset I) (w x y u v : I → F) (s p : F) :
    (∑ i ∈ t, w i*((mix p (x i) (y i)+s*mix p (u i) (v i))*
                    (mix p (x i) (y i)-s*mix p (u i) (v i)))) =
      test (∑ i ∈ t, w i*x i^2) (∑ i ∈ t, w i*y i^2)
        (∑ i ∈ t, w i*u i^2) (∑ i ∈ t, w i*v i^2) s p
        (∑ i ∈ t, w i*(x i*y i-s^2*u i*v i)) := by
  unfold test
  simp only [mul_sum,← sum_sub_distrib,← sum_add_distrib]
  exact sum_congr rfl fun _ _ => by unfold mix; ring

/--
id: F2492
from: [I0360, F2008, F2491, E02649]
keywords: [challenge timing, adaptive scalar, false energies]

An unrestricted cross sum supplied after p can erase any
energy discrepancy whenever the cross coefficient is nonzero. -/
theorem late (a b c h s p : F) (ok : 2*p*(1-p)≠0) :
    ∃ k, test a b c h s p k=0 := by
  refine ⟨-((1-p)^2*(a-s^2*c)+p^2*(b-s^2*h))/(2*p*(1-p)),?_⟩
  unfold test
  rw [mul_div_cancel₀ _ ok,add_neg_cancel]

def plane (g : Row (d+1) → F) (b : Bool) : Row d → F :=
  fun i => g (Fin.cons b i)

/--
id: F2493
from: [I0360, F0406, F1484, F2491, E02649]
keywords: [physical address, multilinear evaluation, one coordinate, Akita]

The weighted interpolation is a physical point independently
of the role played by the coordinate during the reduction. -/
theorem point (g : Row (d+1) → F) (r : V F d) (p : F) :
    project g (Fin.cons p r) =
      mix p (project (plane g false) r) (project (plane g true) r) := by
  unfold project
  rw [← Equiv.sum_comp (Fin.consEquiv (fun _ : Fin (d+1) => Bool)),
    Fintype.sum_prod_type,Fintype.sum_bool]
  have cons (b : Bool) (i : Row d) :
      (Fin.consEquiv (fun _ : Fin (d+1) => Bool)) (b,i) = Fin.cons b i := rfl
  simp only [cons,eqWeight,Fin.prod_univ_succ,Fin.cons_zero,Fin.cons_succ,
    Bool.false_eq_true,if_true,if_false,plane,mix]
  rw [← sum_add_distrib,← sum_sub_distrib,mul_sum,← sum_add_distrib]
  exact sum_congr rfl fun _ _ => by ring

/--
id: F2494
from: [I0360, F1484, F2491, F2493, E02649]
keywords: [single Akita point, common query, physical transpose, deferred coordinate]

Bind two terminal readings before the last coefficient. One
evaluation on the unmodified table checks their interpolation. -/
theorem packed (g : Row (d+2) → F) (r : V F d) (p z : F) :
    project g (Fin.cons z (Fin.cons p r)) =
      mix z (mix p (project (plane (plane g false) false) r)
                   (project (plane (plane g false) true) r))
            (mix p (project (plane (plane g true) false) r)
                   (project (plane (plane g true) true) r)) := by
  rw [point,point,point]

variable [Fintype F] [DecidableEq F]

/--
id: F2495
from: [I0360, F0738, F1221, F2491, E02649]
keywords: [nonzero endpoint, quadratic interpolation, weighted sumcheck]

Any choice of curvature leaves at most two zero evaluations
if either endpoint is false. -/
theorem quadratic (a b k : F) (bad : a≠0 ∨ b≠0) (s : Finset F)
    (ok : ∀ p ∈ s, (1-p)*a+p*b+p*(p-1)*k=0) : bound (Q F) 2 s := by
  let x : F := if a=0 then 1 else 0
  have ne : (1-x)*a+x*b ≠ 0 := by
    by_cases h : a=0
    · simp [x,h,bad.resolve_left (not_not.mpr h)]
    simp [x,h]
  have small := roots x ((1-x)*a+x*b) (b-a) k (0 : Polynomial F) (by simp)
    (by simpa using ne) s (by
      intro p hp
      rw [EndpointRisk.first,Polynomial.eval_zero]
      linear_combination ok p hp)
  exact Nat.mul_le_mul_right _ small

/--
id: F2496
from: [I0360, F0534, F2006, F2491, F2492, F2495, E02649]
keywords: [adaptive cross claim, two challenges, error bound, four squares]

Fix four energy differences before s. Permit an arbitrary
difference in the cross sum as a function of that draw. -/
theorem localRisk (a b c h : F) (bad : a≠0 ∨ b≠0 ∨ c≠0 ∨ h≠0)
    (k : F → F) (s : Finset (F × F))
    (ok : ∀ u p, (u,p) ∈ s → test a b c h u p (k u)=0) : bound (Q F) 4 s := by
  let fail := univ.filter fun u => a-u^2*c=0 ∧ b-u^2*h=0
  refine Suffix.join s fail _ 2 2 ?_ ?_
  · by_cases e : a≠0 ∨ a-c≠0
    · refine quadratic a (a-c) (-c) e fail fun u hu => ?_
      linear_combination (mem_filter.mp hu).2.1
    have good : b≠0 ∨ b-h≠0 := by
      by_contra! s
      push Not at e
      exact bad.elim (fun p => p e.1) (fun p => p.elim (fun q => q s.1)
        (fun q => q.elim (fun r => r (by linear_combination e.1-e.2))
          (fun r => r (by linear_combination s.1-s.2))))
    refine quadratic b (b-h) (-h) good fail fun u hu => ?_
    linear_combination (mem_filter.mp hu).2.2
  intro u hu
  have ne : a-u^2*c≠0 ∨ b-u^2*h≠0 := by
    by_contra! e
    exact hu (mem_filter.mpr ⟨mem_univ _,e⟩)
  refine quadratic _ _ (a-u^2*c+(b-u^2*h)-2*k u) ne _ ?_
  intro p hp
  have z := ok u p (mem_filter.mp hp).2
  unfold test at z
  linear_combination z

/--
id: F2497
from: [I0360, F0534, F1487, F2496, E02649]
keywords: [fixed errors, common equality weights, row projection, adaptive cross total]

An arbitrary false square table costs the row dimension plus
four field units, including adaptive choice after both prefixes. -/
theorem rows (a b c h : Row d → F) (j : Row d)
    (bad : a j≠0 ∨ b j≠0 ∨ c j≠0 ∨ h j≠0)
    (k : V F d → F → F) (s : Finset (V F d × F × F))
    (ok : ∀ r u p, (r,u,p) ∈ s →
      test (project a r) (project b r) (project c r) (project h r) u p (k r u)=0) :
    bound (Q F) (d+4) s := by
  let fail := univ.filter fun r =>
    project a r=0 ∧ project b r=0 ∧ project c r=0 ∧ project h r=0
  refine Suffix.join s fail _ d 4 ?_ ?_
  · rcases bad with h1|h2|h3|h4
    · exact oneBlock a j h1 (Equiv.refl _) fail fun _ e => (mem_filter.mp e).2.1
    · exact oneBlock b j h2 (Equiv.refl _) fail fun _ e => (mem_filter.mp e).2.2.1
    · exact oneBlock c j h3 (Equiv.refl _) fail fun _ e => (mem_filter.mp e).2.2.2.1
    · exact oneBlock h j h4 (Equiv.refl _) fail fun _ e => (mem_filter.mp e).2.2.2.2
  intro r hr
  refine localRisk _ _ _ _ ?_ (k r) _ fun u p e => ok r u p (mem_filter.mp e).2
  by_contra! z
  exact hr (mem_filter.mpr ⟨mem_univ _,z⟩)

/--
id: F2498
from: [I0360, F0931, F2494, E02649]
keywords: [single evaluation, affine mix, endpoint binding]

Any wrong terminal pair survives at most one final address. -/
theorem endRisk (a b : F) (bad : a≠0 ∨ b≠0) (s : Finset F)
    (ok : ∀ z ∈ s, mix z a b=0) : bound (Q F) 1 s := by
  refine PackedForest.errors a b bad s fun z hz => ?_
  unfold mix at ok
  linear_combination ok z hz

end
end Akita.CommonSquares
