import Akita.AsymmetricLeaf
import Akita.EndpointRisk

/-! I0289. Rank-one projection of an interior rational merge
and its price in a fixed arithmetic schedule. -/
namespace Akita.ProjectedFractions
open Finset Suffix EndpointRisk
noncomputable section
variable {F I : Type*} [Field F] {n : ℕ}

/--
id: F2003
from: [I0289, F1851, E02357]
keywords: [two fractions, polynomial, numerator product, rank one]

Bind both coefficients of the ordinary merge plus one cross
term before the fresh projection. -/
theorem mix (a b u v t : F) :
    (a+t*u)*(b+t*v) = a*b+t*(a*v+b*u)+t^2*(u*v) := by ring

/--
id: F2004
from: [I0289, E02357]
keywords: [Karatsuba, raw fraction, auxiliary product, upward pass]

Three products supply all three entries of the mixed gate. -/
theorem extra (a b u v : F) : (a+u)*(b+v)-a*b-u*v = a*v+b*u := by ring

/--
id: F2005
from: [I0289, F2003, E02357]
keywords: [projected siblings, fresh challenge, multilinear extension]

The third coordinate uses products before interpolation on the
Boolean suffix, just like the two ordinary coordinates. -/
theorem combine (s : Finset I) (w a b u v : I → F) (t : F) :
    (∑ i ∈ s, w i*((a i+t*u i)*(b i+t*v i))) =
      (∑ i ∈ s, w i*(a i*b i)) + t*(∑ i ∈ s, w i*(a i*v i+b i*u i)) +
      t^2*∑ i ∈ s, w i*(u i*v i) := by
  rw [mul_sum,mul_sum,← sum_add_distrib,← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  rw [mix]
  ring

def form (a : F × F × F) (r : F) := a.1+r*a.2.1+r^2*a.2.2

/--
id: F2006
from: [I0289, F0738, F1227, E02357]
keywords: [degree two, projected fraction, column error, root count]

A false denominator or numerator cannot be made correct by
requesting a different fixed second-order coefficient. -/
theorem project [Fintype F] [DecidableEq F] (a : F × F × F)
    (bad : a.1 ≠ 0 ∨ a.2.1 ≠ 0) (s : Finset F) (h : ∀ r ∈ s, form a r=0) :
    bound (Q F) 2 s := by
  let f : Polynomial F := Polynomial.C a.1 + Polynomial.C a.2.1 * Polynomial.X +
    Polynomial.C a.2.2 * Polynomial.X^2
  have size : f.natDegree ≤ 2 := by
    refine (Polynomial.natDegree_add_le ..).trans (max_le ?_ ?_)
    · refine (Polynomial.natDegree_add_le ..).trans (max_le (by simp) ?_)
      exact Polynomial.natDegree_mul_le.trans (by simp)
    · exact Polynomial.natDegree_mul_le.trans (by simp)
  have ne : f ≠ 0 := by
    intro e
    have c0 := congrArg (fun p : Polynomial F => p.coeff 0) e
    have c1 := congrArg (fun p : Polynomial F => p.coeff 1) e
    simp [f,Polynomial.coeff_add] at c0 c1
    exact bad.elim (fun k => k c0) (fun k => k c1)
  have small : s.card ≤ 2 := by
    refine (card_le_card (t:=f.roots.toFinset) ?_).trans
      ((Multiset.toFinset_card_le _).trans ((Polynomial.card_roots' _).trans size))
    intro r hr
    apply Multiset.mem_toFinset.mpr
    apply (Polynomial.mem_roots ne).mpr
    change f.eval r = 0
    simp only [f,Polynomial.eval_add,Polynomial.eval_mul,Polynomial.eval_C,
      Polynomial.eval_X,Polynomial.eval_pow]
    unfold form at h
    linear_combination h r hr
  exact Nat.mul_le_mul_right _ small

/--
id: F2007
from: [I0289, F0534, F1226, F2006, E02357]
keywords: [adaptive sumcheck, retained sibling, fraction layer, conditional risk]

Condition on both fixed raw triples. A false primary entry at
either sibling costs at most two field units before the d rounds. -/
theorem stage [Fintype F] [DecidableEq F] (a b : F × F × F)
    (k : F → F) (next : F → F → Tail F n)
    (bad : (a.1≠0 ∨ a.2.1≠0) ∨ (b.1≠0 ∨ b.2.1≠0)) (s : Finset (F × V F (n+1)))
    (ok : ∀ t r, (t,r) ∈ s → follow (form a t) (form b t) (k t) (next t) r=0) :
    bound (Q F) (2+(n+1)*2) s := by
  let fail := univ.filter fun t => form a t=0 ∧ form b t=0
  refine Suffix.join s fail _ _ _ ?_ ?_
  · rcases bad with h|h
    · exact project a h fail fun _ e => (mem_filter.mp e).2.1
    · exact project b h fail fun _ e => (mem_filter.mp e).2.2
  intro t ht
  refine EndpointRisk.scalar _ _ (k t) (next t) ?_ _ (fun _ e => ok t _ (mem_filter.mp e).2)
  by_contra! e
  exact ht (mem_filter.mpr ⟨mem_univ _,e⟩)

/--
id: F2008
from: [I0289, F2003, E02358]
keywords: [late coefficient, counterexample, adaptive cross term]

A cross coefficient chosen after the challenge could hide
arbitrary denominator and numerator errors off zero. -/
theorem repair (a b t : F) (nz : t≠0) :
    form (a,b,-(a+t*b)/t^2) t = 0 := by
  unfold form
  dsimp
  field_simp
  ring

/--
id: F2009
from: [I0289, F0731, E02360]
keywords: [one endpoint, normalized sumcheck, difference, Boolean weight]

Compute just one endpoint of each later round when accounting
for the public weight and the previous claim. -/
theorem choose [DecidableEq F] (a b x : F) :
    let S := (1-x)*a+x*b
    (if x=0 then b-S else (S-a)/x) = b-a := by
  dsimp only
  split
  · subst x
    simp
  · field_simp
    ring

/--
id: F2010
from: [I0289, E02360]
keywords: [rank two, fraction merge, mixed operand, raw endpoint]

The rank-two control needs only one transformed operand. It
recovers the raw numerator from a mixed endpoint and a denominator. -/
theorem control (a b u v t : F) :
    u*b+a*(v+t*b) = (u*b+a*v)+t*(a*b) ∧ v+t*b-t*b=v := by
  constructor <;> ring

/--
id: F2011
from: [I0289, F2004, F2009, F2010, E02360]
keywords: [field operations, weighted sumcheck, cross term, endpoint recovery]

With N=2m parents, the first message omits one endpoint. The
remaining m−1 pairs use one endpoint each across later rounds. -/
theorem ledger (m : ℕ) (pos : 1 ≤ m) :
    let direct := 2*m+7*m+10*(m-1)+1
    let full := 2*m+4*m+4*m+4*m+6*(m-1)
    let rounds := 4*m+6*(m-1)
    full = direct+(m+3) ∧
    ∀ extra : ℕ, rounds+extra<direct ↔ extra+3<9*m := by
  dsimp only
  constructor
  · omega
  · intro extra; omega

end
end Akita.ProjectedFractions
