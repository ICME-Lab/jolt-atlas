import Akita.ScalarLeaf

/-! I0777. An ordinary successor can consume the two mixed claims
directly. The two transitions share a tag, never a second projection. -/
namespace Akita.AlternatingRank
open Finset Suffix EndpointRisk ProjectedFractions
variable {F : Type} {I : Type*} [Field F] {n : ℕ}

/--
id: F5820
from: [I0777, F2005, F5567, E05498]
keywords: [interior projection, reversed coefficients, numerator product, inherited tag]

The first transition returns numerator plus tag times denominator
at each child. The correction is the constant coefficient.
-/
theorem first (s : Finset I) (w a b u v : I → F) (t : F) :
    (∑ i ∈ s, w i*((u i+t*a i)*(v i+t*b i))) =
      (∑ i ∈ s, w i*(u i*v i))+t*(∑ i ∈ s, w i*(u i*b i+a i*v i))+
        t^2*∑ i ∈ s, w i*(a i*b i) :=
  by simpa only [show ∀ i, v i*a i=a i*v i from fun i => mul_comm _ _] using combine s w u v a b t

/--
id: F5821
from: [I0777, F2010, F5820]
keywords: [second transition, rank two, retained scalar, raw endpoint]

The actual rank-two gate accepts exactly the inherited scalar.
The tag may be zero.
-/
theorem second (s : Finset I) (w a b u v : I → F) (t : F) :
    (∑ i ∈ s, w i*((u i*b i+a i*v i)+t*(a i*b i))) =
      ∑ i ∈ s, w i*(u i*b i+a i*(v i+t*b i)) := by
  exact sum_congr rfl fun i _ => by rw [(control (a i) (b i) (u i) (v i) t).1]

/--
id: F5822
from: [I0777, F2006, F2007, E05499]
keywords: [fixed correction, degree two, nonzero denominator, zero tag]

If the correction and numerator discrepancies both vanish,
only zero can repair the remaining denominator error.
-/
theorem roots [Fintype F] [DecidableEq F] (a : F × F × F)
    (bad : a.2.1≠0 ∨ a.2.2≠0)
    (s : Finset F) (ok : ∀ t ∈ s, form a t=0) : bound (Q F) 2 s := by
  by_cases h : a.1≠0 ∨ a.2.1≠0
  · exact ProjectedFractions.project a h s ok
  push Not at h
  have hd : a.2.2≠0 := bad.resolve_left (not_not.mpr h.2)
  have sub : s ⊆ ({0} : Finset F) := by
    intro t ht
    have p := ok t ht
    simpa [form,h.1,h.2,hd] using p
  have cap : s.card≤2 := (card_le_card sub).trans (by simp)
  exact Nat.mul_le_mul_right _ cap

/--
id: F5823
from: [I0777, F0534, F1226, F2007, F5822]
keywords: [first scalar layer, reversed projection, adaptive risk, raw error]

The first layer has a correction before its fresh tag.
Its later messages may depend on the tag and all previous draws.
-/
theorem stageOne [Fintype F] [DecidableEq F] (a b : F × F × F)
    (k : F → F) (next : F → F → Tail F n)
    (bad : (a.2.1≠0 ∨ a.2.2≠0) ∨ (b.2.1≠0 ∨ b.2.2≠0))
    (s : Finset (F × V F (n+1)))
    (ok : ∀ t r, (t,r) ∈ s → follow (form a t) (form b t) (k t) (next t) r=0) :
    bound (Q F) (2+(n+1)*2) s := by
  let fail := univ.filter fun t => form a t=0 ∧ form b t=0
  refine Suffix.join s fail _ _ _ ?_ ?_
  · rcases bad with h|h
    · exact roots a h fail fun _ e => (mem_filter.mp e).2.1
    · exact roots b h fail fun _ e => (mem_filter.mp e).2.2
  intro t ht
  refine EndpointRisk.scalar _ _ (k t) (next t) ?_ _ (fun _ e => ok t _ (mem_filter.mp e).2)
  by_contra! e
  exact ht (mem_filter.mpr ⟨mem_univ _,e⟩)

/--
id: F5824
from: [I0777, F1229, F1231, F4369, F5569, F5821, F5823]
keywords: [two layers, conditional risk, inherited tag, mixed endpoints]

Only a fixed scalar discrepancy is needed at each sibling of
the second check. Allow both messages to adapt after every draw.
The child coordinate remains in the sample space.
-/
theorem risk [Fintype F] [DecidableEq F] (a b : F × F × F)
    (k : F → F) (next : F → F → Tail F n)
    (bad : (a.2.1≠0 ∨ a.2.2≠0) ∨ (b.2.1≠0 ∨ b.2.2≠0))
    (u v : F × V F (n+1) → F)
    (ends : ∀ t r, follow (form a t) (form b t) (k t) (next t) r ≠ 0 →
      u (t,r) ≠ 0 ∨ v (t,r) ≠ 0)
    (p : F × V F (n+1) → F → F)
    (later : F × V F (n+1) → F → F → Tail F (n+1))
    (s : Finset ((F × V F (n+1)) × (F × V F (n+2))))
    (ok : ∀ y x r, (y,(x,r)) ∈ s → follow (u y) (v y) (p y x) (later y x) r=0) :
    bound (Q F) (2+(n+1)*2+(n+2)*2) s := by
  let done : F × V F (n+1) → Prop := fun y =>
    follow (form a y.1) (form b y.1) (k y.1) (next y.1) y.2 = 0
  classical
  refine EndpointRisk.push s done _ _ _ ?_ ?_
  · exact stageOne a b k next bad _ fun _ _ h => (mem_filter.mp h).2
  rintro ⟨t,r⟩ h
  exact scalarTail _ _ (p (t,r)) (later (t,r)) (ends t r h) _
    fun x z e => ok (t,r) x z (mem_filter.mp e).2

/--
id: F5825
from: [I0777, F2004, F2011, F5573, F5824]
keywords: [operation ledger, recomputed correction, wire size, interactive loss]

Hold the second layer fixed. Two extra correction fields replace
two outgoing coordinates. One fresh projection replaces two.
-/
theorem ledger (m d : ℕ) (hm : 1≤m) :
    let direct := 2*m+7*m+10*(m-1)+1
    let scalar := 4*m+4*m+6*(m-1)
    (scalar+2*m < direct ↔ 1<m) ∧ (scalar+4*m < direct ↔ 3<m) ∧
    2+(1+2*(d-1))+2=1+2*(d-1)+4 ∧
    2+2*d+2*(d+1)=(1+2*d)+(1+2*(d+1)) := by
  dsimp only
  omega

end Akita.AlternatingRank
