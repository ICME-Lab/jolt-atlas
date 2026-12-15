import Akita.PairedKeys
import Akita.EndpointRisk

/-! I0342. One extra quadratic reduction suffices to return
from a paired histogram to the original linear endpoints. -/
namespace Akita.PairedProduct
open Finset PairedKeys DirectBins
open Suffix (Q bound sectionAt)
noncomputable section
variable {F I J K : Type*} [Field F]

def dir (t : F) (x : I → F) (w : J → I → F) : Option J → I → F
  | none, _ => 1
  | some j, i => (x i+t)*w j i

def targets (t : F) (m : K × Bool → J × Bool → F) (h : K × Bool → F)
    (k : K × Bool) : Option J → F
  | none => h k
  | some j => m k (j,true)+t*m k (j,false)

/--
id: F2388
from: [I0342, F2386, E02599]
keywords: [affine projection, paired moments, common shift, guard]

Each direction after the first draw is a linear combination of
the two moments bound before the draw.
-/
theorem moments (t : F) (s : Finset I) (x y : I → F)
    (w : J → I → F) (j : J) (f : F → F) :
    AffineLookup.read s y (dir t x w (some j)) f =
      AffineLookup.read s y (weights x w (j,true)) f +
        t*AffineLookup.read s y (weights x w (j,false)) f := by
  unfold AffineLookup.read dot
  rw [mul_sum,← sum_add_distrib]
  exact sum_congr rfl fun _ _ => by simp [dir,weights]; ring

/--
id: F2389
from: [I0342, F2365, E02599]
keywords: [mixed direction, common shift, factored weight]

Only one linear combination of the original weights is needed.
-/
theorem mixture [Fintype J] (x : I → F) (w : J → I → F)
    (t : F) (r : Option J → F) (i : I) :
    column (fun _ => 0) r (dir t x w) i =
      r none + (x i+t)*(∑ j, r (some j)*w j i) := by
  simp only [column,DirectBins.fold,zero_add,Fintype.sum_option,dir,mul_one,mul_sum]
  congr 1
  exact sum_congr rfl fun _ _ => by ring

def right (C t A B x u : F) := A*(C+t-x)+B*u

/--
id: F2390
from: [I0342, F1992, F2382, F2389, E02599]
keywords: [quadratic terminal, paired lookup, one product, public offset]

One scalar product plus a known correction checks both the
quadratic address and the private moment at arbitrary coefficients.
-/
theorem product (s : Finset I) (C t g : F) (A B x u : I → F) :
    (∑ i ∈ s, (A i*key C (x i) + B i*(g+(x i+t)*u i))) =
      (∑ i ∈ s, (x i+t)*right C t (A i) (B i) (x i) (u i)) +
      ∑ i ∈ s, (B i*g-A i*t*(C+t)) := by
  rw [← sum_add_distrib]
  exact sum_congr rfl fun _ _ => by unfold key right; ring

/--
id: F2391
from: [I0342, F2374, F2390, E02599]
keywords: [quadratic endpoint, affine batch, linear read, physical transpose]

Project the two operand readings only after both are bound.
The residual checks use the original key and unshifted weight.
-/
theorem terminal (s : Finset I) (C t z : F) (A B x u R : I → F) :
    (∑ i ∈ s, R i*(x i+t)) + z*(∑ i ∈ s, R i*right C t (A i) (B i) (x i) (u i)) =
      (∑ i ∈ s, R i*(t+z*A i*(C+t))) +
      ∑ i ∈ s, (R i*(1-z*A i)*x i+R i*z*B i*u i) := by
  rw [mul_sum,← sum_add_distrib,← sum_add_distrib]
  exact sum_congr rfl fun _ _ => by unfold right; ring

variable [Fintype F] [DecidableEq F]

/--
id: F2392
from: [I0342, F1227, F2391, E02599]
keywords: [linear repair, endpoint projection, fixed prefix]

An incorrect pair of operand claims passes an honest affine
projection for at most one coefficient.
-/
theorem mixBound (a b u v : F) (bad : a≠u ∨ b≠v)
    (s : Finset F) (ok : ∀ t ∈ s, a+t*b=u+t*v) : bound (Q F) 1 s := by
  refine EndpointRisk.project (a-u,b-v) ?_ s ?_
  · intro h
    exact bad.elim (fun e => e (sub_eq_zero.mp (congrArg Prod.fst h)))
      (fun e => e (sub_eq_zero.mp (congrArg Prod.snd h)))
  intro t ht
  simp only [TreeEndpoints.proj]
  linear_combination ok t ht

def erased (C : F) (s : Finset I) (x : I → F) (w : J → I → F)
    (f : K → F → F) (m : K × Bool → J × Bool → F) (t : F) :=
  ∀ k j, m k (j,true)+t*m k (j,false) =
    AffineLookup.read s (key C ∘ x) (dir t x w (some j)) (parts C f k)

/--
id: F2393
from: [I0342, F2386, F2388, F2392, E02599]
keywords: [projected moments, diagonal sum, adaptive transcript, error]

A wrong diagonal sum fixes at least one wrong moment pair. The
initial shift can erase every discrepancy for at most one value.
-/
theorem eraseBound (C : F) (s : Finset I) (x : I → F)
    (w : J → I → F) (f : K → F → F) (m : K × Bool → J × Bool → F)
    (bad : ∃ k j, m (k,false) (j,false)+m (k,true) (j,true) ≠
      AffineLookup.read s x (w j) (f k))
    (v : Finset F) (ok : ∀ t ∈ v, erased C s x w f m t) : bound (Q F) 1 v := by
  obtain ⟨k,j,h⟩ := bad
  rw [recover C] at h
  let a (l : K × Bool) (b : Bool) :=
    AffineLookup.read s (key C ∘ x) (weights x w (j,b)) (parts C f l)
  have one : ∃ l, m l (j,true) ≠ a l true ∨ m l (j,false) ≠ a l false := by
    by_contra! all
    exact h (congrArg₂ (·+·) (all (k,false)).2 (all (k,true)).1)
  obtain ⟨l,ne⟩ := one
  refine mixBound _ _ _ _ ne v fun t ht => ?_
  have e := ok t ht l j
  rw [moments] at e
  exact e

variable [Fintype J] [DecidableEq J] {p : ℕ} [CharP F p]

/--
id: F2394
from: [I0342, F0534, F1967, F2383, F2384, F2393, E02599]
keywords: [weighted lookup, one extra product, shared shift, two poles, soundness]

With one separate unit guard the loss is two field units plus
the squared comparison cost. The late table can depend on both
weight draws and is fixed before the poles.
-/
theorem risk (C : ℕ) (hc : C<p) (s : Finset I) (small : s.card<p)
    (x : I → F) (w : J → I → F) (f : K → F → F)
    (m : K × Bool → J × Bool → F) (h : K × Bool → F)
    (bad : (∃ i ∈ s, ¬∃ n : ℕ, n≤C ∧ x i=n) ∨
      ∃ k j, m (k,false) (j,false)+m (k,true) (j,true) ≠ AffineLookup.read s x (w j) (f k))
    (c : F → (Option J → F) → F → F)
    (a : Finset (F × (Option J → F) × F × F))
    (table : ∀ z ∈ a, ∀ l, DirectBins.fold z.2.1 0 (targets z.1 m h l) =
      dot (keys F C) (c z.1 z.2.1) (parts (C:F) f l))
    (poles : ∀ z ∈ a, ColumnLookup.passes s (key (C:F) ∘ x)
      (column (fun _ => 0) z.2.1 (dir z.1 x w)) (keys F C) (c z.1 z.2.1) z.2.2.1 ∧
      ColumnLookup.passes s (key (C:F) ∘ x)
      (column (fun _ => 0) z.2.1 (dir z.1 x w)) (keys F C) (c z.1 z.2.1) z.2.2.2) :
    bound (Q F*Q F) (Q F + (Q F+(s.card+(C/2+1)-1)*(s.card+(C/2+1)-1))) a := by
  classical
  let safe (t : F) :=
    (∀ i ∈ s, ∃ n : ℕ, n≤C ∧ x i=n) ∧ erased (C:F) s x w f m t
  let v := univ.filter safe
  have first : bound (Q F) 1 v := by
    rcases bad with ⟨i,hi,e⟩|e
    · have ve : v=∅ := eq_empty_iff_forall_notMem.mpr fun t ht =>
        e ((mem_filter.mp ht).2.1 i hi)
      simp [ve,bound]
    · exact eraseBound (C:F) s x w f m e v fun _ ht => (mem_filter.mp ht).2.2
  refine Suffix.join a v _ _ _ ?_ ?_
  · unfold bound at *
    rw [one_mul] at first
    rw [← mul_assoc,mul_comm (Q F) (Fintype.card F)]
    exact Nat.mul_le_mul_right _ first
  intro t ht
  rw [← count F hc]
  apply AffineLookup.risk s (keys F C) (key (C:F) ∘ x) (fun _ => 0) (dir t x w) none
    (by intros; rfl) small (parts (C:F) f) (fun _ => 0) (targets t m h) _ (c t)
    (sectionAt a t) (fun z hz => table (t,z) (mem_filter.mp hz).2)
    (fun z hz => poles (t,z) (mem_filter.mp hz).2)
  by_contra! good
  refine ht (mem_filter.mpr ⟨mem_univ _,?_,?_⟩)
  · exact fun i hi => (covers C (x i)).mp (good.1 i hi)
  · exact fun k j => (good.2 k).2 (some j)

end
end Akita.PairedProduct
