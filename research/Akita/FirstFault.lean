import Akita.TileStars
import Akita.CutPath
import Akita.DeviceAuthor
import Akita.TwoPoints

/-! I0600. A selection made at a root can be priced using only that prefix.
The selections need not have equal length. All probabilities here are
finite cardinality ratios, conditional on fixed source tables. -/
namespace Akita.FirstFault
open Finset Suffix Polynomial

section Stopping
variable {Ω I J : Type*} [Fintype I] [DecidableEq I] {q d : ℕ}

/--
id: F4008
from: [I0600]
keywords: [conditional probability, finite tape, partition, uniform price]

A relative counting bound can be averaged over any partition. The
denominator is the size of the reference set, even for empty fibers.
-/
theorem average (s t : Finset Ω) (label : Ω → I)
    (each : ∀ i, (s.filter (fun w => label w = i)).card * q ≤
      d * (t.filter (fun w => label w = i)).card) :
    s.card * q ≤ d * t.card := by
  have split (u : Finset Ω) : u.card = ∑ i, (u.filter (fun w => label w = i)).card :=
    card_eq_sum_card_fiberwise fun _ _ => mem_univ _
  rw [split s, split t, sum_mul, mul_sum]
  exact sum_le_sum fun i _ => each i

variable [Fintype Ω]

/--
id: F4009
from: [I0600, F4008]
keywords: [stopping time, adaptive root, prefix, conditional soundness]

The selected index is determined at its own cut. A uniform bound on each
selected prefix therefore costs the largest branch budget once. The cut
may have a different type for each possible index. Give the all-correct
path its own label, with its own continuation requirement.
-/
theorem stop (s : Finset Ω) (label : Ω → I) (P : I → Type*)
    [∀ i, Fintype (P i)] [∀ i, DecidableEq (P i)]
    (cut : ∀ i, Ω → P i) (cost : I → ℕ) (cap : ∀ i, cost i ≤ d)
    (early : ∀ i x y, label x = i → cut i y = cut i x → label y = i)
    (each : ∀ i x, label x = i →
      (s.filter (fun w => cut i w = cut i x)).card * q ≤
      cost i * (univ.filter (fun w => cut i w = cut i x)).card) :
    bound q d s := by
  unfold bound
  rw [← card_univ]
  refine average s univ label fun i => ?_
  refine average _ _ (cut i) fun a => ?_
  by_cases h : ∃ x, label x = i ∧ cut i x = a
  · obtain ⟨x,hx,rfl⟩ := h
    have e (t : Finset Ω) :
        (t.filter (fun w => label w = i)).filter (fun w => cut i w = cut i x) =
        t.filter (fun w => cut i w = cut i x) := by
      ext w
      simp only [mem_filter]
      exact ⟨fun p => ⟨p.1.1,p.2⟩,fun p => ⟨⟨p.1,early i x w hx p.2⟩,p.2⟩⟩
    rw [e s, e univ]
    exact (each i x hx).trans (Nat.mul_le_mul_right _ (cap i))
  · have empty : (s.filter (fun w => label w = i)).filter (fun w => cut i w = a) = ∅ := by
      apply eq_empty_of_forall_notMem
      intro x hx
      simp only [mem_filter] at hx
      exact h ⟨x,hx.1.2,hx.2⟩
    simp [empty]

omit [Fintype Ω] in
/--
id: F4010
from: [I0600]
keywords: [first discrepancy, stopping rule, root order, nonanticipation]

Labels for the earliest false root have the required stopping property
whenever its prefix fixes all discrepancy bits through that index. A
final always-true bit can label the all-correct case.
-/
theorem earliest [LinearOrder J] (label : Ω → J) (wrong : Ω → J → Prop)
    (selected : ∀ x, wrong x (label x))
    (least : ∀ x j, wrong x j → label x ≤ j)
    (P : J → Type*) (cut : ∀ i, Ω → P i)
    (fixed : ∀ i x y, cut i y = cut i x → ∀ j ≤ i, wrong y j ↔ wrong x j)
    (i : J) (x y : Ω) (hx : label x = i) (same : cut i y = cut i x) :
    label y = i := by
  have wi : wrong x i := hx ▸ selected x
  have le := least y i ((fixed i x y same i le_rfl).mpr wi)
  exact le_antisymm le (hx ▸ least x _ ((fixed i x y same _ le).mp (selected y)))

/--
id: F4011
from: [I0600]
keywords: [residual random tape, uniform suffix, bijection, conditional probability]

An explicit bijection onto prefix and suffix converts the usual suffix
price into the exact relative bound required at a selected prefix.
-/
theorem fiber {A B : Type*} [Fintype B] [DecidableEq A] [DecidableEq B] [DecidableEq Ω]
    (s : Finset Ω) (e : Ω ≃ A × B) (p : A)
    (tail : bound q d (univ.filter (fun y : B => e.symm (p,y) ∈ s))) :
    (s.filter (fun w => (e w).1 = p)).card * q ≤
    d * (univ.filter (fun w => (e w).1 = p)).card := by
  have slice (u : Finset Ω) :
      (u.filter (fun w => (e w).1 = p)).card =
      (univ.filter (fun y : B => e.symm (p,y) ∈ u)).card := by
    refine card_bij (fun w _ => (e w).2) ?_ ?_ ?_
    · intro w hw
      obtain ⟨hw,h⟩ := mem_filter.mp hw
      simp [← h,hw]
    · intro w hw v hv h
      exact e.injective (Prod.ext ((mem_filter.mp hw).2.trans (mem_filter.mp hv).2.symm) h)
    · intro y hy
      exact ⟨e.symm (p,y),mem_filter.mpr ⟨(mem_filter.mp hy).2,by simp⟩,by simp⟩
  rw [slice s, slice univ]
  simpa [bound] using tail
end Stopping

section Steps
variable {F : Type} [Field F] {B : Type*} [Fintype B] [DecidableEq B]

def message (s a b c x : F) := a+x*(s-a-a)+x*(x-1)*(b+(x+1)*c)

/--
id: F4012
from: [I0600, F3886]
keywords: [cubic sumcheck, omitted linear coefficient, wire representation]

The degree-three reconstruction used by the device reader has the
omitted-endpoint basis of the cubic root bound. Set c to zero for
a degree-two message.
-/
theorem basis (s a b c x : F) : message s a b c x = TileStars.step s a b c x := by
  unfold message TileStars.step DeferredUpdates.nextClaim
  ring

variable [Fintype F] [DecidableEq F] {k n : ℕ}

/--
id: F4013
from: [I0600, F1229, F3886, F4012]
keywords: [cubic sumcheck, GKR, adaptive continuation, conditional probability]

After arbitrary fixed message coefficients, a false sum checked against
an actual cubic costs three units plus the remaining conditional bound.
-/
theorem cubic (s : Finset (F × B)) (g a b c : F) (p : F[X]) (hp : p.natDegree ≤ 3)
    (bad : g ≠ p.eval 0 + p.eval 1)
    (rest : ∀ x, message g a b c x ≠ p.eval x → bound (Q F) k (sectionAt s x)) :
    bound (Q F) (3+k) s := by
  refine EndpointRisk.push s (fun x => message g a b c x = p.eval x) _ _ _ ?_ rest
  have h := TileStars.risk g a b c p hp bad (univ.filter (fun x => message g a b c x = p.eval x))
    (fun x hx => (basis g a b c x).symm.trans (mem_filter.mp hx).2)
  exact Nat.mul_le_mul_right _ h

/--
id: F4014
from: [I0600, F0534, F1191]
keywords: [affine batch, terminal vector, adaptive continuation, carried discrepancy]

One nonzero component in a fixed list, or a nonzero incoming scalar,
suffices before fresh affine batching, regardless of the continuation.
-/
theorem carry (s : Finset (V F n × B)) (a : F) (e : V F n)
    (bad : e ≠ 0 ∨ a ≠ 0)
    (rest : ∀ u, a + AffineBatch.form e u ≠ 0 → bound (Q F) k (sectionAt s u)) :
    bound (Q F) (1+k) s := by
  refine Suffix.join s _ _ _ _ (GateProjection.affineLane a e bad) ?_
  exact fun u h => rest u (fun z => h (mem_filter.mpr ⟨mem_univ _,z⟩))

/--
id: F4015
from: [I0600, F1230, F1026]
keywords: [branch selection, scalar split, adaptive continuation, sumcheck]

An arbitrary split of an unequal total leaves one unequal component.
When each is separately enforced, selection before the next tape pays
the larger conditional bound. No independence of the split is assumed.
-/
theorem split {A : Type*} [Fintype A] [DecidableEq A]
    (s : Finset (A × B)) (v t r u : A → F) (bad : ∀ a, v a + r a ≠ t a + u a)
    (left : ∀ a, v a ≠ t a → bound (Q F) n (sectionAt s a))
    (right : ∀ a, r a ≠ u a → bound (Q F) k (sectionAt s a)) :
    bound (Q F) (max n k) s := by
  refine EndpointRisk.ignoreFold s _ _ fun a => ?_
  by_cases h : v a = t a
  · have ne : r a ≠ u a := fun e => bad a (by rw [h,e])
    exact ComparisonRisk.grow _ (right a ne) (le_max_right _ _)
  · exact ComparisonRisk.grow _ (left a h) (le_max_left _ _)
end Steps
end Akita.FirstFault
