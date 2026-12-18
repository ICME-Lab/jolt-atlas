import Akita.LocalExtraction

/-! I0717. Alternating sums over flips of a Boolean tag. -/
namespace Akita.TagDifference
open Finset
variable {B R : Type} [DecidableEq B] [CommRing R]

abbrev Seed (B : Type) := B → Bool
def onBit (t : Finset B) (x : Seed B) : Bool := decide (∀ i ∈ t, x i=true)
def holes (t : Finset B) (x : Seed B) := t.filter fun i => x i=false
def weight (w : Finset B) : ℤ := (-1:ℤ)^w.card
def toggle (w : Finset B) (x : Seed B) := fun i => if i ∈ w then !(x i) else x i
def flip (w : Finset B) : Equiv.Perm (Seed B) where
  toFun := toggle w
  invFun := toggle w
  left_inv x := by funext i; unfold toggle; split <;> simp
  right_inv x := by funext i; unfold toggle; split <;> simp

def diff (t : Finset B) (g : Finset B → R) :=
  ∑ w ∈ t.powerset, (weight w : R)*g w

omit [DecidableEq B] in
/--
id: F5399
from: [I0717, F5395, E05141, E05142]
keywords: [alternating weight, signed unit, absolute coefficient]

The integral cost of each term of the difference is one.
-/
theorem one (w : Finset B) : |weight w|=1 := by simp [weight,abs_pow]

/--
id: F5400
from: [I0702, I0717, F5092, E05141, E05143]
keywords: [finite differences, Boolean lattice, missing key, Mobius inversion]

The alternating sum vanishes whenever the read ignores one key.
-/
theorem cancel (t : Finset B) (g : Finset B → R) (a : B) (ha : a ∈ t)
    (same : ∀ w : Finset B, g (insert a w)=g w) : diff t g=0 := by
  let s := (t.erase a).powerset
  have drop (w : Finset B) (h : w ∈ s) : a ∉ w :=
    notMem_of_mem_powerset_of_notMem h (notMem_erase _ _)
  have both : Disjoint s (s.image (insert a)) := by
    refine disjoint_left.mpr ?_
    intro w hw e
    obtain ⟨u,_,rfl⟩ := mem_image.mp e
    exact drop _ hw (mem_insert_self _ _)
  have inj : Set.InjOn (insert a) (↑s : Set (Finset B)) := by
    intro u hu v hv eq
    have z := congrArg (fun q : Finset B => q.erase a) eq
    simpa only [erase_insert (drop _ hu),erase_insert (drop _ hv)] using z
  have split : t.powerset=s ∪ s.image (insert a) := by
    rw [← powerset_insert,insert_erase ha]
  rw [diff,split,sum_union both,sum_image inj,← sum_add_distrib]
  apply sum_eq_zero
  intro w hw
  rw [same]
  simp [weight,card_insert_of_notMem (drop _ hw),pow_succ]

/--
id: F5401
from: [I0717, F5400, E05141, E05143]
keywords: [incomparable tags, antichain, vanishing mixed difference]

An arbitrary function of another product bit drops out if the
target tag contains a key not in that product.
-/
theorem off (t u : Finset B) (x : Seed B) (miss : ¬t ⊆ u) (g : Bool → R) :
    diff t (fun w => g (onBit u (flip w x)))=0 := by
  obtain ⟨a,ha,notin⟩ := not_subset.mp miss
  apply cancel _ _ a ha
  intro w
  dsimp only
  congr 1
  have e (i : B) (hi : i ∈ u) : flip (insert a w) x i=flip w x i := by
    have ne : i≠a := by rintro rfl; exact notin hi
    simp [flip,toggle,ne]
  unfold onBit
  apply decide_eq_decide.mpr
  exact ⟨fun h i hi => (e i hi).symm.trans (h i hi),fun h i hi => (e i hi).trans (h i hi)⟩

/--
id: F5402
from: [I0717, E05141, E05143]
keywords: [Boolean monomial, unique flip, all ones, product support]

Exactly one flip subset of the target tag makes its product true.
-/
theorem active (t w : Finset B) (x : Seed B) (h : w ⊆ t) :
    onBit t (flip w x)=true ↔ w=holes t x := by
  simp only [onBit,decide_eq_true_eq,flip,Equiv.coe_fn_mk,toggle]
  constructor
  · intro k
    ext i
    rw [holes,mem_filter]
    by_cases m : i ∈ t
    · have z := k i m
      cases e : x i <;> simp [e,m] at z ⊢ <;> tauto
    · exact ⟨fun p => False.elim (m (h p)),fun p => False.elim (m p.1)⟩
  · rintro rfl i hi
    cases e : x i <;> simp [holes,e,hi]

/--
id: F5403
from: [I0717, F5400, F5402, E05141, E05143]
keywords: [isolated coefficient, sign of flip, nonempty target, Boolean derivative]

For a nonempty target the same difference returns the jump from
false to true, up to the sign of the unique activating subset.
-/
theorem hit (t : Finset B) (x : Seed B) (ne : t.Nonempty) (g : Bool → R) :
    diff t (fun w => g (onBit t (flip w x)))=(weight (holes t x) : R)*(g true-g false) := by
  obtain ⟨a,ha⟩ := ne
  have z := cancel t (fun _ => g false) a ha (fun _ => rfl)
  have h : holes t x ∈ t.powerset := mem_powerset.mpr (filter_subset _ _)
  rw [← sub_zero (diff t _),← z,diff,diff,← sum_sub_distrib,sum_eq_single_of_mem _ h]
  · rw [(active _ _ _ (mem_powerset.mp h)).mpr rfl,mul_sub]
  · intro w hw wne
    have e : onBit t (flip w x)≠true := fun k => wne ((active _ _ _ (mem_powerset.mp hw)).mp k)
    rw [Bool.eq_false_iff.mpr e,sub_self]

end Akita.TagDifference
