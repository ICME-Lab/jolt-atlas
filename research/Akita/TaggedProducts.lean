import Akita.AnchoredTags
import Akita.TwoPoints

/-! I0322. A product identity supplies the local residual witnesses
and the directional marker count, including for repeated entries. -/
namespace Akita.TaggedProducts
open Finset Polynomial AnchoredTags
noncomputable section
variable {F I : Type*} [Field F]

def poly (s : Multiset F) := (s.map fun a => X - C a).prod
def product (s : Multiset F) (z : F) := (s.map fun a => z-a).prod

/--
id: F2285
from: [I0322, E02528]
keywords: [product polynomial, multiset, repeated keys, occurrence]

Formal equality preserves multiplicities. Evaluation gives the
product of the shifted field entries, including repeated shifts.
-/
theorem formal (a b : Multiset F) (z : F) :
    (poly a = poly b ↔ a=b) ∧ eval z (poly a) = product a z ∧
      (poly a).natDegree = a.card := by
  refine ⟨⟨fun h => ?_,fun h => by rw [h]⟩,?_,natDegree_multiset_prod_X_sub_C_eq_card _⟩
  · simpa [poly,roots_multiset_prod_X_sub_C] using congrArg Polynomial.roots h
  · simp [poly,product,eval_multiset_prod,Multiset.map_map]

/--
id: F2286
from: [I0322, F2285, F1468, E02528]
keywords: [two poles, fixed product, multiplicity, independent trials, root count]

Two evaluations of the same two different multisets. Later
messages can depend on the ordered pair of poles.
-/
theorem two {a b : Multiset F} (bad : a ≠ b) (ok : Finset (F × F))
    (force : ∀ z ∈ ok, product a z.1 = product b z.1 ∧ product a z.2 = product b z.2) :
    ok.card ≤ max a.card b.card ^ 2 := by
  classical
  let P := poly a - poly b
  have ne : P ≠ 0 := sub_ne_zero.mpr (mt (formal a b 0).1.mp bad)
  have root (x : F) (h : product a x = product b x) : x ∈ P.roots.toFinset := by
    rw [Multiset.mem_toFinset,mem_roots ne,IsRoot.def]
    unfold P
    rw [eval_sub,(formal a b x).2.1,(formal b a x).2.1,h,sub_self]
  have sub : ok ⊆ P.roots.toFinset ×ˢ P.roots.toFinset := by
    intro z hz
    exact mem_product.mpr ⟨root _ (force _ hz).1,root _ (force _ hz).2⟩
  have c : P.roots.toFinset.card ≤ max a.card b.card := by
    refine (Multiset.toFinset_card_le _).trans ((card_roots' P).trans ?_)
    have bound := natDegree_sub_le (poly a) (poly b)
    rw [(formal a b 0).2.2,(formal b a 0).2.2] at bound
    exact bound
  refine (card_le_card sub).trans ?_
  rw [card_product,sq]
  exact Nat.mul_le_mul c c

def table (κ : F) (M : ℤ) (H : ℕ) (a : Multiset (ℤ × ℤ)) :=
  Multiset.replicate H (κ*M) + a.map (fun x => (x.1:F)+κ*x.2)

/--
id: F2287
from: [I0322, F2281, E02528]
keywords: [marker multiplicity, histogram, repeated key, multiset mapping]

Matching all scalar keys forces at least H possible marked hits.
-/
theorem copies [DecidableEq F] (s : Finset I) (k : I → F) (κ : F) (M : ℤ)
    (H : ℕ) (a : Multiset (ℤ × ℤ)) (eq : s.val.map k = table κ M H a) :
    H ≤ #{i ∈ s | κ*M=k i} := by
  rw [card_def,filter_val,← Multiset.count_map,eq,table,Multiset.count_add,
      Multiset.count_replicate_self]
  exact Nat.le_add_right _ _

/--
id: F2288
from: [I0322, F2281, F2287, E02528]
keywords: [typed histogram, marker preference, residual witnesses, multiplicity]

When a field value could be the marker, select that explanation.
The declared ordinary rows may repeat. No inverse map is needed.
-/
theorem witnesses (s : Finset I) (k : I → F) (κ : F) (M : ℤ)
    (H : ℕ) (a : Multiset (ℤ × ℤ)) (eq : s.val.map k = table κ M H a) :
    ∃ rem hit : I → ℤ, H ≤ #{i ∈ s | hit i=M} ∧
      ∀ i ∈ s, k i=(rem i:F)+κ*hit i ∧
        ((rem i=0 ∧ hit i=M) ∨ (rem i,hit i) ∈ a) := by
  classical
  have chooseOne (i : I) : ∃ r t : ℤ, (κ*M=k i → t=M) ∧
      (i ∈ s → k i=(r:F)+κ*t ∧ ((r=0 ∧ t=M) ∨ (r,t) ∈ a)) := by
    by_cases h : κ*M=k i
    · exact ⟨0,M,fun _ => rfl,fun _ => ⟨by simp [h],Or.inl ⟨rfl,rfl⟩⟩⟩
    by_cases g : i ∈ s
    · have mem : k i ∈ s.val.map k := Multiset.mem_map.mpr ⟨i,g,rfl⟩
      rw [eq,table,Multiset.mem_add,Multiset.mem_replicate] at mem
      rcases mem with e|e
      · exact (h e.2.symm).elim
      obtain ⟨⟨r,t⟩,ht,et⟩ := Multiset.mem_map.mp e
      exact ⟨r,t,fun z => (h z).elim,fun _ => ⟨et.symm,Or.inr ht⟩⟩
    exact ⟨0,M,fun _ => rfl,fun z => (g z).elim⟩
  choose rem hit g using chooseOne
  refine ⟨rem,hit,(copies s k κ M H a eq).trans (card_le_card ?_),fun i => (g i).2⟩
  intro i hi
  obtain ⟨m,e⟩ := mem_filter.mp hi
  exact mem_filter.mpr ⟨m,(g i).1 e⟩

def query (m : I → F) (κ : F) (score start tag : I → ℤ) (i : I) :=
  m i - score i - start i + κ * tag i

def right (M r t : ℤ) (a : Multiset (ℤ × ℤ)) :=
  (r=0 ∧ t=M) ∨ (r,t) ∈ a

/--
id: F2289
from: [I0322, I0321, F2282, F2288, E02528]
keywords: [attained maximum, typed product, variable interval, arbitrary row reference]

Local semantic conclusion of matching the tagged histogram. The
spread premise covers mismatched types before the recovery proof.
-/
theorem decode {κ : F} {M B : ℤ} (sep : Separated κ M B)
    (cells : Finset I) (score start tag : I → ℤ) (m : I → F) (w : I → I)
    (a : Multiset (ℤ × ℤ)) (H : ℕ) (marks : #{i ∈ cells | tag i=M} ≤ H)
    (tt : ∀ i ∈ cells, 0 ≤ tag i ∧ tag i ≤ M)
    (th : ∀ x ∈ a, 0 ≤ x.2 ∧ x.2 < M)
    (mem : ∀ i ∈ cells, w i ∈ cells) (row : ∀ i ∈ cells, m i=m (w i))
    (marked : ∀ i ∈ cells, tag (w i)=M)
    (origin : ∀ i ∈ cells, tag i=M → start i=0)
    (spread : ∀ i ∈ cells, ∀ r t u v, right M r t a → right M u v a →
      |score i-score (w i)| + |start i+r| + |start (w i)+u| ≤ B)
    (valid : ∀ i ∈ cells, ∀ r, right M r (tag i) a → 0 ≤ start i+r)
    (eq : cells.val.map (query m κ score start tag) = table κ M H a) :
    ∀ i ∈ cells, m i=(score (w i):F) ∧ score i ≤ score (w i) ∧
      right M (score (w i)-score i-start i) (tag i) a := by
  obtain ⟨r,t,count,e⟩ := witnesses _ _ _ _ _ _ eq
  have hit (i) (hi : i ∈ cells) : 0 ≤ t i ∧ t i ≤ M := by
    rcases (e i hi).2 with h|h
    · rw [h.2]
      exact ⟨(tt i hi).1.trans (tt i hi).2,le_rfl⟩
    · exact ⟨(th _ h).1,(th _ h).2.le⟩
  have zero (i) (hi : i ∈ cells) (ht : t i=M) : r i=0 := by
    rcases (e i hi).2 with h|h
    · exact h.1
    · exact ((th _ h).2.ne ht).elim
  have g := recover sep cells score start tag r t m w tt hit mem row marked origin zero
    (marks.trans count) (fun i hi => spread i hi _ _ _ _ (e i hi).2 (e _ (mem i hi)).2)
    (fun i hi et => valid i hi _ (by rw [← et]; exact (e i hi).2))
    (fun i hi => (e i hi).1)
  intro i hi
  obtain ⟨ht,hm,hg,le⟩ := g i hi
  refine ⟨hm,le,?_⟩
  rw [← ht,hg,add_sub_cancel_left]
  exact (e i hi).2

end
end Akita.TaggedProducts
