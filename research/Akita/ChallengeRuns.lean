import Akita.EntryPrices

/-! I0222. One ideal vector after an absorb may include several
separately decoded draws. The predicates concern fixed true residuals at
this cut. They are invariant under a constant from an independent part. -/
namespace Akita.ChallengeRuns
open Finset Suffix RowCheck CounterMixer
noncomputable section
variable {F A B I J : Type*} [Field F] [Fintype F] [Fintype A] [Fintype B]
variable {a b k m n : ℕ}

def protectedAt (d : ℕ) (f : A → F) :=
  ∀ c : F, ∀ s : Finset A, (∀ x ∈ s, c + f x = 0) → bound (Q F) d s

/--
id: F1518
from: [I0222, F0614]
keywords: [uniform vector, coordinate order, relabeling]

A permutation of a whole ideal response preserves the bound against independent offsets.
-/
theorem reorder (e : A ≃ B) (g : B → F) (h : protectedAt a g) :
    protectedAt a (fun x => g (e x)) := by
  intro c s hit
  have H := h c (s.map e.toEmbedding) (by
    intro y hy
    obtain ⟨x,hx,rfl⟩ := mem_map.mp hy
    exact hit x hx)
  simpa only [bound, card_map, Fintype.card_congr e] using H

variable [DecidableEq A] [DecidableEq B]

/--
id: F1519
from: [I0222, F0615]
keywords: [independent offset, uniform product, conditional risk]

After fixing the other half of the response its arbitrary additive contribution is a constant.
-/
theorem right (f : A → F) (g : B → F) (h : protectedAt b g) :
    protectedAt b (fun x : A × B => f x.1 + g x.2) := by
  intro c s hit
  apply Entry.sections
  intro x
  refine h (c+f x) _ fun y hy => ?_
  rw [add_assoc]
  exact hit (x,y) (by simpa only [sectionAt, mem_filter, mem_univ, true_and] using hy)

/--
id: F1520
from: [I0222, F0614, F1518, F1519]
keywords: [disjoint coordinates, simultaneous repair, maximum charge]

One protected summand suffices whenever the two summands use disjoint coordinates.
-/
theorem disjoint (f : A → F) (g : B → F)
    (bad : protectedAt a f ∨ protectedAt b g) :
    protectedAt (max a b) (fun x : A × B => f x.1 + g x.2) := by
  rcases bad with h|h
  · have swap := reorder (Equiv.prodComm A B) _ (right g f h)
    intro c s hit
    exact Entry.weaker (swap c s fun x hx => by
      change c + (g x.2 + f x.1) = 0
      rw [add_comm (g x.2)]
      exact hit x hx) (le_max_left _ _)
  · exact fun c s hit => Entry.weaker (right f g h c s hit) (le_max_right _ _)

variable [Fintype I] [DecidableEq F]

section Linear
variable [DecidableEq I]

omit [DecidableEq F] in
/--
id: F1521
from: [I0222, F0945]
keywords: [attention output, selected address, affine batch, independent coefficients]

The 4 + 1 + 56 projection coefficients may be sampled as one uniform vector when all 61 true errors are fixed.
-/
theorem affine (d : I → F) (i : I) (bad : d i ≠ 0) :
    protectedAt 1 (AffineBatch.form d) :=
  fun c => Reciprocals.affine c d i bad

/--
id: F1522
from: [I0222, F0945, F0534, F1521]
keywords: [adaptive coefficient, surviving row, affine projection]

If one coefficient vanishes rarely then the final independent projection costs one more unit. Other coefficients may depend on the whole earlier vector.
-/
theorem project (v : A → I → F) (i : I)
    (nz : bound (Q F) a (univ.filter fun x => v x i = 0)) :
    protectedAt (a+1) (fun x : A × (I → F) => AffineBatch.form (v x.1) x.2) := by
  intro c s hit
  refine Suffix.join s _ _ _ _ nz ?_
  intro x hx
  have h : v x i ≠ 0 := fun e => hx (mem_filter.mpr ⟨mem_univ _, e⟩)
  exact affine (v x) i h c _ fun y hy =>
    hit (x,y) (by simpa only [sectionAt, mem_filter, mem_univ, true_and] using hy)

end Linear

def table (tag : I ↪ Address k m) (v : I → Address k n → F) (x : V F ((m+n)*k)) :=
  MvPolynomial.eval (x ∘ layout) (CounterMixer.mix 0 (pack tag v))

/--
id: F1523
from: [I0222, F1448, F1455]
keywords: [counter tensor, spare address, arbitrary offset, tag isolation]

A nonzero row entry survives arbitrary independent offsets with the sum of the two arities as charge.
-/
theorem rows (tag : I ↪ Address k m) (spare : ∃ t, ∀ i, tag i ≠ t)
    (v : I → Address k n → F) (bad : ∃ i j, v i j ≠ 0) :
    protectedAt (m+n) (table tag v) := by
  intro c s hit
  have h := packedRisk tag spare c v (Or.inr bad) univ
  rw [Fintype.piFinset_univ, card_univ] at h
  have prod := (div_le_div_iff₀ (by positivity) (by positivity)).mp h
  let z := univ.filter fun x : V F ((m+n)*k) =>
    MvPolynomial.eval (x ∘ layout) (CounterMixer.mix c (pack tag v)) = 0
  have le : s.card ≤ z.card := card_le_card fun x hx => mem_filter.mpr ⟨mem_univ _, by
    simpa only [table, CounterMixer.evaluate, zero_add] using hit x hx⟩
  have estimate : z.card * Q F ≤ (m+n) * Q F ^ ((m+n)*k) := by
    unfold z V Q
    exact_mod_cast prod
  unfold bound V
  rw [Fintype.card_fun, Fintype.card_fin]
  exact (Nat.mul_le_mul_right _ le).trans estimate

/--
id: F1524
from: [I0222, F0615, F1523]
keywords: [fixed bit error, sibling coordinate, counter terminal]

If some bit fails for every choice of the previous sibling, the sibling is free. Scalar rows can change with it.
-/
theorem fixedBit (tag : I ↪ Address k m) (spare : ∃ t, ∀ i, tag i ≠ t)
    (v : F → I → Address k n → F) (bad : ∀ u, ∃ i j, v u i j ≠ 0) :
    protectedAt (m+n) (fun x : F × V F ((m+n)*k) => table tag (v x.1) x.2) := by
  intro c s hit
  apply Entry.sections
  exact fun x => rows tag spare (v x) (bad x) c _ fun y hy =>
    hit (x,y) (by simpa only [sectionAt, mem_filter, mem_univ, true_and] using hy)

omit [Fintype F] [DecidableEq F] in
/--
id: F1525
from: [I0222, F1445, F1454]
keywords: [constant coefficients, counter total, inactive row bits]

Constant scalar errors at each tag do not use the row variables at all.
-/
theorem constantRows (t : Fin m → Fin k → F) (r : Fin n → Fin k → F)
    (tag : I → Address k m) (v : I → F) :
    (∑ i, tensor t (tag i) * ∑ j, tensor r j * v i) = ∑ i, tensor t (tag i) * v i := by
  simp_rw [CounterMixer.constant]

/--
id: F1526
from: [I0222, F0736, F1491, F1525]
keywords: [counter read, affine sibling, terminal projection, tensor tag]

If the remaining discrepancy is one nonzero line followed by scalar tags, its charge is one plus the tag arity.
-/
theorem line (tag : I ↪ Address k m) (spare : ∃ t, ∀ i, tag i ≠ t)
    (v : F → I → F) (i : I) (p q : F) (bad : p ≠ 0 ∨ q ≠ 0)
    (form : ∀ u, v u i = p + q*u) :
    protectedAt (1+m) (fun x : F × V F ((m+0)*k) =>
      EntryPrices.short tag (v x.1) 0 x.2) := by
  intro c s hit
  let z := univ.filter fun u => v u i = 0
  have one : z.card ≤ 1 := by
    apply card_le_one.mpr
    intro u hu w hw
    have gu : p + q*u = 0 := (form u).symm.trans (mem_filter.mp hu).2
    have gw : p + q*w = 0 := (form w).symm.trans (mem_filter.mp hw).2
    by_cases h : q = 0
    · exact (bad.resolve_right (not_not.mpr h) (by simpa [h] using gu)).elim
    exact mul_left_cancel₀ h (add_left_cancel (gu.trans gw.symm))
  have small : bound (Q F) 1 z := Nat.mul_le_mul_right _ one
  refine Suffix.join s z _ _ _ small ?_
  intro x hx
  have h : v x i ≠ 0 := fun e => hx (mem_filter.mpr ⟨mem_univ _, e⟩)
  refine EntryPrices.shortBound tag spare (v x) c ⟨i,h⟩ _ ?_
  intro y hy
  have hh := hit (x,y) (by simpa only [sectionAt, mem_filter, mem_univ, true_and] using hy)
  simpa only [EntryPrices.short, CounterMixer.evaluate, zero_add] using hh

variable [Fintype J] [DecidableEq J]

/--
id: F1527
from: [I0222, F0946, F1491, F1522]
keywords: [state projection, scale copies, time tags, residual stages]

A selected stage coefficient can contain an arbitrary constant and a tensor of time errors. The stage draw is independent of the time tensor.
-/
theorem stage (tag : I ↪ Address k m) (spare : ∃ t, ∀ i, tag i ≠ t)
    (v : V F ((m+0)*k) → J → F) (j : J) (e : I → F) (d : F)
    (bad : d ≠ 0 ∨ ∃ i, e i ≠ 0)
    (form : ∀ t, v t j = EntryPrices.short tag e d t) :
    protectedAt (m+1) (fun x : V F ((m+0)*k) × (J → F) =>
      AffineBatch.form (v x.1) x.2) := by
  refine project v j ?_
  by_cases any : ∃ i, e i ≠ 0
  · exact EntryPrices.shortBound tag spare e d any _ fun t ht =>
      (form t).symm.trans (mem_filter.mp ht).2
  · have ne := bad.resolve_right any
    push Not at any
    have u : ∀ t, v t j = d := by
      intro t
      rw [form]
      simp [EntryPrices.short, CounterMixer.evaluate, pack, any]
    have empty : (univ.filter fun t => v t j = 0) = ∅ := by
      exact eq_empty_iff_forall_notMem.mpr fun t ht =>
        ne ((u t).symm.trans (mem_filter.mp ht).2)
    rw [empty]
    simp [bound]

omit [DecidableEq F] in
/--
id: F1528
from: [I0222, F1520, F1524, F1526, F1527]
keywords: [residual sumcheck, independent coordinates, response charge]

Selecting one false counter, scalar read or scale relation costs at most thirteen units for the complete residual vector.
-/
theorem residual (f : A → F) (g : B → F)
    (bad : protectedAt (5+8) f ∨ protectedAt (1+5) f ∨ protectedAt (6+1) g) :
    protectedAt 13 (fun x : A × B => f x.1 + g x.2) := by
  have h : protectedAt 13 f ∨ protectedAt 7 g := by
    rcases bad with h|h|h
    · exact Or.inl h
    · exact Or.inl fun c s hit => Entry.weaker (h c s hit) (by decide)
    · exact Or.inr h
  exact disjoint f g h

omit [Fintype F] [DecidableEq F] in
/--
id: F1529
from: [I0222, F1520]
keywords: [shared coordinate, additive cancellation, counterexample]

Two linear functions can cancel for every draw if their input is reused.
-/
theorem shared (d : F) (nz : d ≠ 0) :
    (∀ x : F, d*x + (-d)*x = 0) ∧ (∃ x y : F, d*x + (-d)*y ≠ 0) :=
  ⟨fun _ => by ring, 1, 0, by simpa using nz⟩

/--
id: F1530
from: [I0222, F1496, F1521, F1528]
keywords: [p1001, attention projection, residual projection, challenge arity]

Call counts, field lengths and conditional response prices refer to different quantities.
-/
theorem sizes :
    1+1+28 = 30 ∧ 4+1+28*2 = 61 ∧
    1+1+1+57+1 = 61 ∧ 1+39+1+57*4+18 = 287 ∧
    1+13+1+57+6 = 78 ∧ max (5+8) (max (1+5) (6+1)) = 13 := by decide

end
end Akita.ChallengeRuns
