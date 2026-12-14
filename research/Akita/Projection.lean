import Akita.Schedule

/-! A lane projection followed by exact response checks. The lane residual
is fixed before the projection. The target partials can depend on the
projection, but are fixed before the Fold draw. All counts use full products. -/

namespace Akita.Fold
open Function Fintype
variable {E R W I K U C A G : Type*} [Ring E] [Ring R] [AddCommGroup W]
  [Module R W] [Fintype U] [DecidableEq U] [Fintype A]
  [Fintype K] [DecidableEq K] [Fintype C] [Nonempty C]

private theorem fiber_count (ok : (U → A) → Finset (K → C))
    (miss : (U → A) → Prop) [DecidablePred miss]
    (few : (Finset.univ.filter miss).card * card A ≤ card (U → A))
    (other : ∀ b, ¬miss b → (ok b).card * card C ≤ card (K → C)) :
    (∑ b, (ok b).card) * card C * card A ≤
      card (U → A) * card (K → C) * (card A + (card C - 1)) := by
  let M := Finset.univ.filter miss
  let T := card (K → C)
  have each (b) : (ok b).card * card C ≤ T + if miss b then T * (card C - 1) else 0 := by
    by_cases hm : miss b
    · rw [if_pos hm, ← mul_one_add, Nat.add_comm 1, Nat.sub_add_cancel card_pos]
      exact Nat.mul_le_mul_right _ (Finset.card_le_univ _)
    rw [if_neg hm, add_zero]
    exact other b hm
  have total := Finset.sum_le_sum (s := Finset.univ) (fun b _ => each b)
  rw [← Finset.sum_mul, Finset.sum_add_distrib, ← Finset.sum_filter,
    Finset.sum_const, Finset.sum_const, smul_eq_mul, smul_eq_mul, Finset.card_univ] at total
  calc
    _ ≤ (card (U → A) * T + M.card * (T * (card C - 1))) * card A :=
      Nat.mul_le_mul_right _ total
    _ = card (U → A) * T * card A + M.card * card A * (T * (card C - 1)) := by ring
    _ ≤ card (U → A) * T * card A + card (U → A) * (T * (card C - 1)) :=
      Nat.add_le_add_left (Nat.mul_le_mul_right _ few) _
    _ = _ := by unfold T; ring

/--
id: F0029
from: [I0046, F0010, F0028]
keywords: [projection, lane residual, projection error]

A fixed nonzero lane residual can disappear under the first projection.
On every other projection at least one separate check has nonzero residual.
The total acceptance fraction is at most 1/a + (1 - 1/a)/q where a and q are
the two alphabet sizes. The second system can depend on the first draw.
-/
theorem projected_count {Y : Type*} [AddCommGroup Y] [Module E Y]
    {B : G → Type*} [∀ g, Fintype (B g)]
    (w : A → E) (wu : ∀ j k, j ≠ k → IsUnit (w j - w k))
    (r : U → Y) (bad : r ≠ 0)
    (slot : ∀ g, B g → K) (inj : ∀ g, Injective (slot g))
    (v : (U → A) → ∀ g, B g → W)
    (a : C → R) (units : ∀ j k, j ≠ k → IsUnit (a j - a k))
    (ok : (U → A) → Finset (K → C))
    (link : ∀ b, (ok b).Nonempty → (∀ g i, v b g i = 0) → response (w ∘ b) r = 0)
    (test : ∀ b, ∀ t ∈ ok b, ∀ g, response (a ∘ t ∘ slot g) (v b g) = 0) :
    (∑ b, (ok b).card) * card C * card A ≤
      card (U → A) * card (K → C) * (card A + (card C - 1)) := by
  classical
  let miss (b : U → A) := response (w ∘ b) r = 0
  let M := Finset.univ.filter miss
  have few : M.card * card A ≤ card (U → A) := by
    apply collision_count w wu bad M
    intro b hb
    rw [show response (w ∘ b) r = 0 from (Finset.mem_filter.mp hb).2]
    simp [response]
  apply fiber_count ok miss few
  intro b hm
  by_cases ho : (ok b).Nonempty
  · have d : ∃ g i, v b g i ≠ 0 := by
      by_contra! he
      exact hm (link b ho he)
    exact shared_count slot inj (v b) d a units (ok b) (test b)
  · simp [Finset.not_nonempty_iff_eq_empty.mp ho]

/--
id: F0030
from: [I0046, F0023, F0025, F0029]
keywords: [projection, lane residual, signed column tiles]

Signed column tiles can each have their own committed partial. Their
sum must equal the public offset, and all local response checks must hold.
The partials may be constructed from either side of the relation.
-/
theorem tile_count [Module E W] [Fintype I] [Fintype G]
    (w : A → E) (wu : ∀ j k, j ≠ k → IsUnit (w j - w k))
    (r : U → I → W) (bad : r ≠ 0)
    (slot : G → I → K) (inj : ∀ g, Injective (slot g))
    (truth e : (U → A) → G → I → W) (k : (U → A) → I → W)
    (spec : ∀ b, (∑ g, truth b g) - k b = response (w ∘ b) r)
    (a : C → R) (units : ∀ j l, j ≠ l → IsUnit (a j - a l))
    (ok : (U → A) → Finset (K → C))
    (sum : ∀ b, (ok b).Nonempty → ∑ g, e b g = k b)
    (test : ∀ b, ∀ t ∈ ok b, ∀ g,
      response (a ∘ t ∘ slot g) (truth b g) = response (a ∘ t ∘ slot g) (e b g)) :
    (∑ b, (ok b).card) * card C * card A ≤
      card (U → A) * card (K → C) * (card A + (card C - 1)) := by
  let v (b : U → A) (g : G) (i : I) := truth b g i - e b g i
  apply projected_count (B := fun _ : G => I) w wu r bad slot inj
    v a units ok
  · intro b hb h
    have eq : truth b = e b := by
      funext g i
      apply sub_eq_zero.mp
      exact h g i
    rw [← spec, eq, sum b hb, sub_self]
  · intro b t ht g
    simp only [response, v, smul_sub, Finset.sum_sub_distrib]
    exact sub_eq_zero.mpr (test b t ht g)

/--
id: F0039
from: [I0049, F0010, F0029]
keywords: [projection, source extraction, projection dichotomy]

The first projection need not start with a known fixed source. If
a sufficiently dense fiber yields some projected solution, a high total
density forces a full solution or two distinct extracted sources.
-/
theorem projected_dichotomy {X Y : Type*} [AddCommGroup Y] [Module E Y]
    (w : A → E) (wu : ∀ j k, j ≠ k → IsUnit (w j - w k))
    (r : X → U → Y) (ok : (U → A) → Finset (K → C))
    (got : (U → A) → X → Prop)
    (lift : ∀ b, card (K → C) < (ok b).card * card C →
      ∃ x, got b x ∧ response (w ∘ b) (r x) = 0)
    (many : card (U → A) * card (K → C) * (card A + (card C - 1)) <
      (∑ b, (ok b).card) * card C * card A) :
    (∃ b x, got b x ∧ r x = 0) ∨
      ∃ b c x y, got b x ∧ got c y ∧ x ≠ y := by
  classical
  let dense (b : U → A) := card (K → C) < (ok b).card * card C
  let D := Finset.univ.filter dense
  have large : card (U → A) < D.card * card A := by
    by_contra! small
    exact many.not_ge (fiber_count ok dense small fun _ h => le_of_not_gt h)
  obtain ⟨b, hb⟩ := Finset.card_pos.mp (Nat.pos_of_mul_pos_right (Nat.zero_le _ |>.trans_lt large))
  obtain ⟨x, hx, _⟩ := lift b (Finset.mem_filter.mp hb).2
  by_cases valid : r x = 0
  · exact Or.inl ⟨b,x,hx,valid⟩
  right
  by_contra no
  apply large.not_ge
  apply collision_count w wu valid D
  intro c hc
  obtain ⟨y, hy, eq⟩ := lift c (Finset.mem_filter.mp hc).2
  have xy : x = y := by
    by_contra ne
    exact no ⟨b,c,x,y,hx,hy,ne⟩
  rw [xy, eq]
  simp [response]

end Akita.Fold
