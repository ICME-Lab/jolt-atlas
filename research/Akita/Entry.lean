import Akita.Transcript
import Akita.SharedRows
import Mathlib.Logic.Equiv.Fin.Basic

/-! Initial checks for a fixed-table interactive reduction.
Each residual family has its own tag. The row coordinates are shared
with the first sumcheck, even if its messages are adversarial. -/
namespace Akita.Entry
open Finset Tagged RowCheck Suffix Transcript
noncomputable section

variable {F A B : Type*} {m n d : ℕ} [Field F]

def wrong (t : Fin m → Table n F) : Prop :=
  ∃ i j, (t i).data j ≠ 0

def mix (t : Fin m → Table n F) (x : V F (m+n)) :=
  MvPolynomial.eval x (Tagged.check t)

section Counting
variable [Fintype A] [Fintype B]

/--
id: F0614
from: [I0140, F0534]
keywords: [interactive soundness, challenge reuse, counting budget]

Enlarge a counting budget without changing the challenge space.
-/
theorem weaker {q i j : ℕ} {s : Finset A} (h : bound q i s) (le : i ≤ j) :
    bound q j s := h.trans (Nat.mul_le_mul_right _ le)

variable [DecidableEq A] [DecidableEq B]

/--
id: F0615
from: [I0140, F0534]
keywords: [interactive soundness, challenge reuse, history conditioning]

A uniform bound for every first history is valid for the full challenge vector.
-/
theorem sections (s : Finset (A × B)) (q b : ℕ)
    (ok : ∀ x, bound q b (sectionAt s x)) : bound q b s := by
  have h := Suffix.join s ∅ q 0 b (by simp [bound]) (fun x _ => ok x)
  rwa [zero_add] at h

variable [Fintype F] [DecidableEq F]

omit [DecidableEq A] in
/--
id: F0616
from: [I0140, F0175]
keywords: [interactive soundness, challenge reuse, tagged check]

A tagged mixed check retains its finite-field budget under reordering of all sampled coordinates.
-/
theorem tables (t : Fin m → Table n F) (small : ∀ i, (t i).arity ≤ d)
    (bad : wrong t) (e : A ≃ V F (m+n)) :
    bound (Q F) (d+1) (univ.filter (fun x => mix t (e x) = 0)) := by
  obtain ⟨i,j,ne⟩ := bad
  have h := Tagged.risk t d small i j ne univ
  rw [Fintype.piFinset_univ,card_univ] at h
  have prod := (div_le_div_iff₀ (by positivity) (by positivity)).mp h
  let z := univ.filter (fun x : V F (m+n) => mix t x = 0)
  have estimate : z.card * Fintype.card F ≤ (d+1) * Fintype.card F ^ (m+n) := by
    unfold z mix V
    exact_mod_cast prod
  have size : (univ.filter (fun x : A => mix t (e x) = 0)).card ≤ z.card :=
    card_le_card_of_injOn e
      (fun x hx => mem_filter.mpr ⟨mem_univ _,(mem_filter.mp hx).2⟩) e.injective.injOn
  unfold bound Q
  rw [Fintype.card_congr e]
  unfold V
  rw [Fintype.card_fun,Fintype.card_fin]
  exact (Nat.mul_le_mul_right _ size).trans estimate

/--
id: F0617
from: [I0140, F0257]
keywords: [interactive soundness, challenge reuse, merge scalar]

Only one fresh scalar can erase the error when either side of the merge is nonzero.
-/
theorem merge (v u : F) (ne : u ≠ 0 ∨ v ≠ 0) (s : Finset F)
    (passed : ∀ a ∈ s, v + a*u = 0) : bound (Q F) 1 s := by
  have one : s.card ≤ 1 := by
    apply card_le_one.mpr
    intro a ha b hb
    by_cases hu : u = 0
    · exact ((ne.resolve_left (not_not.mpr hu)) (by simpa [hu] using passed a ha)).elim
    · exact SharedRows.unique_tag u v a b hu (passed a ha) (passed b hb)
  exact Nat.mul_le_mul_right _ one

/--
id: F0618
from: [I0140, F0178, F0609]
keywords: [interactive soundness, challenge reuse, quadratic rounds]

A nonzero input claim reaches zero after ten adaptive quadratic messages on at most twenty field units.
-/
theorem early (ok : Good F 1) (t : Messages F 1 10) (z : F) (ne : z ≠ 0) :
    bound (Q F) 20 (univ.filter (fun x => run t z x = 0)) := by
  let s := univ.filter (fun x => run t z x = 0)
  have size : s.card ≤ ∑ x, miss (play ok t z) x := by
    calc
      _ = ∑ _ ∈ s, 1 := by simp
      _ ≤ ∑ x ∈ s, miss (play ok t z) x :=
        sum_le_sum fun x hx => lost ok t z x ne (mem_filter.mp hx).2
      _ ≤ _ := sum_le_sum_of_subset_of_nonneg (subset_univ _) (fun _ _ _ => Nat.zero_le _)
  unfold bound Q V
  rw [Fintype.card_fun,Fintype.card_fin]
  exact (Nat.mul_le_mul_right _ size).trans (Tagged.adaptive (play ok t z))

omit [DecidableEq A] [DecidableEq B] in
/--
id: F0619
from: [I0140, F0534]
keywords: [interactive soundness, challenge reuse, extra challenge]

Counting an arbitrary additional challenge vector does not increase a row-only probability.
-/
theorem liftRows (s : Finset A) (q k : ℕ) (h : bound q k s) :
    bound q k (s ×ˢ (univ : Finset B)) := by
  unfold bound at *
  rw [card_product,card_univ,Fintype.card_prod,mul_right_comm,← mul_assoc k]
  exact Nat.mul_le_mul_right _ h

end Counting

abbrev First (F : Type*) (n : ℕ) := V F (n+10)
abbrev Rest (F : Type*) (m : ℕ) := V F 10 × V F (m+34)
abbrev Draw (F : Type*) (n m : ℕ) := First F n × Rest F m × F

-- In the coordinate order of the tagged polynomial the row point is last.
def order : Rest F m ≃ V F (m+44) :=
  (Equiv.prodComm _ _).trans (Fin.appendEquiv (m+34) 10)

structure Model (F : Type*) [Field F] (n m : ℕ) where
  emb : Fin n → Table 10 F
  rest : Fin m → Table 44 F
  small : ∀ i, (rest i).arity ≤ 24
  row : First F n → Messages F 1 10

variable (g : Model F n m)

def residual (p : Draw F n m) :=
  mix g.rest (order p.2.1) + p.2.2 * run (g.row p.1) (mix g.emb p.1) p.2.1.1

variable [Fintype F] [DecidableEq F]

def zeros := univ.filter (fun p : Draw F n m => residual g p = 0)

/--
id: F0620
from: [I0140, F0616, F0617, F0618, F0619]
keywords: [interactive soundness, challenge reuse, embedding error]

A wrong embedding contributes at most thirty-two units even if the rest uses the same row challenges.
-/
theorem embedding (h : Good F 1) (bad : wrong g.emb) :
    bound (Q F) 32 (zeros g) := by
  have small (i) : (g.emb i).arity ≤ 10 := by
    simpa only [Fintype.card_fin] using Fintype.card_le_of_injective _ (g.emb i).coords.injective
  refine Suffix.join (zeros g) _ _ 11 21 (tables g.emb small bad (Equiv.refl _)) ?_
  intro a ha
  have nz : mix g.emb a ≠ 0 := fun e => ha (mem_filter.mpr ⟨mem_univ _,e⟩)
  refine Suffix.join _ _ _ 20 1 (liftRows _ _ _ (early h (g.row a) _ nz)) ?_
  intro x hx
  have miss : run (g.row a) (mix g.emb a) x.1 ≠ 0 := fun e =>
    hx (mem_product.mpr ⟨mem_filter.mpr ⟨mem_univ _,e⟩,mem_univ _⟩)
  refine merge (mix g.rest (order x)) _ (Or.inl miss) _ ?_
  intro w hw
  simpa only [sectionAt,zeros,mem_filter,mem_univ,true_and,residual] using hw

/--
id: F0621
from: [I0140, F0615, F0616, F0617]
keywords: [interactive soundness, challenge reuse, row challenge]

For a wrong non-embedding relation the row point is still uniform before acceptance.
-/
theorem other (bad : wrong g.rest) : bound (Q F) 26 (zeros g) := by
  refine sections _ _ _ (fun a => ?_)
  refine Suffix.join _ _ _ 25 1 (tables _ g.small bad order) ?_
  intro x hx
  have nz : mix g.rest (order x) ≠ 0 := fun e => hx (mem_filter.mpr ⟨mem_univ _,e⟩)
  refine merge _ (run (g.row a) (mix g.emb a) x.1) (Or.inr nz) _ ?_
  intro w hw
  simpa only [sectionAt,zeros,mem_filter,mem_univ,true_and,residual] using hw

/--
id: F0622
from: [I0140, F0540, F0612, F0614, F0620, F0621]
keywords: [interactive soundness, challenge reuse, terminal equations]

Any adaptive strategy satisfying the terminal equations for fixed false residual tables passes on at most 249 field units.
-/
theorem interactive {p : ℕ} [CharP F p] (hp : 9 < p)
    (bad : wrong g.emb ∨ wrong g.rest)
    (continuation : Draw F n m → Diagram F)
    (answers : Finset (Draw F n m × Body F))
    (openings : ∀ ab ∈ answers, terminal (continuation ab.1) (residual g ab.1) ab.2) :
    bound (Q F) 249 answers := by
  apply whole answers (zeros g)
  · rcases bad with e | e
    · exact embedding g (good (by omega)) e
    · exact weaker (other g e) (by decide)
  · intro a ha
    have ne : residual g a ≠ 0 := fun e => ha (mem_filter.mpr ⟨mem_univ _,e⟩)
    exact guarded (continuation a) (good hp) _ ne _ fun b hb =>
      openings (a,b) (by simpa only [sectionAt,mem_filter,mem_univ,true_and] using hb)

def terms (n d : ℕ) := 28*12+149+n+d+1+38*9*23

/--
id: F0623
from: [I0140, F0541]
keywords: [interactive soundness, challenge reuse, draw count]

Separate the merge scalar from all other relation tags in the original prefix, covered prefix and next-token statements.
-/
theorem draws :
    terms 1001 156 = 9509 ∧ terms 0 132 = 8484 ∧ terms 1 74 = 8427 ∧
    ∀ m, (1024+10) + (10+(m+34)) + 1 + (10+84+8+6) = m + 1187 := by
  exact ⟨by decide,by decide,by decide,fun _ => by omega⟩

end
end Akita.Entry
