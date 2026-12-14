import Akita.Entry
import Akita.WeightBasis

/-! I0155. Two authenticated reads share a scalar chosen after the
initial channel and position challenges. Terminal equations and fixed
tables are assumptions throughout this interactive analysis. -/
namespace Akita.EmbeddingLink
open Finset Suffix Transcript Entry Tagged RowCheck
noncomputable section

variable {F I J U A : Type*} [Field F] {n m k l : ℕ}

/--
id: F0740
from: [I0155, F0435]
keywords: [embedding lookup, token IDs, repeated embedding, zero padding, selector]

The padded embedding projection equals the vocabulary projection with one accumulated coefficient per live token ID.
-/
theorem selector [Fintype I] [DecidableEq I] [DecidableEq U]
    (live : Finset I) (vocab : Finset U) (cols : Finset J)
    (tok : I → U) (u : I → F) (h : J → F) (w : U → J → F)
    (ok : ∀ i ∈ live, tok i ∈ vocab) :
    ∑ i, u i * (∑ j ∈ cols, h j * if i ∈ live then w (tok i) j else 0) =
      ∑ t ∈ vocab, (∑ i ∈ live, if tok i = t then u i else 0) * ∑ j ∈ cols, h j * w t j := by
  rw [← WeightBasis.repeated live tok u (fun t => ∑ j ∈ cols, h j * w t j) vocab ok]
  rw [← sum_subset (subset_univ live) (f := fun i => u i *
    (∑ j ∈ cols, h j * if i ∈ live then w (tok i) j else 0)) (by
      intro i _ hi
      simp [hi])]
  exact sum_congr rfl fun i hi => by simp [hi]

def errors (x y : Fin n → Row 10 → F) : Fin n → Table 10 F :=
  fun i => ⟨10, Function.Embedding.refl _, fun j => x i j - y i j⟩

/--
id: F0741
from: [I0155, F0172]
keywords: [tied embeddings, tagged multilinear extension, channel projection]

The entry error polynomial evaluates the difference of the two padded tables at the same tags and channel coordinates.
-/
theorem difference (x y : Fin n → Row 10 → F) (p : First F n) :
    Entry.mix (errors x y) p =
      ∑ i : Fin n, p (Fin.castAdd 10 i) *
        ∑ j, (x i j-y i j) * eqWeight (fun k => p (Fin.natAdd n k)) j := by
  unfold Entry.mix
  rw [Tagged.formula]
  rfl

def readAt (x : Fin n → Row 10 → F) (p : First F n) :=
  ∑ i : Fin n, p (Fin.castAdd 10 i) *
    ∑ j, x i j * eqWeight (fun k => p (Fin.natAdd n k)) j

/--
id: F0742
from: [I0155, F0741]
keywords: [embedding read, shared scalar, tagged discrepancy]

For an arbitrary scalar, the model discrepancy is the state discrepancy plus the tagged input error.
-/
theorem twoReads (x y : Fin n → Row 10 → F) (a : First F n) (v : F) :
    v - readAt y a = (v - readAt x a) + Entry.mix (errors x y) a := by
  rw [difference]
  simp only [readAt, sub_mul, sum_sub_distrib, mul_sub]
  ring

/--
id: F0743
from: [I0155]
keywords: [embedding error, padded input, table equality]

Any unequal input tables give a nonzero entry in the family of tagged errors.
-/
theorem separate (x y : Fin n → Row 10 → F) (bad : x ≠ y) :
    wrong (errors x y) := by
  by_contra h
  apply bad
  funext i j
  apply sub_eq_zero.mp
  by_contra hn
  exact h ⟨i,j,hn⟩

/--
id: F0744
from: [I0155]
keywords: [residual stream, separable projection, sumcheck, batching]

Adding a separable term to the integrand mixes the residual discrepancy with the independent embedding discrepancy.
-/
theorem residualTerm (rows : Finset I) (cols : Finset J) (x p : I → J → F)
    (u : I → F) (h : J → F) (η v s : F) :
    (s + η*v) - (∑ i ∈ rows, ∑ j ∈ cols, (p i j + (η*u i)*h j*x i j)) =
    (s - ∑ i ∈ rows, ∑ j ∈ cols, p i j) +
      η*(v - ∑ i ∈ rows, u i * ∑ j ∈ cols, h j*x i j) := by
  simp only [sum_add_distrib, mul_sub, mul_sum, mul_assoc]
  ring

-- The history before η fixes the other summands in this equation.
-- Following η the prover adapts each message to the previous draws.
structure Test (F : Type*) [Field F] (l : ℕ) where
  rest : F
  cols : F → Messages F 1 10
  rows : F → V F 10 → Messages F 2 l

abbrev Coins (F : Type*) (l : ℕ) := F × V F 10 × V F l

def Test.passes (r : Test F l) (δ : F) (c : Coins F l) : Prop :=
  run (r.rows c.1 c.2.1) (run (r.cols c.1) (r.rest + c.1*δ) c.2.1) c.2.2 = 0

variable [Fintype F] [DecidableEq F]

/--
id: F0745
from: [I0155, F0178, F0609]
keywords: [adaptive sumcheck, difference polynomial, soundness error]

For a nonzero incoming error, a degree-(k+1) difference transcript with n adaptive rounds has at most n(k+1) units of error.
-/
theorem transcript (ok : Good F k) (t : Messages F k n) (z : F) (ne : z ≠ 0)
    (s : Finset (V F n)) (pass : ∀ x ∈ s, run t z x = 0) :
    bound (Q F) (n*(k+1)) s := by
  have size : s.card ≤ ∑ x, miss (play ok t z) x := by
    calc
      _ = ∑ _ ∈ s, 1 := by simp
      _ ≤ ∑ x ∈ s, miss (play ok t z) x :=
        sum_le_sum fun x hx => lost ok t z x ne (pass x hx)
      _ ≤ _ := sum_le_sum_of_subset_of_nonneg (subset_univ _) (fun _ _ _ => Nat.zero_le _)
  unfold bound Q V
  rw [Fintype.card_fun,Fintype.card_fin]
  exact (Nat.mul_le_mul_right _ size).trans (Tagged.adaptive (play ok t z))

variable {p : ℕ} [CharP F p]

/--
id: F0746
from: [I0155, F0534, F0604, F0614, F0617, F0618, F0745]
keywords: [embedding error, independent coefficient, residual sumcheck, interactive soundness]

A false state-side scalar costs at most 51 units conditional on any history before the independent coefficient.
-/
theorem falseScalar (hp : 9 < p) (h : l ≤ 10) (r : Test F l) (δ : F) (ne : δ ≠ 0)
    (s : Finset (Coins F l)) (ok : ∀ c ∈ s, r.passes δ c) :
    bound (Q F) 51 s := by
  let bad := univ.filter fun t => r.rest + t*δ = 0
  refine Suffix.join s bad _ 1 50 (Entry.merge r.rest δ (Or.inl ne) _ ?_) ?_
  · exact fun t ht => (mem_filter.mp ht).2
  intro t ht
  have nz : r.rest + t*δ ≠ 0 := fun e => ht (mem_filter.mpr ⟨mem_univ _,e⟩)
  refine Suffix.join _ _ _ 20 30 (Entry.early (good (by omega)) (r.cols t) _ nz) ?_
  intro a ha
  have nonzero : run (r.cols t) (r.rest + t*δ) a ≠ 0 :=
    fun e => ha (mem_filter.mpr ⟨mem_univ _,e⟩)
  refine weaker (transcript (good (by omega)) (r.rows t a) _ nonzero _ ?_) (by omega)
  intro b hb
  exact ok (t,a,b) (by simpa only [sectionAt,mem_filter,mem_univ,true_and] using hb)

abbrev ModelCoins (F : Type*) (m : ℕ) := (Rest F m × F) × Body F

variable (g : Model F n m)

/--
id: F0747
from: [I0155, F0534, F0604, F0617, F0618, F0619]
keywords: [row challenge, embedding sumcheck, state projection, error bound]

After a nonzero tagged embedding error the ten row rounds and the subsequent merge cost at most 21 units.
-/
theorem rowError (hp : 9 < p) (a : First F n) (ne : Entry.mix g.emb a ≠ 0) :
    bound (Q F) 21 (univ.filter (fun x : Rest F m × F => Entry.residual g (a,x) = 0)) := by
  refine Suffix.join _ _ _ 20 1 (liftRows _ _ _ (early (good (by omega)) (g.row a) _ ne)) ?_
  intro x hx
  have miss : run (g.row a) (Entry.mix g.emb a) x.1 ≠ 0 := fun e =>
    hx (mem_product.mpr ⟨mem_filter.mpr ⟨mem_univ _,e⟩,mem_univ _⟩)
  refine Entry.merge (Entry.mix g.rest (order x)) _ (Or.inl miss) _ ?_
  intro w hw
  simpa only [sectionAt,mem_filter,mem_univ,true_and,Entry.residual] using hw

/--
id: F0748
from: [I0155, F0534, F0539, F0604, F0612]
keywords: [entry error, terminal equations, conditional soundness]

Once the entry bound is fixed, the original adaptive model continuation costs at most another 217 units.
-/
theorem honestScalar (hp : 9 < p) (a : First F n) (cont : Rest F m × F → Diagram F)
    (s : Finset (ModelCoins F m))
    (pass : ∀ x ∈ s, terminal (cont x.1) (Entry.residual g (a,x.1)) x.2)
    (h : bound (Q F) k (univ.filter (fun x : Rest F m × F => Entry.residual g (a,x) = 0))) :
    bound (Q F) (k+217) s := by
  classical
  refine Suffix.join s _ _ k 217 h ?_
  intro x hx
  have nz : Entry.residual g (a,x) ≠ 0 := fun e => hx (mem_filter.mpr ⟨mem_univ _,e⟩)
  exact Suffix.body _ (guarded (cont x) (good hp) _ nz _ fun y hy =>
    pass (x,y) (by simpa only [sectionAt,mem_filter,mem_univ,true_and] using hy))

abbrev Later (F A : Type*) (m l : ℕ) := ModelCoins F m × A × Coins F l

-- A collects any further draws made before the independent coefficient.
structure Strategy (F A : Type*) [Field F] (n m l : ℕ) where
  delta : First F n → F
  cont : First F n → Rest F m × F → Diagram F
  test : First F n → ModelCoins F m → A → Test F l

def passes (w : Strategy F A n m l) (a : First F n) (x : Later F A m l) : Prop :=
  (w.delta a = 0 → terminal (w.cont a x.1.1) (Entry.residual g (a,x.1.1)) x.1.2) ∧
  (w.delta a ≠ 0 → (w.test a x.1 x.2.1).passes (w.delta a) x.2.2)

variable [Fintype A] [DecidableEq A]

/--
id: F0749
from: [I0155, F0614, F0615, F0619, F0746, F0748]
keywords: [adaptive scalar, case split, conditional soundness, challenge order]

For fixed initial draws, use the model continuation for a true scalar or the independent state reduction for a false one.
-/
theorem branches (hp : 9 < p) (len : l ≤ 10) (w : Strategy F A n m l)
    (a : First F n) (s : Finset (Later F A m l)) (pass : ∀ x ∈ s, passes g w a x)
    (h : bound (Q F) k (univ.filter (fun x : Rest F m × F => Entry.residual g (a,x) = 0))) :
    bound (Q F) (k+217) s := by
  classical
  by_cases ok : w.delta a = 0
  · have small : bound (Q F) (k+217) (s.image Prod.fst) := by
      refine honestScalar g hp a (w.cont a) _ ?_ h
      intro x hx
      obtain ⟨y, hy, rfl⟩ := mem_image.mp hx
      exact (pass y hy).1 ok
    have sub : s ⊆ (s.image Prod.fst) ×ˢ (univ : Finset (A × Coins F l)) :=
      fun y hy => mem_product.mpr ⟨mem_image_of_mem _ hy,mem_univ _⟩
    exact (Nat.mul_le_mul_right _ (card_le_card sub)).trans (liftRows _ _ _ small)
  · apply weaker (i := 51) _ (by omega)
    refine sections s _ _ fun y => sections _ _ _ fun b => ?_
    refine falseScalar hp len (w.test a y b) _ ok _ ?_
    intro c hc
    exact (pass (y,b,c) (by simpa only [sectionAt,mem_filter,mem_univ,true_and] using hc)).2 ok

/--
id: F0750
from: [I0155, F0534, F0614, F0615, F0616, F0617, F0747, F0749]
keywords: [interactive soundness, shared scalar, tagged tables, challenge reuse]

Under the stated conditional terminal equations and a false family of fixed tables, an adaptive scalar preserves the 249-unit bound.
-/
theorem interactive (hp : 9 < p) (len : l ≤ 10) (w : Strategy F A n m l)
    (bad : wrong g.emb ∨ wrong g.rest) (s : Finset (First F n × Later F A m l))
    (pass : ∀ x ∈ s, passes g w x.1 x.2) : bound (Q F) 249 s := by
  classical
  rcases bad with e | e
  · have small (i) : (g.emb i).arity ≤ 10 := by
      simpa only [Fintype.card_fin] using Fintype.card_le_of_injective _ (g.emb i).coords.injective
    refine Suffix.join s _ _ 11 238 (tables g.emb small e (Equiv.refl _)) ?_
    intro a ha
    have ne : Entry.mix g.emb a ≠ 0 := fun eq => ha (mem_filter.mpr ⟨mem_univ _,eq⟩)
    exact branches g hp len w a _ (fun x hx => pass (a,x) (by simpa only [sectionAt,mem_filter,mem_univ,true_and] using hx)) (rowError g hp a ne)
  · refine sections _ _ _ fun a => ?_
    apply weaker (i := 26+217) _ (by decide)
    refine branches g hp len w a _ (fun x hx => pass (a,x) (by simpa only [sectionAt,mem_filter,mem_univ,true_and] using hx)) ?_
    refine Suffix.join _ _ _ 25 1 (tables _ g.small e order) ?_
    intro x hx
    have nz : Entry.mix g.rest (order x) ≠ 0 := fun eq => hx (mem_filter.mpr ⟨mem_univ _,eq⟩)
    refine Entry.merge _ (run (g.row a) (Entry.mix g.emb a) x.1) (Or.inr nz) _ ?_
    intro t ht
    simpa only [sectionAt,mem_filter,mem_univ,true_and,Entry.residual] using ht

/--
id: F0751
from: [I0155, F0742, F0743, F0750]
keywords: [input embedding, initial residual, adaptive scalar, terminal equations, interactive soundness]

For distinct fixed input tables, both true terminal equations with the same adaptive scalar imply at most 249 units of interactive error.
-/
theorem fixedInput (hp : 9 < p) (len : l ≤ 10) (w : Strategy F A n m l)
    (x y : Fin n → Row 10 → F) (v : First F n → F)
    (tables : g.emb = errors x y) (error : ∀ a, w.delta a = v a - readAt x a)
    (bad : x ≠ y) (s : Finset (First F n × Later F A m l))
    (model : ∀ u ∈ s, terminal (w.cont u.1 u.2.1.1)
      (Entry.mix g.rest (order u.2.1.1.1) + u.2.1.1.2 *
        run (g.row u.1) (v u.1 - readAt y u.1) u.2.1.1.1.1) u.2.1.2)
    (state : ∀ u ∈ s, (w.test u.1 u.2.1 u.2.2.1).passes (v u.1 - readAt x u.1) u.2.2.2) :
    bound (Q F) 249 s := by
  refine interactive g hp len w (Or.inl (tables.symm ▸ separate x y bad)) s ?_
  intro u hu
  constructor
  · intro hz
    have hm := model u hu
    rw [twoReads x y, ← error, hz, zero_add, ← tables] at hm
    exact hm
  · intro _
    rw [error]
    exact state u hu

end
end Akita.EmbeddingLink
