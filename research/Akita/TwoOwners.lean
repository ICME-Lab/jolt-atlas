import Akita.FirstFault
import Akita.ChallengeRuns
import Mathlib.Algebra.BigOperators.Intervals

/-! I0603. Repetition under a conditional online price. Each event
must be observable before any future charge to the second lane.
Common failures are added once, with no repetition discount. -/
namespace Akita.TwoOwners
open Finset Suffix ChallengeRuns
noncomputable section

section Projections
variable {F : Type} [Field F] [Fintype F] [DecidableEq F] {n m l k : ℕ}

def matrix (e : Fin n → Fin m → F) (x : V F m × V F n) :=
  AffineBatch.form (fun i => AffineBatch.form (e i) x.1) x.2
def tensor (e : Fin l → Fin n → Fin m → F) (x : (V F m × V F n) × V F l) :=
  AffineBatch.form (fun i => matrix (e i) x.1) x.2

/--
id: F4034
from: [I0603, F1521, F1522]
keywords: [rank-one projection, affine shift, independent channel, matrix discrepancy]

For any fixed nonzero matrix entry a projection by independent
vectors costs two field units regardless of the row and column counts.
-/
theorem twoAxes (e : Fin n → Fin m → F) (i : Fin n) (j : Fin m) (bad : e i j ≠ 0) :
    protectedAt 2 (matrix e) := by
  refine ChallengeRuns.project (a:=1) (fun x r => AffineBatch.form (e r) x) i ?_
  apply affine (e i) j bad 0
  exact fun x hx => (zero_add _).trans (mem_filter.mp hx).2

/--
id: F4035
from: [I0603, F1522, F4034]
keywords: [tensor projection, causal update, stage tags, dimension-free loss]

The independently weighted stage, time and channel projection of
a fixed nonzero update error costs at most three field units.
-/
theorem threeAxes (e : Fin l → Fin n → Fin m → F) (h : Fin l) (i : Fin n) (j : Fin m)
    (bad : e h i j ≠ 0) : protectedAt 3 (tensor e) := by
  refine ChallengeRuns.project (a:=2) (fun x r => matrix (e r) x) h ?_
  apply twoAxes (e h) i j bad 0
  exact fun x hx => (zero_add _).trans (mem_filter.mp hx).2

/--
id: F4036
from: [I0603, F1520, F1521, F4035]
keywords: [independent mass tags, signed updates, rank-one projection, shared residual]

An independent mass residual can share the stage test at no extra
degree. At least one of the two genuine discrepancy arrays must differ.
-/
theorem joint (e : Fin l → Fin n → Fin m → F) (u : V F k)
    (bad : (∃ h i j, e h i j ≠ 0) ∨ (∃ r, u r ≠ 0)) :
    protectedAt 3 (fun x : ((V F m × V F n) × V F l) × V F k =>
      tensor e x.1 + AffineBatch.form u x.2) := by
  refine ChallengeRuns.disjoint (a:=3) (b:=1) (tensor e) (AffineBatch.form u) ?_
  rcases bad with ⟨h,i,j,b⟩|⟨r,b⟩
  · exact Or.inl (threeAxes e h i j b)
  · exact Or.inr (affine u r b)
end Projections

section Timing
variable {Ω H : Type*} [Fintype Ω] [DecidableEq Ω] [Fintype H] [DecidableEq H]
variable {q d n : ℕ}

/--
id: F4037
from: [I0603, F4008]
keywords: [conditional probability, adaptive schedule, filtration, earlier hit]

If a previous hit is determined by the current history and each
history prices a fresh hit, the same price holds relative to all
tapes with that previous hit. No independence of the attempts is used.
-/
theorem relative (past now : Finset Ω) (view : Ω → H)
    (fixed : ∀ x ∈ past, ∀ y, view y = view x → y ∈ past)
    (price : ∀ h, (now.filter (fun x => view x = h)).card * q ≤
       d * (univ.filter (fun x => view x = h)).card) :
    (past ∩ now).card * q ≤ d * past.card := by
  refine FirstFault.average _ _ view fun h => ?_
  by_cases seen : ∃ x ∈ past, view x = h
  · obtain ⟨x,hx,rfl⟩ := seen
    have eq : past.filter (fun z => view z = view x) =
        univ.filter (fun z => view z = view x) := by
      ext y
      simp only [mem_filter,mem_univ,true_and]
      exact ⟨And.right,fun e => ⟨fixed x hx y e,e⟩⟩
    rw [eq]
    exact (Nat.mul_le_mul_right _ (card_le_card
      (filter_subset_filter _ inter_subset_right))).trans (price _)
  · have empty : (past ∩ now).filter (fun z => view z = h) = ∅ := by
      apply eq_empty_of_forall_notMem
      intro z hz
      obtain ⟨a,b⟩ := mem_filter.mp hz
      exact seen ⟨z,(mem_inter.mp a).1,b⟩
    simp [empty]

def pairs (E : ℕ → Finset Ω) (n : ℕ) :=
  (range n).biUnion fun j => (range j).biUnion fun i => E i ∩ E j

/--
id: F4038
from: [I0603, F4037]
keywords: [adaptive two hits, interleaved attempts, unordered pair, verifier completion]

With a fresh rate d/q even conditional on any earlier hit, the
probability of two distinct hits is at most choose(n,2) times that
rate squared. The horizon includes any verifier-initiated trials.
-/
theorem pricePairs (E : ℕ → Finset Ω)
    (first : ∀ i < n, bound q d (E i))
    (later : ∀ i j, i < j → j < n → (E i ∩ E j).card*q ≤ d*(E i).card) :
    bound (q*q) (n.choose 2 * (d*d)) (pairs E n) := by
  have joint (i j : ℕ) (ij : i < j) (jn : j < n) :
      (E i ∩ E j).card*(q*q) ≤ d*d*Fintype.card Ω := by
    rw [← mul_assoc]
    refine (Nat.mul_le_mul_right q (later i j ij jn)).trans ?_
    rw [mul_assoc,mul_assoc]
    exact Nat.mul_le_mul_left _ (first i (ij.trans jn))
  unfold bound pairs
  refine (Nat.mul_le_mul_right _ card_biUnion_le).trans ?_
  rw [sum_mul,Nat.choose_two_right,← sum_range_id,sum_mul,sum_mul]
  apply sum_le_sum
  intro j hj
  refine (Nat.mul_le_mul_right _ card_biUnion_le).trans ?_
  rw [sum_mul,mul_assoc j]
  calc
    _ ≤ ∑ _ ∈ range j, d*d*Fintype.card Ω :=
        sum_le_sum fun i hi => joint i j (mem_range.mp hi) (mem_range.mp hj)
    _ = _ := by simp

/--
id: F4039
from: [I0603, F4038]
keywords: [proof repetition, two domains, common failure, adaptive soundness]

Distinct live events are required on the two successful lanes outside
a shared exceptional set. The shared price is added without squaring.
-/
theorem both (E : ℕ → Finset Ω) (s shared : Finset Ω) (a : ℕ)
    (first : ∀ i < n, bound q d (E i))
    (later : ∀ i j, i < j → j < n → (E i ∩ E j).card*q ≤ d*(E i).card)
    (common : bound (q*q) a shared)
    (distinct : ∀ x ∈ s, x ∉ shared → ∃ i < n, ∃ j < n, i ≠ j ∧ x ∈ E i ∧ x ∈ E j) :
    bound (q*q) (a+n.choose 2*(d*d)) s := by
  have sub : s ⊆ shared ∪ pairs E n := by
    intro x hx
    by_cases b : x ∈ shared
    · exact mem_union_left _ b
    obtain ⟨i,hi,j,hj,ne,u,v⟩ := distinct x hx b
    apply mem_union_right
    rcases lt_or_gt_of_ne ne with lt|gt
    · exact mem_biUnion.mpr ⟨j,mem_range.mpr hj,
        mem_biUnion.mpr ⟨i,mem_range.mpr lt,mem_inter.mpr ⟨u,v⟩⟩⟩
    · exact mem_biUnion.mpr ⟨i,mem_range.mpr hi,
        mem_biUnion.mpr ⟨j,mem_range.mpr gt,mem_inter.mpr ⟨v,u⟩⟩⟩
  unfold bound
  refine (Nat.mul_le_mul_right _ ((card_le_card sub).trans (card_union_le _ _))).trans ?_
  rw [add_mul,add_mul]
  exact Nat.add_le_add common (pricePairs E first later)

omit [DecidableEq Ω] in
/--
id: F4040
from: [I0603]
keywords: [preimage timing, missing child, hash tree, predictable target]

At a parent with at least one unresolved child, eventual completion
requires the later discovery of one already specified missing value.
The price here is per parent and per possible later answer.
-/
theorem missing {A : Type*} (required known : Finset A) (s : Finset Ω)
    (unresolved : ¬required ⊆ known) (found : Ω → A → Prop)
    (complete : ∀ x ∈ s, ∀ t ∈ required, t ∉ known → found x t)
    (later : ∀ t ∈ required, t ∉ known → ∀ v : Finset Ω,
      (∀ x ∈ v, found x t) → bound q d v) : bound q d s := by
  obtain ⟨t,ht,h⟩ := not_subset.mp unresolved
  exact later t ht h s (fun x hx => complete x hx t ht h)

end Timing

def fieldSize : ℕ := (2^64-59)^2
def horizon : ℕ := 2^64+2^20

/--
id: F4041
from: [I0603, F4039]
keywords: [query budget, conditional error, two transcripts, sensitivity]

At this illustrative horizon a ten-unit online price leaves room
for twenty times the squared horizon in additional field-square units
and still clears 121 bits. A price of 24 misses 120 by this calculation
even before shared terms. These are arithmetic comparisons only.
-/
theorem comparison :
    let q := fieldSize
    let n := horizon
    (20*n^2+(n*(n-1)/2)*(10*10))*2^121 ≤ q*q ∧
    q*q < ((n*(n-1)/2)*(24*24))*2^120 ∧
    (10*(2^24+2^20))*2^100 ≤ q ∧ q < (24*2^24)*2^100 := by
  decide

/--
id: F4042
from: [I0603, F4037, F4039, F4041]
keywords: [conditional security, query budget, two proofs, filtration, shared failure]

The illustrative 121-bit conclusion follows for any finite experiment
meeting all four premises. In particular the common error bound and
distinct online witnesses are hypotheses, including for any native
events that are to be charged. This statement does not assert that
a particular implementation or cryptographic reduction supplies them.
-/
theorem conditional {Ω H : Type*} [Fintype Ω] [DecidableEq Ω] [Fintype H] [DecidableEq H]
    (E : ℕ → Finset Ω) (view : ℕ → Ω → H) (s shared : Finset Ω)
    (past : ∀ i j, i < j → j < horizon → ∀ x ∈ E i, ∀ y, view j y = view j x → y ∈ E i)
    (rate : ∀ j < horizon, ∀ h,
      ((E j).filter (fun x => view j x = h)).card * fieldSize ≤
      10 * (univ.filter (fun x => view j x = h)).card)
    (common : bound (fieldSize*fieldSize) (20*horizon^2) shared)
    (distinct : ∀ x ∈ s, x ∉ shared → ∃ i < horizon, ∃ j < horizon,
        i ≠ j ∧ x ∈ E i ∧ x ∈ E j) :
    bound (2^121) 1 s := by
  have one (i : ℕ) (hi : i < horizon) : bound fieldSize 10 (E i) := by
    have h := relative univ (E i) (view i) (by simp) (rate i hi)
    simpa only [univ_inter,card_univ] using h
  have result := both E s shared _ one
    (fun i j ij hj => relative _ _ _ (past i j ij hj) (rate j hj)) common distinct
  rw [bound,Nat.choose_two_right] at result
  have budget := comparison.1
  unfold bound
  rw [one_mul]
  apply Nat.le_of_mul_le_mul_left _ (show 0 < fieldSize*fieldSize by decide)
  calc
    _ = (s.card*(fieldSize*fieldSize))*2^121 := by ring
    _ ≤ _ := Nat.mul_le_mul_right _ result
    _ = ((20*horizon^2 + horizon*(horizon-1)/2*(10*10))*2^121)*Fintype.card Ω := by ring
    _ ≤ _ := Nat.mul_le_mul_right _ budget
end
end Akita.TwoOwners
