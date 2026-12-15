import Akita.RoomyPair
import Akita.WeightBasis
import Akita.BlockScores

/-! Project the same matrix columns across a batch. Tags that distinguish
output pieces must commute with the column contraction. Conditional error
bounds concern the interactive arithmetic with authentic terminal reads. -/
namespace Akita.ScaleScreen
open Finset Suffix Tagged Transcript
noncomputable section
variable {F S O T U M K I : Type*} [Field F] {n m d k : ℕ}

/--
id: F1551
from: [I0226, F0636]
keywords: [routed MoE, column packing, common row projection]

A public reindexing of the tile and input column gives one inner
product for every slot, even with different local masks.
-/
theorem flatten [Fintype M] [Fintype K] [Fintype I] [Fintype O] [Fintype T]
    [Fintype U] [DecidableEq O] (e : U ≃ M × K) (owner : M → O)
    (a : I → F) (b : S → T → F) (tag : S → O → F)
    (w : M → I → K → F) (x : S → M → T → K → F) :
    ∃ y : U → F, ∀ s : S,
      (∑ o, tag s o * ∑ t, b s t * ∑ i, a i *
        ∑ j, if owner j = o then ∑ c, w j i c * x s j t c else 0) =
      ∑ u, y u * (tag s (owner (e u).1) * ∑ t, b s t * x s (e u).1 t (e u).2) := by
  refine ⟨fun u => ∑ i, a i * w (e u).1 i (e u).2, fun s => ?_⟩
  rw [Routed.combined]
  let f (p : M × K) := (∑ i, a i * w p.1 i p.2) *
    (tag s (owner p.1) * ∑ t, b s t * x s p.1 t p.2)
  exact (Fintype.sum_prod_type f).symm.trans (Equiv.sum_comp e f).symm

/--
id: F1552
from: [I0226]
keywords: [column padding, shard, independent verification]

Columns outside an injective placement contribute nothing if at least
one of the two factors vanishes there.
-/
theorem padding [Fintype K] [Fintype U] (e : K ↪ U) (y x : U → F)
    (pad : ∀ u, u ∉ Set.range e → y u = 0 ∨ x u = 0) :
    ∑ u, y u * x u = ∑ i, y (e i) * x (e i) := by
  classical
  calc
    _ = ∑ u ∈ univ.map e, y u * x u := by
      symm
      refine sum_subset (subset_univ _) (fun u _ hu => ?_)
      exact mul_eq_zero.mpr (pad u (fun ⟨i,hi⟩ => hu (mem_map.mpr ⟨i,mem_univ _,hi⟩)))
    _ = _ := sum_map univ e (fun u => y u * x u)

/--
id: F1553
from: [I0119, I0227]
keywords: [shared input, routed expert, role tags, projection]

Place the common layer factor in the local input. Distinct row
pieces may have different heights and share exactly one local vector.
-/
theorem bank [Fintype O] [Fintype U] (J : O → Type*) [∀ o, Fintype (J o)]
    (w : (o : O) → J o → U → F) (a : (o : O) → J o → F)
    (tag : O → F) (l : U → F) (v : S → U → F) (s : S) :
    (∑ o, tag o * ∑ u, (∑ i, a o i * w o i u) * (l u * v s u)) =
    ∑ u, (∑ o, tag o * ∑ i, a o i * w o i u) * (l u * v s u) := by
  simp only [mul_sum, sum_mul, mul_assoc]
  rw [sum_comm]

/--
id: F1554
from: [I0227, F0434]
keywords: [Akita terminal, shared input, role tags, column contraction]

The same linear combination may follow all column challenges.
This includes zero-padded shards with the same column order.
-/
theorem terminal [Fintype O] [Fintype U] (tag : O → F)
    (rows : U → O → F) (point : U → F) :
    (∑ u, point u * ∑ o, tag o * rows u o) =
    ∑ o, tag o * ∑ u, point u * rows u o := by
  have commute := (WeightBasis.arbitraryPrefix univ univ univ
    (fun o (_ : Unit) => tag o) rows (fun _ _ => 0) point).2 ()
  simpa only [WeightBasis.shrink, LowProjection.project] using commute

/--
id: F1555
from: [I0227, F1554]
keywords: [nonconstant tag, cancellation, model evaluation]

At the midpoint, two rows can have identical openings but distinct
tagged contractions when the tag varies by column.
-/
theorem varying :
    ((1:ℚ) + (-1))/2 = (0+0)/2 ∧ (1*1+0*(-1):ℚ)/2 ≠ (1*0+0*0)/2 := by norm_num

/--
id: F1556
from: [I0026, I0226]
keywords: [expert union, routed MoE, occupancy, batch]

The number of touched experts is at most both the row count and the
expert count. A surjective routing attains the second bound.
-/
theorem coverage [Fintype T] [Fintype M] [DecidableEq M] (route : T → M) :
    (univ.image route).card ≤ min (Fintype.card T) (Fintype.card M) ∧
    (Function.Surjective route → (univ.image route).card = Fintype.card M) := by
  refine ⟨le_min ((card_image_le.trans_eq card_univ)) (card_le_univ _), fun h => ?_⟩
  have eq : univ.image route = univ := by
    ext i
    obtain ⟨t,rfl⟩ := h i
    simp
  rw [eq,card_univ]

/--
id: F1557
from: [I0223, I0227]
keywords: [sumcheck, shard retirement, local residual]

Removing any set of completed shards with authentic terminal reads
from the same slot leaves the discrepancy unchanged.
-/
theorem retireSet (shards : Finset O) (sent actual : O → F)
    (ok : ∀ o ∈ shards, sent o = actual o) (input : S → O → F) (s : S) (z t : F) :
    (z - ∑ o ∈ shards, sent o * input s o) -
    (t - ∑ o ∈ shards, actual o * input s o) = z-t := by
  rw [sum_congr rfl fun o ho => congrArg (· * input s o) (ok o ho)]
  ring

inductive Batch (F S : Type*) : ℕ → Type _
  | done : Batch F S 0
  | step {n} (msg : S → V F 2) (next : F → Batch F S n) : Batch F S (n+1)

def branch (s : S) : {n : ℕ} → Batch F S n → Messages F 1 n
  | 0, .done => .done
  | _+1, .step msg more => .step (msg s) (fun r => branch s (more r))

def follow : {n : ℕ} → Batch F S n → (S → F) → V F n → S → F
  | 0, .done, z, _ => z
  | _+1, .step msg more, z, r =>
    follow (more (r 0)) (fun s => (roundPoly (k:=1) (z s) (msg s)).eval (r 0)) (Fin.tail r)

/--
id: F1558
from: [I0223, I0227]
keywords: [quadratic sumcheck, joint adaptivity, slot projection]

Any slot in the joint difference tree follows its local quadratic
messages with exactly the same common challenges.
-/
theorem localRun (s : S) (t : Batch F S n) (z : S → F) (r : V F n) :
    follow t z r s = run (branch s t) (z s) r := by
  induction t generalizing z with
  | done => rfl
  | step msg more ih =>
    simp only [follow, branch, run]
    exact ih (r 0) _ _

variable [Fintype F] [DecidableEq F]
abbrev Tape (F : Type*) (m n k : ℕ) := V F (m+n) × V F k

/--
id: F1559
from: [I0227, F0534, F0616, F1217, F1558]
keywords: [independent verification, interactive error, tagged residual, shared challenges]

For a designated false slot with errors fixed before the initial
tags, authentic terminal values leave a degree-two loss per column
round after the largest tagged error table. Peers may adapt jointly.
-/
theorem risk (h : Good F 1) (s : S) (t : Fin m → Table n F)
    (small : ∀ i, (t i).arity ≤ d) (bad : Entry.wrong t)
    (tree : V F (m+n) → Batch F S k) (init : V F (m+n) → S → F)
    (start : ∀ x, init x s = Entry.mix t x)
    (a : Finset (Tape F m n k))
    (pass : ∀ xy ∈ a, follow (tree xy.1) (init xy.1) xy.2 s = 0) :
    bound (Q F) (d+1+k*2) a := by
  refine Suffix.join a _ _ _ _ (Entry.tables t small bad (Equiv.refl _)) ?_
  intro x hx
  have ne : init x s ≠ 0 := by
    rw [start]
    exact fun z => hx (mem_filter.mpr ⟨mem_univ _,z⟩)
  have sub : sectionAt a x ⊆ univ.filter
      (fun r => init x s ≠ 0 ∧ run (branch s (tree x)) (init x s) r = 0) := by
    intro r hr
    refine mem_filter.mpr ⟨mem_univ _,ne,?_⟩
    rw [← localRun]
    exact pass (x,r) (mem_filter.mp hr).2
  exact (Nat.mul_le_mul_right _ (card_le_card sub)).trans
    (BlockScores.lostScore h (branch s (tree x)) (init x s))

omit [Field F] in
/--
id: F1560
from: [I0227]
keywords: [independent verification, batch error, union bound]

Selecting any passing false slot after seeing the shared challenges
can be bounded by summing local budgets without independence.
-/
theorem choose [Fintype S] (a : S → Finset (Tape F m n k))
    (localCost : ∀ s, bound (Q F) d (a s)) :
    bound (Q F) (Fintype.card S*d) (univ.biUnion a) := by
  unfold bound at *
  refine (Nat.mul_le_mul_right _ card_biUnion_le).trans ?_
  rw [sum_mul]
  simpa only [sum_const,card_univ,smul_eq_mul, mul_assoc] using sum_le_sum (s:=univ)
    (fun i _ => localCost i)

/--
id: F1561
from: [I0226, I0227, E01911, E01912]
keywords: [Maverick, routed experts, memory, projected columns]

For the specified dimensions one shared vector and 24 local vectors
use the stated bytes before padding, other partials or allocation overhead.
-/
theorem extent :
    24*128*(5120+8192) = (40894464:ℕ) ∧
    48*3*5120+24*(16384+8192)+5120 = (1332224:ℕ) ∧
    (40894464+1332224)*25*16 = (16890675200:ℕ) ∧
    399676866560*13/8 > (257174781952+76947456000:ℕ) ∧
    30+1+24*2 = (79:ℕ) := by norm_num

end
end Akita.ScaleScreen
