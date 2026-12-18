import Akita.AxisOffsets

/-! I0668. Design the grid while the integer representatives of
dyadic coefficients can still move within individual intervals. -/
namespace Akita.WeightBoxes
open Finset
variable {I J : Type*}

def fits (L U : I → J → ℤ) (p : I → ℤ) (q : J → ℤ) :=
  ∀ i j, L i j ≤ p i-q j ∧ p i-q j ≤ U i j

inductive Walk (L U : I → J → ℤ) (o : I) : I → ℤ → Prop
  | start : Walk L U o o 0
  | step {i : I} {v : ℤ} (h : Walk L U o i v) (j : J) (k : I) :
      Walk L U o k (v+(U k j-L i j))

variable (L U : I → J → ℤ)

/--
id: F4567
from: [I0668, F3868, E04734]
keywords: [difference constraints, column elimination, individual intervals, integer potential]

Eliminate every column potential separately by comparing all
lower endpoints with all upper endpoints for that column.
-/
theorem columns [Fintype I] [Nonempty I] (p : I → ℤ) :
    (∃ q, fits L U p q) ↔ ∀ i k j, p k ≤ p i+(U k j-L i j) := by
  constructor
  · rintro ⟨q,h⟩ i k j
    have hi := h i j
    have hk := h k j
    omega
  · intro h
    have ex (j : J) : ∃ y, ∀ i, L i j ≤ p i-y ∧ p i-y ≤ U i j := by
      obtain ⟨i,_,least⟩ := exists_min_image univ (fun i => p i-L i j) univ_nonempty
      refine ⟨p i-L i j,fun k => ?_⟩
      have b := least k (mem_univ _)
      have a := h i k j
      omega
    choose q hq using ex
    exact ⟨q,fun i j => hq j i⟩

/--
id: F4568
from: [I0668, F3869, F3870, F4567, E04736]
keywords: [alternating cycle, interval feasibility, integral potentials, shortest path]

One origin suffices because the bipartite matrix supplies return
paths. Bounds may be arbitrary signed integers and differ by cell.
-/
theorem criterion [Fintype I] (o : I) (b : J) :
    (∃ p q, fits L U p q) ↔ ∀ z, Walk L U o o z → 0 ≤ z := by
  letI : Nonempty I := ⟨o⟩
  constructor
  · rintro ⟨p,q,h⟩
    have le := (columns L U p).mp ⟨q,h⟩
    have along (i : I) (z : ℤ) (w : Walk L U o i z) : p i ≤ p o+z := by
      induction w with
      | start => simp
      | @step i z _ j k ih =>
        have hk := le i k j
        omega
    intro z path
    have bound := along o z path
    omega
  · intro h
    let S := fun i => {z | Walk L U o i z}
    have live (i : I) : (S i).Nonempty := ⟨_,Walk.step Walk.start b i⟩
    have bound (i : I) : BddBelow (S i) := by
      refine ⟨L i b-U o b,?_⟩
      intro v hv
      have ret := h _ (Walk.step hv b o)
      omega
    let p := fun i => sInf (S i)
    refine ⟨p,(columns L U p).mpr ?_⟩
    intro i k j
    have w : Walk L U o i (p i) := Int.csInf_mem (live i) (bound i)
    exact csInf_le (bound k)
      (show p i+(U k j-L i j) ∈ S k from Walk.step w j k)

def stored (l u : ℤ) :=
  ∃ (B : I → J → ℤ) (p : I → ℤ) (q : J → ℤ),
    ∀ i j, (l ≤ B i j ∧ B i j ≤ u) ∧
      L i j ≤ B i j+p i-q j ∧ B i j+p i-q j ≤ U i j

/--
id: F4569
from: [I0668, F4556, E04734]
keywords: [bounded code, admissible integers, independent rounding, interval intersection]

Once the potentials are known there is a direct choice for each
stored code. Empty coefficient intervals must still be excluded.
-/
theorem eliminate (l u : ℤ) (width : l ≤ u) :
    stored L U l u ↔ (∀ i j, L i j ≤ U i j) ∧
      ∃ p q, fits (fun i j => L i j-u) (fun i j => U i j-l) p q := by
  constructor
  · rintro ⟨B,p,q,h⟩
    refine ⟨fun i j => (h i j).2.1.trans (h i j).2.2,p,q,fun i j => ?_⟩
    have c := h i j
    dsimp only
    omega
  · rintro ⟨nonempty,p,q,h⟩
    refine ⟨fun i j => max l (L i j-p i+q j),p,q,fun i j => ?_⟩
    have cap := h i j
    have ne := nonempty i j
    dsimp only at cap ⊢
    omega

def lo (z e G : ℤ) := -((e-z)/G)
def hi (z e G : ℤ) := (e+z)/G

/--
id: F4570
from: [I0668, E04734, E04736]
keywords: [signed ceiling, dyadic error, rounding interval, integer representative]

Use directed division even at a negative endpoint. The target z
and the error e are in units of the same fine grid.
-/
theorem cell (z e G n : ℤ) (hG : 0 < G) :
    |G*n-z| ≤ e ↔ lo z e G ≤ n ∧ n ≤ hi z e G := by
  unfold lo hi
  rw [neg_le,abs_le,Int.le_ediv_iff_mul_le hG,Int.le_ediv_iff_mul_le hG,
    neg_mul,mul_comm n G]
  omega

def allowed (R E : I → J → ℤ) (r : I → ℤ) (s : J → ℤ) (H g l u : ℤ) :=
  ∃ (B : I → J → ℤ) (p : I → ℤ) (q : J → ℤ), ∀ i j,
    (l ≤ B i j ∧ B i j ≤ u) ∧
      |H*(r i-s j+g*(B i j+p i-q j))-R i j| ≤ E i j

/--
id: F4571
from: [I0668, F4557, F4568, F4569, F4570, E04736]
keywords: [quantization feasibility, matrix intervals, fixed residues, BF16, negative cycle]

At fixed residue offsets, nonempty directed rounding intervals and
a single negative-cycle test decide the entire grid design problem.
-/
theorem quantize [Fintype I] (o : I) (b : J) (R E : I → J → ℤ)
    (r : I → ℤ) (s : J → ℤ) (H g l u : ℤ) (hh : 0 < H) (hg : 0 < g) (hu : l ≤ u) :
    let z := fun i j => R i j-H*(r i-s j)
    let A := fun i j => lo (z i j) (E i j) (H*g)
    let C := fun i j => hi (z i j) (E i j) (H*g)
    allowed R E r s H g l u ↔ (∀ i j, A i j ≤ C i j) ∧
      ∀ v, Walk (fun i j => A i j-u) (fun i j => C i j-l) o o v → 0 ≤ v := by
  intro z A C
  rw [← criterion _ _ o b,← eliminate A C l u hu]
  have entry (i : I) (j : J) (n : ℤ) :
      |H*(r i-s j+g*n)-R i j| ≤ E i j ↔ A i j ≤ n ∧ n ≤ C i j := by
    rw [show H*(r i-s j+g*n)-R i j = (H*g)*n-z i j by unfold z; ring]
    exact cell _ _ _ _ (mul_pos hh hg)
  simp only [allowed,stored,entry]

end Akita.WeightBoxes
