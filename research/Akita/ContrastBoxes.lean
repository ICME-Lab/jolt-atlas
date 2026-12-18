import Akita.WeightBoxes
import Akita.AxisGrid

/-! I0668. Eliminate residue offsets by choosing the mixed differences
of the normalized matrix. -/
namespace Akita.ContrastBoxes
open AxisGrid
variable {I J : Type*} (L U : I → J → ℤ) (o : I) (b : J)

def lower (i : I) (j : J) := L i j-U o j-U i b+L o b
def upper (i : I) (j : J) := U i j-L o j-L i b+U o b
def within (W : I → J → ℤ) := ∀ i j, L i j ≤ W i j ∧ W i j ≤ U i j

/--
id: F4572
from: [I0668, F3871, F4557, E04737]
keywords: [rectangular contrast, interval enclosure, modular obstruction, anchor]

A single anchored rectangle restricts the allowed contrast. The
bound also holds when an index coincides with an anchor.
-/
theorem rectangle (W : I → J → ℤ) (good : within L U W) (i : I) (j : J) :
    lower L U o b i j ≤ contrast W o b i j ∧
      contrast W o b i j ≤ upper L U o b i j := by
  have h := good i j
  have r := good o j
  have s := good i b
  have t := good o b
  unfold lower upper contrast
  omega

def possible (g l u : ℤ) := ∃ W, within L U W ∧ fits W g l u

def passes (g l u : ℤ) (K : I → J → ℤ) :=
  (∀ z, WeightBoxes.Walk (fun i j => L i j-g*K i j)
    (fun i j => U i j-g*K i j) o o z → 0 ≤ z) ∧
  (∀ z, AxisOffsets.Trip K l u o o z → 0 ≤ z)

variable [Fintype I]

/--
id: F4573
from: [I0668, F3870, F4568, E04737]
keywords: [composing potentials, signed grid, unrestricted residue offsets, interval quantization]

One system fits the tolerances, the other fits the stored width.
Absorb any storage shift into the offsets of the first system.
-/
theorem combine (b : J) (g l u : ℤ) (K : I → J → ℤ)
    (h : passes L U o g l u K) : possible L U g l u := by
  obtain ⟨first,second⟩ := h
  obtain ⟨a,t,h⟩ := (WeightBoxes.criterion _ _ o b).mpr first
  obtain ⟨p,q,k⟩ := (AxisOffsets.criterion K l u o b).mpr second
  refine ⟨fun i j => g*K i j+a i-t j,fun i j => ?_,
    fun i j => K i j-p i+q j,fun i => a i+g*p i,fun j => t j+g*q j,
    fun i j => ⟨?_,k i j⟩⟩
  · have limits := h i j
    dsimp only at limits ⊢
    omega
  · ring

/--
id: F4574
from: [I0668, F3870, F4557, F4568, F4572, F4573, E04737]
keywords: [quantization design, independent offsets, storage width, mixed difference, cycle test]

An unrestricted search can use one unknown per ambiguous rectangle.
Once the contrast table is chosen, the two potential systems have
independent witnesses. The reverse implication even permits a table
with nonzero anchored entries.
-/
theorem split (g l u : ℤ) :
    possible L U g l u ↔ ∃ K,
      (∀ i j, lower L U o b i j ≤ g*K i j ∧ g*K i j ≤ upper L U o b i j) ∧
        passes L U o g l u K := by
  constructor
  · rintro ⟨W,good,B,a,t,e⟩
    let K := contrast B o b
    have eq (i : I) (j : J) : contrast W o b i j = g*K i j := by
      unfold K contrast
      rw [(e i j).1,(e o j).1,(e i b).1,(e o b).1]
      ring
    refine ⟨K,fun i j => ?_,?_,?_⟩
    · rw [← eq]
      exact rectangle _ _ _ _ _ good i j
    · apply (WeightBoxes.criterion _ _ o b).mp
      refine ⟨fun i => W i b,fun j => W o b-W o j,fun i j => ?_⟩
      have c := eq i j
      have bounds := good i j
      unfold contrast at c
      dsimp only
      omega
    · apply (AxisOffsets.criterion K l u o b).mp
      refine ⟨fun i => -B i b,fun j => B o j-B o b,fun i j => ?_⟩
      have bounds := (e i j).2
      dsimp only [K,contrast]
      omega
  · rintro ⟨K,_,first,second⟩
    exact combine L U o b g l u K ⟨first,second⟩

/--
id: F4575
from: [I0668, F4570, E04737]
keywords: [forced multiple, directed rounding, contrast interval, uniqueness]

A sufficiently short interval fixes the coefficient of the
multiple by its upper endpoint, if it has a solution at all.
-/
theorem force (l u g k : ℤ) (hg : 0 < g) (short : u-l < g)
    (h : l ≤ g*k ∧ g*k ≤ u) : k = u/g := by
  apply le_antisymm
  · rw [Int.le_ediv_iff_mul_le hg,mul_comm]
    exact h.2
  · have next : u/g < k+1 := by
      rw [Int.ediv_lt_iff_lt_mul hg,add_mul,one_mul,mul_comm k g]
      omega
    omega

/--
id: F4576
from: [I0668, F4573, F4574, F4575, E04737]
keywords: [forced contrast, small tolerance, exact quantizer, two cycle tests]

When each contrast interval has width below the stride, an explicit
table and two cycle tests decide feasibility. Empty rectangles need
no separate branch because a pass constructs legal weights.
-/
theorem forced (g l u : ℤ) (hg : 0 < g)
    (thin : ∀ i j, upper L U o b i j-lower L U o b i j < g) :
    possible L U g l u ↔
      passes L U o g l u (fun i j => upper L U o b i j/g) := by
  constructor
  · intro h
    obtain ⟨K,bounds,ok⟩ := (split L U o b g l u).mp h
    have fixed : K = fun i j => upper L U o b i j/g :=
      funext fun i => funext fun j => force _ _ _ _ hg (thin i j) (bounds i j)
    rw [← fixed]
    exact ok
  · exact combine L U o b g l u _

end Akita.ContrastBoxes
