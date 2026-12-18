import Akita.CornerReads

/-! I0669. Coefficients of step g at denominator gM. A common
coefficient offset can be folded into the unrestricted integer bias. -/
namespace Akita.CoarsePhase
open AxisGrid CornerReads Finset

variable {I : Type*} [Fintype I]
def ordinary (f : (I → ℤ) → ℤ) (M g : ℤ) :=
  ∃ (w : I → ℤ) (b : ℤ), ∀ x, mass M x → (b+g*dot x w)/(g*M) = f x

variable [DecidableEq I]
def vertex (M : ℤ) (i : I) (j : I) := if j=i then M else 0
def values (f : (I → ℤ) → ℤ) (M : ℤ) (i : I) := f (vertex M i)
def score (f : (I → ℤ) → ℤ) (M : ℤ) (x : I → ℤ) := dot x (values f M)

/--
id: F4584
from: [I0669, F2959, F4580, E04739]
keywords: [corner input, mass vertex, projection, single coordinate]

The designated single-coordinate inputs are genuine mass rows
and expose the associated coefficient.
-/
theorem atVertex (M : ℤ) (hm : 0 < M) (i : I) :
    mass M (vertex M i) ∧ ∀ w, dot (vertex M i) w = M*w i := by
  refine ⟨⟨fun j => ?_,?_⟩,fun w => ?_⟩
  · unfold vertex
    split <;> omega
  · simp [vertex]
  · simp [vertex,dot]

/--
id: F4585
from: [I0669, F4527, F4581, F4584, E04739, E04743]
keywords: [coarse coefficient, output equivalence, corner reconstruction, constant phase]

Choosing every coarse coefficient freely adds no expressive power
beyond choosing one constant phase with the corner answers fixed.
-/
theorem normal (f : (I → ℤ) → ℤ) (M g : ℤ) (hm : 0 < M) (hg : 0 < g) :
    ordinary f M g ↔ ∃ r : ℤ, (0 ≤ r ∧ r < M) ∧
      ∀ x, mass M x → (r+score f M x)/M = f x := by
  constructor
  · rintro ⟨w,b,h⟩
    let q := b/g
    have anchors (i : I) : values f M i = q/M+w i := by
      obtain ⟨row,read⟩ := atVertex M hm i
      unfold values
      rw [← h _ row,ReadingClasses.coarse _ _ _ _ hg,read,
        Int.add_mul_ediv_left _ _ hm.ne']
    refine ⟨q%M,⟨Int.emod_nonneg _ hm.ne',Int.emod_lt_of_pos _ hm⟩,fun x row => ?_⟩
    have s : score f M x = M*(q/M)+dot x w := by
      simp only [score,dot,anchors,mul_add,sum_add_distrib,← sum_mul,row.2]
    rw [s,← add_assoc,Int.emod_add_mul_ediv,← h _ row,ReadingClasses.coarse _ _ _ _ hg]
  · rintro ⟨r,_,h⟩
    refine ⟨values f M,g*r,fun x row => ?_⟩
    rw [ReadingClasses.coarse _ _ _ _ hg,Int.mul_ediv_cancel_left _ hg.ne']
    exact h x row

/--
id: F4586
from: [I0669, F4527, F4579, F4584, F4585, O0360, E04739]
keywords: [coarse grid feasibility, diameter test, output bias, full simplex]

The corner scores and target outputs alone decide whether any
coarse solution exists. Extremal rows can refute feasibility.
-/
theorem diameter [Nonempty I] (f : (I → ℤ) → ℤ) (M g : ℤ) (hm : 0 < M) (hg : 0 < g) :
    ordinary f M g ↔ ∀ x z, mass M x → mass M z →
      (M*f x-score f M x)-(M*f z-score f M z) < M := by
  let X := {x : I → ℤ // mass M x}
  obtain ⟨i⟩ := ‹Nonempty I›
  letI : Nonempty X := ⟨⟨_,(atVertex M hm i).1⟩⟩
  have test := adjustable (fun x : X => score f M x.val) (fun x => f x.val) M 0 hm
  simp only [abs_nonpos_iff,sub_eq_zero,mul_zero,zero_add,one_mul] at test
  constructor
  · intro h x z hx hz
    obtain ⟨r,_,ok⟩ := (normal f M g hm hg).mp h
    exact test.mp ⟨r,fun y => by rw [add_comm]; exact ok y y.property⟩ ⟨x,hx⟩ ⟨z,hz⟩
  · intro h
    obtain ⟨r,eq⟩ := test.mpr (fun x z => h _ _ x.property z.property)
    refine ⟨values f M,g*r,fun x hx => ?_⟩
    rw [ReadingClasses.coarse _ _ _ _ hg,Int.mul_ediv_cancel_left _ hg.ne',add_comm]
    exact eq ⟨x,hx⟩

/--
id: F4587
from: [I0669, F4521, F4585, O0360, E04739]
keywords: [coarse quantization obstruction, equal weighted corners, collision]

Two rows with equal corner score and distinct responses exclude
every ordinary column, even with an unrestricted signed bias.
-/
theorem obstruction (f : (I → ℤ) → ℤ) (M g : ℤ) (hm : 0 < M) (hg : 0 < g)
    (x z : I → ℤ) (hx : mass M x) (hz : mass M z)
    (same : score f M x = score f M z) (diff : f x ≠ f z) : ¬ ordinary f M g := by
  intro h
  obtain ⟨r,_,eq⟩ := (normal _ _ _ hm hg).mp h
  exact diff ((eq x hx).symm.trans (by rw [same,eq z hz]))

end Akita.CoarsePhase
