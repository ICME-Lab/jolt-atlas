import Akita.AxisOffsets
import Akita.ReadingClasses
import Akita.CommonMass
import Akita.TraceProduct

/-! I0666. Joint arithmetic constraints on public offsets, the stored
grid, the product accumulator and the signed rounding remainder. -/
namespace Akita.AxisGrid
open Finset

variable {I J : Type*}

def contrast (w : I → J → ℤ) (o : I) (b : J) (i : I) (j : J) :=
  w i j-w o j-(w i b-w o b)

def fits (w : I → J → ℤ) (g l u : ℤ) :=
  ∃ (B : I → J → ℤ) (a : I → ℤ) (t : J → ℤ),
    ∀ i j, w i j = g*B i j + a i - t j ∧ l ≤ B i j ∧ B i j ≤ u

/--
id: F4556
from: [I0666, F3868, E04727]
keywords: [integer potentials, floor division, scaled difference constraint, affine grid]

Flooring both potentials at once preserves inclusive bounds with
endpoints on the grid. The potentials may have different residues.
-/
theorem reduce (g x a t l u : ℤ) (hg : 0 < g)
    (s : g*l ≤ g*x-a+t ∧ g*x-a+t ≤ g*u) :
    l ≤ x-a/g+t/g ∧ x-a/g+t/g ≤ u := by
  have p : a ≤ t+(x-l)*g := by linarith only [s.1]
  have q : t ≤ a+(u-x)*g := by linarith only [s.2]
  have pa := Int.ediv_le_ediv hg p
  have qt := Int.ediv_le_ediv hg q
  rw [Int.add_mul_ediv_right _ _ hg.ne'] at pa qt
  omega

/--
id: F4557
from: [I0666, F3870, F3871, F4556, E04727]
keywords: [affine weight quantization, rectangular contrast, cycle certificate, signed width]

Anchored divisibility and ordinary offset feasibility at the
scaled width are jointly sufficient. Neither test needs to know
a solution of the other test.
-/
theorem criterion [Fintype I] (w : I → J → ℤ) (o : I) (b : J)
    (g l u : ℤ) (hg : 0 < g) :
    fits w g l u ↔ (∀ i j, g ∣ contrast w o b i j) ∧
      ∀ z, AxisOffsets.Trip w (g*l) (g*u) o o z → 0 ≤ z := by
  rw [← AxisOffsets.criterion w _ _ o b]
  constructor
  · rintro ⟨B,a,t,h⟩
    constructor
    · intro i j
      refine ⟨contrast B o b i j,?_⟩
      unfold contrast
      rw [(h i j).1,(h o j).1,(h i b).1,(h o b).1]
      ring
    · refine ⟨a,t,fun i j => ?_⟩
      obtain ⟨eq,lo,hi⟩ := h i j
      rw [show w i j - a i + t j = g*B i j by omega]
      exact ⟨mul_le_mul_of_nonneg_left lo hg.le,mul_le_mul_of_nonneg_left hi hg.le⟩
  · rintro ⟨div,a,t,h⟩
    choose B eq using div
    let p := fun i => a i-w i b
    let q := fun j => t j-(w o b-w o j)
    refine ⟨fun i j => B i j-p i/g+q j/g,fun i => w i b+g*(p i/g),
      fun j => w o b-w o j+g*(q j/g),fun i j => ?_⟩
    have unit := eq i j
    unfold contrast at unit
    constructor
    · linear_combination unit
    · apply reduce _ _ _ _ _ _ hg
      rw [show g*B i j-p i+q j = w i j-a i+t j by
        unfold p q
        linear_combination -unit]
      exact h i j

/--
id: F4558
from: [I0666, F3872, E04727]
keywords: [projected weight, integer stride, affine offset, rank one correction]

A direction against the old matrix needs one scaled direction
against B and two scalar corrections on the two axes.
-/
theorem projection {A : Type*} [CommRing A] [Fintype I] [Fintype J]
    (B : I → J → A) (p a : I → A) (c t : J → A) (g : A) :
    (∑ i, ∑ j, p i*c j*(g*B i j+a i-t j)) =
      g*(∑ i, ∑ j, p i*c j*B i j) +
        (∑ i, p i*a i)*(∑ j, c j) - (∑ i, p i)*(∑ j, c j*t j) := by
  rw [AxisOffsets.projected (fun i j => g*B i j)]
  simp only [mul_sum]
  simp only [mul_left_comm g (p _ * c _)]

variable [Fintype I]

def dot (x b : I → ℤ) := ∑ i, x i * b i

/--
id: F4559
from: [I0666, F2959, F4527, E04727]
keywords: [shared row quotient, fixed mass, signed bias, exact rounding, smaller remainder]

All columns use the same floor of the offset read with a common
bias. The per-column residue range is now d instead of g times d.
-/
theorem shared (x B a : I → ℤ) (g t m d b : ℤ) (hg : 0 < g)
    (mass : ∑ i, x i = g*m) :
    (dot x (fun i => g*B i+a i-t)+b)/(g*d) =
      ((dot x a+b)/g+(dot x B-m*t))/d := by
  have e : dot x (fun i => g*B i+a i-t)+b = dot x a+b+g*(dot x B-m*t) := by
    simp only [dot,mul_sub,mul_add,sum_sub_distrib,sum_add_distrib,← sum_mul,
      mul_left_comm (x _) g,← mul_sum,mass]
    ring
  rw [e,ReadingClasses.coarse _ _ _ _ hg]

/--
id: F4560
from: [I0666, F0521, F2959, E04727]
keywords: [row mass, residue representative, partial sum, exact accumulator]

An entrywise residue encoding no larger in magnitude than the
nonnegative original weights preserves a mass-based accumulator cap.
-/
theorem partialBound (x y B : I → ℤ) (M h : ℤ)
    (mass : ∑ i, x i = M) (small : ∀ i, |y i| ≤ x i)
    (short : ∀ i, |B i| ≤ h) (pos : 0 ≤ h) (t : Finset I) :
    |∑ i ∈ t, y i * B i| ≤ M*h := by
  apply (TraceProduct.partialSum univ t (subset_univ t) y B h (fun i _ => short i)).trans
  apply mul_le_mul_of_nonneg_right _ pos
  exact (sum_le_sum (fun i _ => small i)).trans_eq mass

/--
id: F4561
from: [I0666, F2959, F4559, F4560, E04727]
keywords: [attention, interpolated row, known mass, projected division, accumulator cap]

Apply the shared division and every partial sum bound directly
to a mass row constructed from two adjacent lookup columns.
-/
theorem attention [DecidableEq I] (e f a B : I → ℤ) (s : I)
    (K A g m t d b h : ℤ) (hk : 0 < K) (hg : 0 < g)
    (he : ∀ i, 0 ≤ e i) (hf : ∀ i, 0 ≤ f i)
    (hz : ∑ i, e i ≤ A) (hy : A < ∑ i, f i) (grid : K*A = g*m)
    (short : ∀ i, |B i| ≤ h) (pos : 0 ≤ h) :
    let k := CommonMass.portion K A (∑ i, e i) (∑ i, f i)
    let r := CommonMass.left K A (∑ i, e i) (∑ i, f i)
    let x := CommonMass.weight e f s K k r
    (dot x (fun i => g*B i+a i-t)+b)/(g*d) =
      ((dot x a+b)/g+(dot x B-m*t))/d ∧
    ∀ T : Finset I, |∑ i ∈ T, x i*B i| ≤ (K*A)*h := by
  obtain ⟨nn,mass⟩ := CommonMass.total e f s K A hk he hf hz hy
  exact ⟨shared _ _ _ _ _ _ _ _ hg (mass.trans grid),
    partialBound _ _ _ _ _ mass (fun i => (abs_of_nonneg (nn i)).le) short pos⟩

end Akita.AxisGrid
