import Akita.CarryProbes
import Akita.CornerReads
import Mathlib.Tactic.IntervalCases

/-! I0672. Sharing a correction after a rounding change. The inputs
of a necessary test must belong to the declared domain of the layer. -/
namespace Akita.SharedCarry
open Finset CarryProbes

variable {I J : Type*}

def sparse (D : ℤ) (w : I → ℤ) :=
  ∀ i j, i ≠ j → w i%D = 0 ∨ w j%D = 0
def compatible (D : ℤ) (w v : I → ℤ) :=
  (sparse D w ∧ sparse D v) ∨ ∀ i, w i%D = v i%D

/--
id: F4608
from: [I0672, F4606, F4607, E04756]
keywords: [sparse residue, paired tests, carry signature, shared rounding]

All distinct pairs suffice. If one pair has two active entries,
it supplies an anchor against which every other coordinate is tested.
-/
theorem pairs (b : ℕ) (w v : I → ℤ) :
    (∀ i j, i ≠ j → same b (w i) (w j) (v i) (v j)) ↔ compatible (2^b) w v := by
  simp only [classify]
  constructor
  · intro h
    by_cases thin : sparse (2^b) w
    · left
      refine ⟨thin,fun i j ij => ?_⟩
      have hit := h i j ij
      have z := thin i j ij
      omega
    · unfold sparse at thin
      push Not at thin
      obtain ⟨i,j,ij,hi,hj⟩ := thin
      have first := h i j ij
      right
      intro k
      by_cases ki : k=i
      · subst k
        omega
      · have next := h k i ki
        omega
  · rintro (⟨p,q⟩|eq) i j ij
    · exact Or.inl ⟨p i j ij,q i j ij⟩
    · exact Or.inr ⟨eq i,eq j⟩

variable [Fintype I]
def early (D : ℤ) (x w : I → ℤ) := ∑ i, x i*w i/D
def late (D : ℤ) (x w : I → ℤ) := (∑ i, x i*w i)/D
def gap (D : ℤ) (x w : I → ℤ) := late D x w-early D x w

/--
id: F4609
from: [I0672, F4527, F4580, E04753, E04755]
keywords: [round after summation, Euclidean division, early floor, accumulated remainder]

The correction is an integer carry, valid also for signed products.
-/
theorem carry (D : ℤ) (x w : I → ℤ) (hd : 0 < D) :
    gap D x w = (∑ i, (x i*w i)%D)/D := by
  have eq : (∑ i, (x i*w i)%D)+D*early D x w = ∑ i, x i*w i := by
    unfold early
    rw [mul_sum,← sum_add_distrib]
    exact sum_congr rfl fun i _ => Int.emod_add_mul_ediv _ _
  rw [gap,late,← eq,Int.add_mul_ediv_left _ _ hd.ne',add_sub_cancel_right]

private theorem nullTerm {D a : ℤ} (h : a%D = 0) (c : ℤ) :
    (c*a)%D = 0 := by rw [Int.mul_emod,h,mul_zero,Int.zero_emod]

/--
id: F4610
from: [I0672, F4609, E04755]
keywords: [sparse contribution, zero carry, per-term floor, delayed rounding]

One nonzero residue can never produce an aggregate carry.
-/
theorem single (D : ℤ) (x w : I → ℤ) (hd : 0 < D) (h : sparse D w) :
    gap D x w = 0 := by
  rw [carry _ _ _ hd]
  by_cases all : ∀ i, w i%D = 0
  · have t (i : I) := nullTerm (all i) (x i)
    simp [t]
  · push Not at all
    obtain ⟨k,hk⟩ := all
    rw [sum_eq_single k]
    · exact Int.ediv_eq_zero_of_lt (Int.emod_nonneg _ hd.ne') (Int.emod_lt_of_pos _ hd)
    · exact fun i _ neq => nullTerm ((h i k neq).resolve_right hk) _
    · simp

/--
id: F4611
from: [I0672, F4609, F4610, E04755]
keywords: [remainder matching, shared low bits, common correction, signed inputs]

The same correction works for every signed input. This direction
does not require a power-of-two denominator.
-/
theorem share (D : ℤ) (x w v : I → ℤ) (hd : 0 < D) (h : compatible D w v) :
    gap D x w = gap D x v := by
  rcases h with ⟨p,q⟩|eq
  · rw [single _ _ _ hd p,single _ _ _ hd q]
  · rw [carry _ _ _ hd,carry _ _ _ hd]
    congr 1
    refine sum_congr rfl fun i _ => ?_
    rw [Int.mul_emod,eq i,← Int.mul_emod]

/--
id: F4612
from: [I0672, F4607, F4608, F4609, F4611, E04756]
keywords: [carry equivalence, two-coordinate probes, nonnegative input, total mass cap]

Rows of mass at most the divisor already decide equality on the
entire signed input space. The proof uses powers of two for both
the modulus and the two active test weights.
-/
theorem capped (b : ℕ) (w v : I → ℤ) :
    (∀ x, (∀ i, 0 ≤ x i) → ∑ i, x i ≤ 2^b → gap (2^b) x w = gap (2^b) x v) ↔
      compatible (2^b) w v := by
  classical
  have hd : (0:ℤ) < 2^b := by positivity
  refine ⟨fun h => (pairs b w v).mp ?_,fun h x _ _ => share _ _ _ _ hd h⟩
  intro i j neq m n hm hn
  let x := fun t => (if t=i then (2:ℤ)^m else 0)+(if t=j then (2:ℤ)^n else 0)
  have nn (t : I) : 0 ≤ x t := by unfold x; split_ifs <;> positivity
  have bound : ∑ t, x t ≤ (2:ℤ)^b := by
    have p := pow_le_pow_right₀ (by decide : (1:ℤ) ≤ 2) (show m+1 ≤ b from hm)
    have q := pow_le_pow_right₀ (by decide : (1:ℤ) ≤ 2) (show n+1 ≤ b from hn)
    rw [pow_succ] at p q
    simp only [x,sum_add_distrib,sum_ite_eq',mem_univ,if_true]
    omega
  have probe (u : I → ℤ) : hit b (u i) (u j) m n ↔ 1 ≤ gap (2^b) x u := by
    have decomp (t : I) : (x t*u t)%(2^b) =
        (if t=i then rem b (u i) m else 0)+(if t=j then rem b (u j) n else 0) := by
      by_cases a : t=i
      · subst t
        simp [x,neq,rem]
      by_cases c : t=j
      · subst t
        simp [x,a,rem]
      simp [a,c,x]
    rw [carry _ _ _ hd,Int.le_ediv_iff_mul_le hd,one_mul]
    simp only [decomp,sum_add_distrib,sum_ite_eq',mem_univ,if_true,hit]
  rw [probe,probe,h x nn bound]

/--
id: F4613
from: [I0672, F4609, F4611, F4612, E04756]
keywords: [padded row, fixed mass, zero residue coordinate, sharp carry condition]

One common zero residue is sufficient to absorb all unused mass.
It is enough that the total mass is at least the divisor.
-/
theorem padded (b : ℕ) (M : ℤ) (w v : I → ℤ) (p : I)
    (large : 2^b ≤ M) (hw : w p%(2^b) = 0) (hv : v p%(2^b) = 0) :
    (∀ x, CornerReads.mass M x → gap (2^b) x w = gap (2^b) x v) ↔
      compatible (2^b) w v := by
  classical
  have hd : (0:ℤ) < 2^b := by positivity
  refine ⟨fun h => (capped b w v).mp ?_,fun h x _ => share _ _ _ _ hd h⟩
  intro x nn size
  let y := fun i => x i + if i=p then M-∑ k, x k else 0
  have row : CornerReads.mass M y := by
    constructor
    · intro i
      have := nn i
      unfold y
      split <;> omega
    · simp [y,sum_add_distrib]
  have stay (u : I → ℤ) (hu : u p%(2^b) = 0) : gap (2^b) y u = gap (2^b) x u := by
    rw [carry _ _ _ hd,carry _ _ _ hd]
    congr 1
    refine sum_congr rfl fun i _ => ?_
    by_cases eq : i=p
    · subst i
      rw [nullTerm hu,nullTerm hu]
    · simp [y,eq]
  rw [← stay w hw,← stay v hv,h _ row]

/--
id: F4614
from: [I0672, F4613, E04756]
keywords: [fixed mass exception, equal carry, incompatible residues, no padding]

At total mass four these two constant columns have identical
corrections but different responses to the mass-two probe.
-/
theorem exception :
    let c := fun a i j : ℤ => ((i+j)*a)/4-i*a/4-j*a/4
    (∀ i j, 0 ≤ i → 0 ≤ j → i+j=4 → c 1 i j = c 3 i j) ∧ c 1 1 1 ≠ c 3 1 1 := by
  dsimp
  constructor
  · intro i j hi hj sum
    have top : i ≤ 4 := by omega
    interval_cases i <;> omega
  · decide

/--
id: F4615
from: [I0672, F2962, F3287, F4611, E04755]
keywords: [zero-sum projection, shared carry, exact elimination, floor placement]

A subsequent integer projection sees only its coefficient sum
times one common carry. No separate equality of the raw columns
is claimed.
-/
theorem projection [Fintype J] (D : ℤ) (x a : I → ℤ) (w : J → I → ℤ) (p : J → ℤ)
    (hd : 0 < D) (classed : ∀ j, compatible D (w j) a) :
    (∑ j, p j * late D x (w j)) =
      (∑ j, p j * early D x (w j)) + (∑ j, p j)*gap D x a := by
  rw [sum_mul,← sum_add_distrib]
  refine sum_congr rfl fun j _ => ?_
  rw [← share _ x _ _ hd (classed j),gap]
  ring

end Akita.SharedCarry
