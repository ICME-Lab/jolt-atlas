import Akita.CellMesh
import Akita.CappedCongruence

/-! I0683. Transfer the criterion back to the actual integer
quotients, including signed inputs of fixed positive total. -/
namespace Akita.IntegerCells
open Finset AxisGrid CellBalance CellMesh
variable {I V : Type} [Fintype I] [Fintype V]

def fits (X : I → V → ℤ) (b y : I → ℤ) (M : ℤ) (g : ℕ) :=
  ∃ w : V → ℤ, ∀ i, (dot (X i) w+g*b i)/(g*M) = y i

def inputs (X : I → V → ℤ) (i : I) (v : V) : ℚ := X i v
def low (b y : I → ℤ) (M : ℤ) (i : I) : ℚ := (M*y i-b i : ℤ)
def high (b y : I → ℤ) (M : ℤ) (i : I) : ℚ := (M*y i-b i+M : ℤ)

/--
id: F4750
from: [I0669, I0682, I0683, F4577, F4734, E04808]
keywords: [integer quotient, half-open cell, rational pullback, signed read]

The equality to one output label can be checked on a rational
phase even for negative scores and numerators.
-/
theorem pullback (g M n b y : ℤ) (hg : 0 < g) (hm : 0 < M) :
    (n+g*b)/(g*M)=y ↔
      ((M*y-b : ℤ) : ℚ) ≤ (n:ℚ)/g ∧ (n:ℚ)/g < ((M*y-b+M : ℤ) : ℚ) := by
  have p : 0 < (g:ℚ) := by exact_mod_cast hg
  have eq : (n+g*b)/(g*M)=y ↔ y ≤ (n+g*b)/(g*M) ∧ (n+g*b)/(g*M) < y+1 := by omega
  rw [eq,Int.le_ediv_iff_mul_le (mul_pos hg hm),Int.ediv_lt_iff_lt_mul (mul_pos hg hm),
    le_div_iff₀ p,div_lt_iff₀ p,← Int.cast_mul,← Int.cast_mul,Int.cast_le,Int.cast_lt]
  constructor <;> rintro ⟨a,c⟩ <;> constructor <;> linarith only [a,c]

omit [Fintype I] in
/--
id: F4751
from: [I0682, I0683, F4737, F4749, F4750, E04823]
keywords: [common coefficients, integer grid, simultaneous words, paired linear system]

Index the rows by both input and output. The same integer
parameters are then used for every read on this grid.
-/
theorem mesh (X : I → V → ℤ) (b y : I → ℤ) (M : ℤ) (g : ℕ)
    (hg : 0 < g) (hm : 0 < M) :
    fits X b y M g ↔ grid (inputs X) (low b y M) (high b y M) g := by
  unfold fits grid inside
  refine exists_congr fun w => forall_congr' fun i => ?_
  rw [pullback _ _ _ _ _ (by exact_mod_cast hg) hm]
  simp only [dot,low,high,inputs,Int.cast_sum,Int.cast_mul,Int.cast_natCast,
    div_mul_eq_mul_div,← sum_div]
  simp only [mul_comm ((w _ : ℤ) : ℚ)]

/--
id: F4752
from: [I0682, I0683, F4734, F4737, F4751, E04823]
keywords: [shared affine phase, signed mass, dyadic integer inference, balanced obstruction]

For rows of common positive total, the balanced criterion gives
exact simultaneous signed quotients at some dyadic precision.
-/
theorem dyadic (X : I → V → ℤ) (b y : I → ℤ) (M : ℤ) (hm : 0 < M)
    (tot : ∀ i, ∑ v, X i v = M) :
    (∃ k : ℕ, fits X b y M (2^k)) ↔
      balanced (inputs X) (low b y M) (high b y M) := by
  have rise (i : I) : 0 < ∑ v, (1:ℚ)*inputs X i v := by
    simp only [one_mul,inputs,← Int.cast_sum,tot]
    exact_mod_cast hm
  rw [← CellMesh.dyadic _ _ _ (fun _ => 1) rise]
  exact exists_congr fun k => mesh _ _ _ _ _ (by positivity) hm

/--
id: F4753
from: [I0682, I0683, F4734, F4736, F4751, F4752, E04823]
keywords: [all denominators, common quotient, balanced certificate, positive total]

One arbitrary successful grid can be replaced by every sufficiently
fine integer grid with the fixed coarse terms unchanged.
-/
theorem uniform (X : I → V → ℤ) (b y : I → ℤ) (M : ℤ) (hm : 0 < M)
    (tot : ∀ i, ∑ v, X i v = M) :
    (∃ g : ℕ, 0 < g ∧ fits X b y M g) ↔
      ∃ N : ℕ, ∀ g : ℕ, N ≤ g → fits X b y M g := by
  constructor
  · rintro ⟨g,hg,fit⟩
    obtain ⟨w,ok⟩ := (mesh _ _ _ _ _ hg hm).mp fit
    have rise (i : I) : 0 < ∑ v, (1:ℚ)*inputs X i v := by
      simp only [one_mul,inputs,← Int.cast_sum,tot]
      exact_mod_cast hm
    obtain ⟨n,h⟩ := eventually _ _ _
      ((alternative _ _ _ (fun _ => 1) rise).mp ⟨_,ok⟩)
    exact ⟨n+1,fun m p => (mesh _ _ _ _ _ (by omega) hm).mpr (h m (by omega))⟩
  · rintro ⟨N,h⟩
    exact ⟨N+1,Nat.succ_pos N,h _ (Nat.le_succ N)⟩

end Akita.IntegerCells
