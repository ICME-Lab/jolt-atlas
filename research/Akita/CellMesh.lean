import Akita.CellBalance
import Mathlib.Data.Rat.Floor

/-! I0682. Integer choices at arbitrary fine denominators.
The coefficients of the reads can be signed. -/
namespace Akita.CellMesh
open Finset CellBalance

variable {I V : Type} [Fintype I] [Fintype V]

def grid (A : I → V → ℚ) (L U : I → ℚ) (n : ℕ) :=
  ∃ w : V → ℤ, inside A L U (fun v => (w v : ℚ)/n)

/--
id: F4735
from: [I0682, F4733, E04748, E04815]
keywords: [signed rounding, dyadic approximation, L1 bound, negative coefficient]

Rounding all scaled parameters upward changes a scaled linear
read by at most its absolute coefficient sum.
-/
theorem perturb (a z : V → ℚ) (n : ℕ) :
    |(∑ v, (⌈(n:ℚ)*z v⌉ : ℚ)*a v) - n*(∑ v, z v*a v)| ≤ ∑ v, |a v| := by
  rw [mul_sum,← sum_sub_distrib]
  refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i _ => ?_)
  have h : |(⌈(n:ℚ)*z i⌉ : ℚ) - n*z i| ≤ 1 := by
    rw [abs_le]
    constructor <;> linarith only [Int.le_ceil ((n:ℚ)*z i),Int.ceil_lt_add_one ((n:ℚ)*z i)]
  rw [← mul_assoc,← sub_mul,abs_mul]
  simpa only [one_mul] using mul_le_mul_of_nonneg_right h (abs_nonneg (a i))

/--
id: F4736
from: [I0682, F4732, F4735, E04812, E04815]
keywords: [uniform threshold, every denominator, common rounding, positive margin]

A single balanced family works on every sufficiently fine grid.
No monotonicity claim is needed at the coarser denominators.
-/
theorem eventually (A : I → V → ℚ) (L U : I → ℚ) (h : balanced A L U) :
    ∃ N : ℕ, ∀ n : ℕ, N ≤ n → grid A L U n := by
  obtain ⟨z,ok⟩ := (interior A L U).mpr h
  let y (i : I) := ∑ v, z v*A i v
  let margin (i : I) := min (y i-L i) (U i-y i)
  let K (i : I) := ⌈(∑ v, |A i v|)/margin i⌉₊
  refine ⟨univ.sup K+1,fun n hn => ⟨fun v => ⌈(n:ℚ)*z v⌉,fun i => ?_⟩⟩
  have hk : K i < n := lt_of_le_of_lt (Finset.le_sup (f:=K) (mem_univ i)) (by omega)
  have mp : 0 < margin i := lt_min (sub_pos.mpr (ok i).1) (sub_pos.mpr (ok i).2)
  have rad : (∑ v, |A i v|) < (n:ℚ)*margin i := by
    apply (div_lt_iff₀ mp).mp
    exact (Nat.le_ceil _).trans_lt (show (K i:ℚ) < n by exact_mod_cast hk)
  have lo := rad.trans_le (mul_le_mul_of_nonneg_left (min_le_left _ _) (Nat.cast_nonneg n))
  have hi := rad.trans_le (mul_le_mul_of_nonneg_left (min_le_right _ _) (Nat.cast_nonneg n))
  have pos : 0 < (n:ℚ) := by exact_mod_cast (show 0 < n by omega)
  have eq := abs_le.mp (perturb (A i) z n)
  simp_rw [div_mul_eq_mul_div,← sum_div]
  rw [le_div_iff₀ pos,div_lt_iff₀ pos]
  unfold y at lo hi
  constructor <;> linarith only [eq.1,eq.2,lo,hi]

/--
id: F4737
from: [I0658, I0669, I0682, F4734, F4736, E04812, E04815]
keywords: [dyadic solution, uniform grid, strict feasibility, half-open interval, all precisions]

With a common increasing direction, existence on a dyadic grid
is equivalent to the absence of a balanced obstruction.
-/
theorem dyadic (A : I → V → ℚ) (L U : I → ℚ) (dir : V → ℚ)
    (rise : ∀ i, 0 < ∑ v, dir v*A i v) :
    (∃ k : ℕ, grid A L U (2^k)) ↔ balanced A L U := by
  constructor
  · rintro ⟨k,w,ok⟩
    exact (alternative _ _ _ _ rise).mp ⟨_,ok⟩
  · intro h
    obtain ⟨N,test⟩ := eventually _ _ _ h
    exact ⟨N,test _ (Nat.lt_two_pow_self (n:=N)).le⟩

/--
id: F4738
from: [I0682, F4734, F4736, F4737, E04815]
keywords: [uniform denominator, arbitrary table, dyadic cofinality, shared correction]

Even one successful positive denominator implies a solution on
all sufficiently fine grids, including powers of two.
-/
theorem cofinal (A : I → V → ℚ) (L U : I → ℚ) (dir : V → ℚ)
    (rise : ∀ i, 0 < ∑ v, dir v*A i v) :
    (∃ n : ℕ, 0 < n ∧ grid A L U n) ↔
      ∃ N : ℕ, ∀ n : ℕ, N ≤ n → grid A L U n := by
  constructor
  · rintro ⟨_,_,w,h⟩
    exact eventually _ _ _ ((alternative _ _ _ _ rise).mp ⟨_,h⟩)
  · rintro ⟨N,h⟩
    exact ⟨N+1,Nat.succ_pos N,h _ (Nat.le_succ N)⟩

end Akita.CellMesh
