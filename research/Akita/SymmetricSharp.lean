import Akita.SymmetricSums

/-! I0694. A repeated two-coordinate pair attaining the symmetric
estimate has no rounding ties and no discrepancy in either moment. -/
namespace Akita.SymmetricSharp
open Finset CoarseMoment CoarseCells SymmetricSums
variable {I : Type} [Fintype I]

def two (I : Type) (a b : ℤ) (i : I × Bool) := if i.2 then b else a

def raw (h u l : I → ℤ) (B K : ℤ) (i : I) := 2*B*K*h i+B*u i+l i

def honest (h u l : I → ℤ) (A B K : ℤ) :=
  valid (raw h u l B K) h A (2*B*K) 1 ∧
  moment h u K A=0 ∧ (∀ i, |u i| ≤ K) ∧ (∀ i, |l i| < B) ∧
  (∀ i, |raw h u l B K i-2*B*K*h i| < B*K)

/--
id: F4871
from: [I0691, I0692, I0694, F3039, F4833, E04897]
keywords: [zero moment, zero low cross, exact scale, strict nearest integer]

A zero high moment and an orthogonal low word give the exact
scale with no correction. Strict cells exclude ties of either sign.
-/
theorem create (h u l : I → ℤ) (A B K : ℤ) (hb : 0 < B) (hk : 0 < K)
    (mt : moment h u K A=0) (dot : (∑ i, l i*h i)=0)
    (hi : ∀ i, |u i| ≤ K) (lo : ∀ i, |l i| < B) (ok : ∀ i, |B*u i+l i| < B*K) :
    honest h u l A B K := by
  have hp : 0 < 2*B*K := by positivity
  have eq := identity (raw h u l B K) h u l A (2*B*K) B K (fun _ => rfl)
  have strict (i : I) : |raw h u l B K i-2*B*K*h i| < B*K := by
    rw [raw,show 2*B*K*h i+B*u i+l i-2*B*K*h i=B*u i+l i by ring]
    exact ok i
  refine ⟨⟨hp,by decide,?_,?_⟩,mt,hi,lo,strict⟩
  · rw [mt,dot,sub_self] at eq
    linarith only [eq]
  · funext i
    rw [RatioDirection.code,one_mul,RadiusCrossing.nearest _ _ _ hp]
    obtain ⟨a,b⟩ := abs_lt.mp (strict i)
    constructor <;> linarith only [a,b]

/--
id: F4872
from: [I0684, I0694, F4871, E04894, E04897]
keywords: [constant direction, endpoint digits, honest normalized input, no tie]

The first row has constant direction and opposite endpoint
digits. Its ideal digits lie strictly within one step of them.
-/
theorem first (I : Type) [Fintype I] (b B K : ℤ) (hb : 1 < b)
    (stride : b+1 < B) (hk : 0 < K) :
    honest (two I b b) (two I K (-K)) (two I (-1) 1)
      (2*Fintype.card I*b^2) B K := by
  have bn : 0 < B := by omega
  apply create _ _ _ _ _ _ bn hk
  · simp [moment,RatioDirection.norm,Fintype.sum_prod_type,two]
    right
    ring
  · simp [Fintype.sum_prod_type,two]
  · rintro ⟨i,j⟩; cases j <;> simp [two,abs_of_pos hk]
  · rintro ⟨i,j⟩; cases j <;> simp [two] <;> omega
  · have pos := mul_pos bn hk
    rintro ⟨i,j⟩
    cases j <;> simp [two,abs_lt] <;> omega

/--
id: F4873
from: [I0684, I0694, F4871, E04894, E04897]
keywords: [neighboring directions, endpoint digits, orthogonal residual, no half tie]

The other row is one step away in every coordinate. Opposite
low adjustments restore the exact same scale as the first row.
-/
theorem second (I : Type) [Fintype I] (b B K : ℤ) (hb : 1 < b)
    (stride : b+1 < B) (hk : 0 < K) :
    honest (two I (b+1) (b-1)) (two I (-K) K) (two I (b-1) (-(b+1)))
      (2*Fintype.card I*b^2) B K := by
  have bn : 0 < B := by omega
  apply create _ _ _ _ _ _ bn hk
  · simp [moment,RatioDirection.norm,Fintype.sum_prod_type,two]
    ring
  · simp [Fintype.sum_prod_type,two]
    right
    ring
  · rintro ⟨i,j⟩; cases j <;> simp [two,abs_of_pos hk]
  · rintro ⟨i,j⟩; cases j <;> simp [two,abs_lt] <;> omega
  · have pos := mul_le_mul_of_nonneg_left (show 1 ≤ K by omega) bn.le
    rintro ⟨i,j⟩
    cases j <;> simp [two,abs_lt] <;> omega

/--
id: F4874
from: [I0694, F4869, F4872, F4873, E04894, E04897]
keywords: [sharp uniform bound, symmetric Gram, exact saturation, even dimension]

For t=0 and U=K the symmetric upper bound is attained at the
full subset, in every positive even dimension at RMS above one.
-/
theorem equality (I : Type) [Fintype I] (b K : ℤ) :
    entry univ (two I b b) (two I K (-K)) (two I (b+1) (b-1)) (two I (-K) K) K =
      2*K*(2*Fintype.card I*b^2)+Fintype.card (I × Bool)*K := by
  simp [entry,two,SymmetricPrice.pair,SymmetricPrice.v,Fintype.sum_prod_type]
  ring

end Akita.SymmetricSharp
