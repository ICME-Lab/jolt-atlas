import Akita.MarkedMaximum
import Akita.Readback

/-! I0277. A row offset from the diagonal and two private
weight columns in the original Q10 packed reduction. -/
namespace Akita.MarkedRead
open Finset Readback
noncomputable section
variable {m : ℕ} {F D : Type*} [Field F] [Fintype D]

def readPairs (a b d : Pos m → F) (f : Pos m → Pos m → F) :=
  ∑ x : Slot m, packed a b d x * f (decode x).val.1 (decode x).val.2

/--
id: F1873
from: [I0277, F0690, F0691, E02264]
keywords: [causal read, maximum offset, row mass, paired projection]

A term depending only on the row has the old mass coefficient.
The high diagonal contributes to this mass. -/
theorem rows (a b d u : Pos m → F) :
    readPairs a b d (fun i _ => u i) =
      ∑ i, mass (low a) (high a) (high d) b i * u i := by
  unfold readPairs
  rw [allSlots a b d (fun i _ => u i)]
  exact sum_congr rfl fun i _ => by rw [← sum_mul,rowMass]

/--
id: F1874
from: [I0277, F0690, F0694, E02264]
keywords: [value projection, marked maximum, transposed scans]

Use the original transpose without a swap or an omitted value. -/
theorem values (a b d w : Pos m → F) (v : D → F) (y : Pos m → D → F) :
    readPairs a b d (fun i j => w i * dot v (y j)) =
      ∑ j, pull (low a) (high a) (high d) b w j * dot v (y j) := by
  unfold readPairs
  rw [allSlots a b d (fun i j => w i * dot v (y j)),← valueRead]
  refine sum_congr rfl fun i _ => sum_congr rfl fun j _ => ?_
  ring

/--
id: F1875
from: [I0277, F0696, F1871, E02264]
keywords: [bilinear score, diagonal baseline, row multiplier, query scaling]

Put the known row multiplier inside the multilinear extension
of the query. The reference map is the identity in both halves. -/
theorem scores (a b d u : Pos m → F) (q k : Pos m → D → F) :
    readPairs a b d (fun i j => u i * (dot (q i) (k i) - dot (q i) (k j))) =
      ∑ i, ∑ c, u i * q i c * centered (low a) (high a) (high d) b id k i c := by
  rw [← gapRead a b d id (fun i c => u i * q i c) k]
  unfold readPairs
  refine sum_congr rfl fun x _ => ?_
  simp only [dot,mul_sub,mul_sum,mul_assoc,id_eq]

/--
id: F1876
from: [I0277, F0695, F1875, E02264]
keywords: [sumcheck endpoint, identity scatter, suffix scan, key read]

The endpoint on centered keys reduces to a linear form with
two suffixes and a diagonal weight, even when heads share K. -/
theorem terminal (a b d u : Pos m → F) (v : D → F) (k : Pos m → D → F) :
    (∑ i, ∑ c, u i * v c * centered (low a) (high a) (high d) b id k i c) =
    ∑ j, (u j * mass (low a) (high a) (high d) b j -
      pull (low a) (high a) (high d) b u j) * dot v (k j) := by
  rw [keyRead]
  simp [scatter]

/--
id: F1877
from: [I0277, F1871, F1873, F1874, F1875, E02262]
keywords: [combined endpoint, score difference, value transpose, row offset]

An arbitrary per-row linear combination of gap, value and constant
needs a single remaining product of two trace-dependent factors. -/
theorem total (a b d u w h off : Pos m → F) (v : D → F) (q k y : Pos m → D → F) :
    readPairs a b d (fun i j =>
      u i * (off i + dot (q i) (k i) - dot (q i) (k j)) + w i * dot v (y j) + h i) =
      (∑ i, mass (low a) (high a) (high d) b i * (u i * off i + h i)) +
      (∑ j, pull (low a) (high a) (high d) b w j * dot v (y j)) +
      ∑ i, ∑ c, u i * q i c * centered (low a) (high a) (high d) b id k i c := by
  rw [← rows a b d (fun i => u i * off i + h i), ← values, ← scores a b d u q k]
  unfold readPairs
  rw [← sum_add_distrib,← sum_add_distrib]
  refine sum_congr rfl fun x _ => ?_
  ring

/--
id: F1878
from: [I0277, E02261, E02262]
keywords: [padded head, tail packing, quotient and remainder, diagonal injection]

A tail uses its own fixed head slice and the key range to
hold the low digits of the original head. This map is injective. -/
theorem tail {g t h : ℕ} (tpos : 0 < t) (bound : g+(g+t-1)/t ≤ h)
    (i j : ℕ) (hi : i < g) :
    g ≤ g+i/t ∧ g+i/t < h ∧ i%t < t ∧
      ((g+i/t,i%t) = (g+j/t,j%t) → i = j) := by
  have le : i/t < (g+t-1)/t := by
    apply (Nat.lt_div_iff_mul_lt (by omega : 0 < t)).mpr
    have := Nat.div_mul_le_self i t
    omega
  refine ⟨Nat.le_add_right _ _,by omega,Nat.mod_lt i tpos,?_⟩
  intro e
  simp only [Prod.mk.injEq,Nat.add_right_inj] at e
  have v := Nat.mod_add_div i t
  rw [e.1,e.2] at v
  exact v.symm.trans (Nat.mod_add_div j t)

/--
id: F1879
from: [I0277, F1878, F1872, E02261]
keywords: [causal capacity, maximum limbs, trace plane, binary padding]

The short diagonal fits in both padded examples, including the
two shorter Q10 heights. The last line counts live signed slots. -/
theorem sizes :
    40+(40+1024-1)/1024 ≤ (64:ℕ) ∧ 448+(448+1024-1)/1024 ≤ (512:ℕ) ∧
    448+(448+256-1)/256 ≤ (512:ℕ) ∧ 448+(448+64-1)/64 ≤ (512:ℕ) ∧
    40*(1024*2+512) = (102400:ℕ) ∧ 102400 < (2:ℕ)^20 ∧
    448*(1024*2+512) = (1146880:ℕ) ∧ 448*1024*10 = (4587520:ℕ) := by decide

end
end Akita.MarkedRead
