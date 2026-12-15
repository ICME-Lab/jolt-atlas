import Akita.LowBitOperators
import Akita.ModelResponse
import Akita.PackedResponse

/-! I0265. Deterministic tests on a whole source block or on a shift orbit. -/
namespace Akita.ShortBlock
open Inner Finset

variable {I : Type*}
set_option exponentiation.threshold 512

def recovered (s : Finset I) (a w : I → ℤ) :=
  liftPair (dot s a w % p) (dot s a w % q)

/--
id: F1776
from: [I0265, F0576, F1733, E02196]
keywords: [two-limb convolution, source mass, CRT, centered residue]

The bound is sharp for a single magnitude-only product estimate. -/
theorem short (s : Finset I) (a w : I → ℤ)
    (ha : ∀ i ∈ s, |a i| ≤ 2^31) (hw : (∑ i ∈ s, |w i|) ≤ 268404737) :
    recovered s a w = dot s a w ∧
    ((268404737:ℤ)+1)*2^31 > 576394784491376640 := by
  have e : dot s a w = dot s w a := sum_congr rfl fun _ _ => mul_comm _ _
  have h := LowBitOperators.mass s w a _ (2^31) hw (by decide) ha
  unfold recovered
  rw [e]
  exact ⟨liftExact _ (h.trans (by decide)), by decide⟩

/--
id: F1777
from: [I0265, F1571, F1573, F1776]
keywords: [balanced limbs, Akita, exact image, source-dependent split]

Both signed limbs of a centered public matrix row recover the original
dot product before reducing it to the Akita field. -/
theorem recover (s : Finset I) (x w : I → ℤ)
    (hx : ∀ i ∈ s, |x i| ≤ 2^63 - 30)
    (hw : (∑ i ∈ s, |w i|) ≤ 268404737) :
    let hi := fun i => (x i + 2^31) / 2^32
    let lo := fun i => x i - hi i * 2^32
    recovered s lo w + recovered s hi w * 2^32 = dot s x w := by
  intro hi lo
  have h (i) (h : i ∈ s) := ModelResponse.split _ (hx i h)
  have l : ∀ i ∈ s, |lo i| ≤ 2^31 := by
    intro i hi'
    exact abs_le.mpr ⟨(h i hi').2.1, (h i hi').2.2.1.le⟩
  rw [(short s lo w l hw).1, (short s hi w (fun i hi' => (h i hi').1) hw).1]
  exact (ModelResponse.merge s x lo hi w (fun i hi' => (h i hi').2.2.2)).symm

/--
id: F1778
from: [I0265, I0114, F0387, F1733]
keywords: [short Fold, packed lanes, response, signed partial sum]

Every prefix of a block with 31 unit shifts has the stated two
capacities if the selected coefficients have widths at most 3 or 11. -/
theorem lanes (s : Finset I) (c x y : I → ℤ) (hc : (∑ i ∈ s, |c i|) ≤ 31)
    (hx : ∀ i ∈ s, -4 ≤ x i ∧ x i ≤ 3)
    (hy : ∀ i ∈ s, -1024 ≤ y i ∧ y i ≤ 1023) :
    |dot s c x| ≤ 124 ∧ |dot s c y| ≤ 31744 := by
  refine ⟨PackedResponse.perBlock s x c hx 31 hc, ?_⟩
  apply LowBitOperators.mass s c y 31 1024 hc (by decide)
  intro i hi
  exact abs_le.mpr ⟨(hy i hi).1,(hy i hi).2.trans (by decide)⟩

def extract (b a : ℤ) := (a + b/2)%b - b/2

/--
id: F1779
from: [I0265, I0114, F1778]
keywords: [signed packing, four bytes, negacyclic shift, extraction]

Negative lower lanes must be subtracted before extracting higher lanes.
The packed partial sums fit signed 32-bit arithmetic. -/
theorem packs (x y z w a b : ℤ)
    (hx : |x| ≤ 124) (hy : |y| ≤ 124) (hz : |z| ≤ 124) (hw : |w| ≤ 124)
    (ha : |a| ≤ 31744) (hb : |b| ≤ 31744) :
    let d := x + 256*(y + 256*(z + 256*w))
    let e := a + 65536*b
    |d| < 2^31 ∧ |e| < 2^31 ∧
    extract 256 d = x ∧ (d - x)/256 = y + 256*(z + 256*w) ∧
    extract 65536 e = a ∧ (e - a)/65536 = b := by
  simp only [abs_le] at *
  dsimp [extract]
  rw [abs_lt,abs_lt]
  omega

end Akita.ShortBlock
