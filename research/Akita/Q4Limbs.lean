import Akita.Q4High

/-! I0795. Reconstructing the signed eight-limb histogram. -/
namespace Akita.Q4Limbs
open Q4Field Q4High Q4Column Q4Histogram RowCheck Suffix EntryPrices Finset
open scoped Q4Field
noncomputable section

abbrev Digit := Fin 8
def index (j : Block) (i : Digit) := Q4Scatter.bits 8 (8*j.val+i.val)
def limb (a b c d : E) :=
  65536*(65536*(65536*(d+32768)+c+32768)+b+32768)+a+32768
def decode (u : Digit → E) := limb (u 0) (u 1) (u 2) (u 3)+mark*limb (u 4) (u 5) (u 6) (u 7)
def alpha (q : Hist) (j : Block) := -decode (fun i => q.values (index j i))
def raw (q : Hist) (j : Block) (x : Row 18) (i : Digit) := inc (q.src (index j i) x)
def lines (e : Layout) (q : Hist) : Lines := fun l =>
  decode (raw q (e.symm l).1 (e.symm l).2)

/--
id: F6224
from: [I0795, F6050, F6161]
keywords: [histogram, contiguous group, 32 blocks, eight limbs, all query indices]

The block-major, limb-minor order visits all 256 inputs.
-/
theorem addresses : Function.Bijective (fun u : Block × Digit => index u.1 u.2) := by
  apply (Fintype.bijective_iff_injective_and_card _).mpr
  constructor
  · intro u v h
    have t := Q4Scatter.distinguish (n:=8) (8*u.1.val+u.2.val) (8*v.1.val+v.2.val)
      (by norm_num; omega) (by norm_num; omega) (congrFun h)
    exact Prod.ext (Fin.ext (by omega)) (Fin.ext (by omega))
  simp [Block,Digit,Row]

/--
id: F6225
from: [I0795, F0114, F6220, F5960]
keywords: [affine limb reconstruction, signed representation, bias, arbitrary point]

The reconstruction of both components commutes with low-point
projection, even on arbitrary field coefficients and before any
assertion about the represented histogram.
-/
theorem projection {n} (x : V E n) (v : Row n → Digit → E) :
    project (fun i => decode (v i)) x=decode (fun j => project (fun i => v i j) x) := by
  have bias : (∑ i, (32768:E)*eqWeight x i)=32768 :=
    (neg_add_eq_zero.mp (cancellation 32768 x)).symm
  simp only [project,decode,limb,add_mul,mul_assoc,sum_add_distrib,← mul_sum]
  rw [← mul_sum] at bias
  simp only [bias]

/--
id: F6226
from: [I0795, F6223, F6224, F6225]
keywords: [histogram projection, physical reads, column signs, same candidate]

The alpha used in column.rs is the negative of the read on
the very same histogram used by the guarded rational kernel.
-/
theorem readout (e : Layout) (q : Hist) (u : q.values=trueLow q) (j : Block) :
    alpha q j= -read e (lines e q) q.low j := by
  simp only [alpha,u,trueLow,Q4Column.read,lines,Equiv.symm_apply_apply]
  rw [projection]
  rfl

/--
id: F6227
from: [I0795, F6226, F5960]
keywords: [label sum, kernel terminal, linear form, negative alpha]

The column claim is the difference between the label term and
the transmitted goal. This also holds at a zero all-ones corner.
-/
theorem claim (e : Layout) (q : Hist) (u : q.values=trueLow q)
    (v : Block → E) (g : E) :
    -g-(∑ j, v j*alpha q j)=(∑ j, read e (lines e q) q.low j*v j)-g := by
  simp only [readout e q u,mul_neg,sum_neg_distrib,sub_neg_eq_add]
  rw [add_comm,sub_eq_add_neg]
  exact congrArg (· + -g) (sum_congr rfl fun _ _ => mul_comm _ _)

end
end Akita.Q4Limbs
