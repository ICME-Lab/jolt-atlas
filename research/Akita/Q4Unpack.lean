import Akita.Q4Charge

/-! I0806. Scalar transpose of the exact packing in rows.rs.
The 56 coefficients include the three unused physical words. -/
namespace Akita.Q4Unpack
open Q4Field Q4Sheet Q4Choice Q4Formula Q4Clauses Finset
open scoped Q4Field
noncomputable section

abbrev Digit := Fin 56
def tags (w : Words) : Digit → E :=
  ![w 0,w 1,w 2,w 3,w 4,w 5,w 6,w 7,w 8,w 9,w 10,w 11,w 12,w 13,w 14,w 15,
    w 16,w 16*65536,w 16*2^32,w 17,w 17*65536,w 17*2^32,w 17*2^48,
    w 18,w 18*1024,w 19,w 19*65536,w 19*2^32,w 19*2^44,
    w 20,w 20*65536,w 20*2^32,w 20*2^44,w 21,w 21*511,w 22,w 22*511,
    w 23,w 23*65536,w 23*2^20,w 24,w 24*65536,w 24*2^20,
    w 25,w 25*511,w 26,w 26*511,w 27,w 27*65536,w 27*2^20,
    w 28,w 28*65536,w 28*2^20,0,0,0]

def sheet (w : Words) (b : Bytes) := ∑ i, tags w i*(b i.val:E)
def tail (w : Words) (ch lh lc : E) := w 29*ch+w 30*lh+w 31*lc
def value (w v : Words) := ∑ i, w i*v i

set_option maxHeartbeats 1600000 in
set_option maxRecDepth 6000 in
/--
id: F6488
from: [I0806, F6110, F6124, F6133]
keywords: [transpose, 56 slots, 29 claims, linear packing, powers of two]

The physical tag vector is the transpose of the integer
packing. The last three claims are independent channel sums.
No magnitude constraint on the input words is required.
-/
theorem unpack (w : Words) (b : Bytes) (s : ℕ) (m : Mode) (ch lh lc : E) :
    value w (parts (pack s (read b) m) ch lh lc)=sheet w b+tail w ch lh lc := by
  have plan : parts (pack s (Q4Sheet.read b) m) ch lh lc=
    ![(b 0:E),(b 1:E),(b 2:E),(b 3:E),(b 4:E),
      (b 5:E),(b 6:E),(b 7:E),(b 8:E),(b 9:E),
      (b 10:E),(b 11:E),(b 12:E),(b 13:E),(b 14:E),
      (b 15:E),(triple b 16 (2^32):E),(quad b 19 (2^48):E),(pair b 23 1024:E),(quad b 25 (2^44):E),
      (quad b 29 (2^44):E),(pair b 33 511:E),(pair b 35 511:E),(triple b 37 (2^20):E),(triple b 40 (2^20):E),
      (pair b 43 511:E),(pair b 45 511:E),(triple b 47 (2^20):E),(triple b 50 (2^20):E),ch,lh,lc] := by
    funext i
    fin_cases i <;> rfl
  rw [plan]
  unfold value sheet
  simp only [Fin.sum_univ_succ,Fin.sum_univ_zero,add_zero]
  simp only [tags,Matrix.cons_val_zero,Matrix.cons_val_succ,Fin.val_zero,Fin.val_succ]
  simp only [tail,Q4Sheet.quad,Q4Sheet.triple,Q4Sheet.pair,Int.cast_mul,
    Int.cast_add,Int.cast_pow,Int.cast_ofNat]
  ring!

end
end Akita.Q4Unpack
