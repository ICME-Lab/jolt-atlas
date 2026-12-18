import Akita.ReadingClasses
import Akita.RegisteredQuadratic

/-! I0662. Preserve the original rounded result on a certified domain.
A changed bias is a different operation, treated separately at the end. -/
namespace Akita.QuotientCorrection
open RegisteredQuadratic

/--
id: F4529
from: [I0662, F4527, E04715]
keywords: [single carry, floor quotient, exact correction, signed offset]

A residual in a range of fewer than d steps contributes at most
one carry. The formula also covers negative totals.
-/
theorem correction (e h c d J w : ℤ) (hc : 0 < c) (hd : 0 < d)
    (word : J ≤ e/c ∧ e/c ≤ J+w) (small : w < d) :
    (e+c*h)/(c*d) = (J+h)/d + if d ≤ (J+h)%d+(e/c-J) then 1 else 0 := by
  let r := (J+h)%d
  have r0 : 0 ≤ r := Int.emod_nonneg _ hd.ne'
  have r1 : r < d := Int.emod_lt_of_pos _ hd
  have form : e/c+h = (r+(e/c-J))+d*((J+h)/d) := by
    dsimp [r]
    linarith only [Int.emod_add_mul_ediv (J+h) d]
  rw [ReadingClasses.coarse e h c d hc,form,Int.add_mul_ediv_left _ _ hd.ne',add_comm]
  change _ = _ + if d ≤ r+(e/c-J) then 1 else 0
  split
  · have first : 1 ≤ (r+(e/c-J))/d := (Int.le_ediv_iff_mul_le hd).mpr (by omega)
    have last : (r+(e/c-J))/d < 2 := (Int.ediv_lt_iff_lt_mul hd).mpr (by omega)
    omega
  · rw [Int.ediv_eq_zero_of_lt (by omega : 0 ≤ r+(e/c-J)) (by omega)]

/--
id: F4530
from: [I0662, F4529, E04715]
keywords: [exceptional residue, sparse correction, threshold test, exact decision]

Only the last w residues can require the comparison. In the
other cases neither e nor a remainder of e is needed by this read.
-/
theorem threshold (e h c d J w : ℤ) (hc : 0 < c) (hd : 0 < d)
    (word : J ≤ e/c ∧ e/c ≤ J+w) (small : w < d) :
    (e+c*h)/(c*d) = (J+h)/d +
      if d-w ≤ (J+h)%d ∧ (J+d-(J+h)%d)*c ≤ e then 1 else 0 := by
  rw [correction e h c d J w hc hd word small]
  have cut : J+d-(J+h)%d ≤ e/c ↔ (J+d-(J+h)%d)*c ≤ e := Int.le_ediv_iff_mul_le hc
  split_ifs <;> omega

/--
id: F4531
from: [I0662, F4529, E04715]
keywords: [sharp residue support, endpoint witness, necessary comparison, quotient dependence]

Whenever both endpoints are possible at the chosen h, every
residue in the stated set really does distinguish two outputs.
-/
theorem sharp (a b h c d J w : ℤ) (hc : 0 < c) (hd : 0 < d)
    (lo : a/c = J) (hi : b/c = J+w) (hw : 0 ≤ w) (small : w < d) :
    (a+c*h)/(c*d) ≠ (b+c*h)/(c*d) ↔ d-w ≤ (J+h)%d := by
  rw [correction a h c d J w hc hd (by omega) small,
    correction b h c d J w hc hd (by omega) small]
  have last := Int.emod_lt_of_pos (J+h) hd
  split_ifs <;> omega

abbrev Row := Fin 2 → ℤ
def W (p : Fin 2 × Fin 2) : ℤ := if p.1 = p.2 then 102 else 1
def z (x : Row) := value x W
def ok (x : Row) := |HeadCover.sq x-50| ≤ 1

/--
id: F4532
from: [I0662, F4519, E04709]
keywords: [normalized quadratic, trace bound, certified interval, two dimensions]

Use only the shell. It contains multiple input energies and does
not imply a single unrounded quadratic result.
-/
theorem interval (x : Row) (hx : ok x) : 4947 ≤ z x ∧ z x ≤ 5253 := by
  have T : trace W = 204 := by norm_num [trace,W,Fin.sum_univ_two]
  have U : HeadCover.sq W = 20810 := by
    norm_num [HeadCover.sq,Fintype.sum_prod_type,Fin.sum_univ_two,W]
  unfold ok at hx
  have near := abs_le.mp hx
  have v := shell x W 2 50 1 51 102 (by simp) (by decide) hx
    (by omega) (by decide) (by rw [T,U];decide)
  rw [T,abs_of_pos (by decide : (0:ℤ) < 204),abs_le] at v
  unfold z
  omega

/--
id: F4533
from: [I0662, F4528, F4532, E04710]
keywords: [dead contribution, exact integer rounding, smaller divisor, variable output]

The quadratic contribution is completely absent from the new
expression for this nonconstant output. The original bias is retained.
-/
theorem skip (x : Row) (h : ℤ) (hx : ok x) :
    (z x+768+512*h)/1536 = (11+h)/3 := by
  have k := interval x hx
  exact ReadingClasses.drop _ _ 512 3 5715 6021 11 (by decide) (by omega) (by decide) (by decide)

/--
id: F4534
from: [I0662, F4530, F4532, E04716]
keywords: [one residue, exact integer threshold, normalized row, power of two]

At the power-of-two divisor a comparison with 5120 suffices
on one residue class. No frequency assumption is used.
-/
theorem single (x : Row) (h : ℤ) (hx : ok x) :
    (z x+4096+512*h)/8192 =
      (17+h)/16 + if (17+h)%16 = 15 ∧ 5120 ≤ z x then 1 else 0 := by
  have a := interval x hx
  have k := threshold (z x+4096) h 512 16 17 1 (by decide) (by decide)
    (by omega) (by decide)
  change (z x+4096+512*h)/(512*16) = _
  rw [k]
  split_ifs <;> omega

/--
id: F4535
from: [I0662, E04716]
keywords: [attained exception, normalized counterexample, necessary comparison, carrier residue]

The comparison cannot be discarded on the whole domain. The
two inputs below produce different outputs at the same h.
-/
theorem necessary :
    ∃ x y : Row, ok x ∧ ok y ∧ z x = 4998 ∧ z y = 5150 ∧
      (z x+4096+512*14)/8192 ≠ (z y+4096+512*14)/8192 := by
  refine ⟨fun i => if i = 0 then 7 else 0,fun _ => 5,?_⟩
  norm_num [ok,z,HeadCover.sq,value,HeadCover.dot,W,FFNGram.pair,
    Fintype.sum_prod_type,Fin.sum_univ_two]

/--
id: F4536
from: [I0662, F4525, F4532, E04716]
keywords: [minimum bias shift, full interval, single coarse cell, fixed point]

The smallest absolute shift making both interval endpoints share
a coarse cell is 134. Attainability of every slot is not assumed.
-/
theorem bias :
    (4947+4096-134:ℤ)/512 = 17 ∧ (5253+4096-134:ℤ)/512 = 17 ∧
    ∀ b : ℤ, (4947+4096+b)/512 = (5253+4096+b)/512 → 134 ≤ |b| := by
  refine ⟨by decide,by decide,?_⟩
  intro b eq
  rw [abs_eq_max_neg]
  omega

/--
id: F4537
from: [I0662, F4528, F4532, F4534, F4536, E04716]
keywords: [local error, alternate bias, exact discrepancy, changed integer rule]

For the changed rule the comparison disappears. The second
equality gives the exact local deviation from the specified half bias.
-/
theorem changed (x : Row) (h : ℤ) (hx : ok x) :
    (z x+3962+512*h)/8192 = (17+h)/16 ∧
    (z x+4096+512*h)/8192 - (z x+3962+512*h)/8192 =
      if (17+h)%16 = 15 ∧ 5120 ≤ z x then 1 else 0 := by
  have k := interval x hx
  have exactWord : (z x+3962+512*h)/8192 = (17+h)/16 :=
    ReadingClasses.drop _ _ 512 16 (4947+4096-134) (5253+4096-134) 17
      (by decide) (by omega) bias.1 bias.2.1
  rw [exactWord,single x h hx]
  split_ifs <;> omega

end Akita.QuotientCorrection
