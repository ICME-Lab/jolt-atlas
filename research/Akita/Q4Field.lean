import Akita.Carrier
import Akita.RoundTie
import Akita.ShiftWork
import Mathlib.Algebra.QuadraticAlgebra.Basic
import Mathlib.NumberTheory.LegendreSymbol.QuadraticReciprocity

/-! I0785. Abstract field and marker of the registered fp64 preset. -/
namespace Akita.Q4Field
open RoundTie (P)
noncomputable section

abbrev Base := ZMod P
scoped instance prime : Fact (Nat.Prime P) := ⟨Carrier.prime64⟩

/--
id: F5915
from: [I0785, E05543, F0049]
keywords: [Solinas, nonsquare two, quadratic extension, characteristic, fp64]

The irreducibility premise for the locked quadratic algebra.
-/
theorem nonsquare (x : Base) : x^2 ≠ 2+0*x := by
  intro e
  have sq : IsSquare (2 : Base) := ⟨x,by simpa [pow_two] using e.symm⟩
  rw [ZMod.exists_sq_eq_two_iff (by decide : P≠2)] at sq
  exact (by decide : ¬ (P%8=1 ∨ P%8=7)) sq

scoped instance nr : Fact (∀ x : Base, x^2≠2+0*x) := ⟨nonsquare⟩
abbrev E := QuadraticAlgebra Base 2 0
scoped instance finiteE : Fintype E :=
  Classical.choice ⟨Fintype.ofEquiv (Base × Base) (QuadraticAlgebra.equivProd 2 0).symm⟩
def inc : Base →+* E := algebraMap Base E
def mark : E := ⟨0,1⟩

/--
id: F5916
from: [I0785, F5915, E05543]
keywords: [quadratic algebra, field order, canonical pair, cardinality]

The extension has exactly p squared elements. The success denominator
is not the number of 128-bit strings.
-/
theorem size : Fintype.card E=ShiftWork.order := by
  rw [Fintype.card_congr (QuadraticAlgebra.equivProd (R:=Base) 2 0),Fintype.card_prod,
    ZMod.card]
  decide

/--
id: F5917
from: [I0785, F5915]
keywords: [base field, injective embedding, characteristic, integer transfer]

The field recovers the original residues from constants, including
counts and scalar zero tests cast into the extension.
-/
theorem constants : Function.Injective inc ∧ CharP E P := by
  have inj : Function.Injective inc := fun _ _ h => congrArg QuadraticAlgebra.re h
  refine ⟨inj,⟨fun n => ?_⟩⟩
  rw [← map_natCast inc,← map_zero inc,inj.eq_iff,CharP.cast_eq_zero_iff Base P]

scoped instance charE : CharP E P := constants.2

/--
id: F5918
from: [I0785, F5915, F5917, E05543]
keywords: [quadratic extension, multiplication, limb order, marker, inverse]

Canonical multiplication and the generator rule used by the reader.
All nonzero pairs have two-sided inverses.
-/
theorem arithmetic (a b c d : Base) :
    (⟨a,b⟩:E)*⟨c,d⟩=⟨a*c+2*b*d,a*d+b*c⟩ ∧ mark*mark=2 ∧
      ∀ x : E, x≠0 → x⁻¹*x=1 ∧ x*x⁻¹=1 := by
  refine ⟨?_,?_,fun x h => ⟨inv_mul_cancel₀ h,mul_inv_cancel₀ h⟩⟩
  · ext <;> simp [QuadraticAlgebra.mk_mul_mk,mul_comm,mul_left_comm]
  · change mark*mark=(⟨2,0⟩:E)
    ext <;> simp [mark,QuadraticAlgebra.mk_mul_mk]

def code (b : Bool) (x : Base) := inc x + if b then mark else 0

/--
id: F5919
from: [I0785, F4311, F5917]
keywords: [typed alphabet, imaginary component, equality, base residue]

Both the type bit and the base residue are recoverable on arbitrary
field residues. No integer size bound is used for separation.
-/
theorem separate {b c : Bool} {x y : Base} :
    code b x=code c y ↔ b=c ∧ x=y := by
  cases b <;> cases c <;>
    simp [code,mark,inc,QuadraticAlgebra.ext_iff]

end
end Akita.Q4Field
