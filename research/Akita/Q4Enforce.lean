import Akita.Q4Clauses

/-! I0792. Interpret the extension-field row vector before using
the integer consequences of the short words. -/
namespace Akita.Q4Enforce
open Q4Field Q4Sheet Q4Choice Q4Direction Q4Clauses Finset
open scoped Q4Field
noncomputable section
variable (s : ℕ) (u : Fields) (m : Mode)

def expected : Fin 11 → Base :=
  ![((∑ i, u.a i:ℤ):Base)-(e m:Base),
    (u.j:Base)-((Q4Band.first u.a+u.gap:ℤ):Base),
    (u.d:Base)-((e m*Q4Digits.B+idx u m*Q4Choice.step u m:ℤ):Base),
    (((idx u m-2*u.q)*(idx u m-2*u.q-1):ℤ):Base),
    (u.inv:Base)*(beta u m:Base)-1,
    ((u.d*u.h+u.y:ℤ):Base)-((e m*(PrivateBand.E/PrivateBand.M):ℤ):Base),
    ((u.d*u.l:ℤ):Base)-((PrivateBand.M*u.y+u.r:ℤ):Base),
    ((cut u m*u.h'+u.y':ℤ):Base)-((e m*(PrivateBand.E/PrivateBand.M):ℤ):Base),
    ((PrivateBand.M*u.y':ℤ):Base)-((cut u m*u.l'+u.r'+e m:ℤ):Base),
    ((u.v+u.w:ℤ):Base)-((Q4Choice.step u m*(Q4Choice.size u m s+e m*radius s)+
      lower u-upper u:ℤ):Base),
    (1-(e m:Base))*((u.j+u.q+u.slack+u.v+u.w+u.h+u.l+u.h'+u.l':ℤ):Base)]

/--
id: F6128
from: [I0792, F6124, F6125, F5917]
keywords: [field transfer, eleven equations, exact constant, overlapping cuts]

Each scalar after the 13 bit tests is the embedding of its
corresponding base discrepancy, before drawing the 24 weights.
-/
theorem equations :
    tests (pack s u m)=inc ∘ expected s u m := by
  obtain ⟨a,_,b⟩ := selectors s u m
  obtain ⟨h,c,g,d,n,j,l⟩ := clauses s u m
  unfold tests
  simp only [a,b,h,c,g,d,n,j,l]
  funext i
  fin_cases i <;>
    norm_num [pack,expected,Z,beta,eps,Q4Digits.B,PrivateBand.M,map_ofNat] <;> ring

/--
id: F6129
from: [I0792, F6127, F6128, F5917, F6118]
keywords: [all row obligations, conditional masking, base residual, cubic checks]

Only after obtaining the fixed 24 entries may the scale be
interpreted as an interior point or as a public fallback.
-/
theorem enforce (v : ∀ i, vec (pack s u m) i=0) (a : Short u) :
    Tests u m s a := by
  have h (i : Fin 11) : expected s u m i=0 := by
    apply Q4Field.constants.1
    rw [map_zero,← Function.comp_apply (f:=inc) (g:=expected s u m),← equations]
    exact endTests _ v i
  refine ⟨⟨sub_eq_zero.mp (h 0),sub_eq_zero.mp (h 1),sub_eq_zero.mp (h 2),h 3⟩,
    sub_eq_zero.mp (h 4),sub_eq_zero.mp (h 5),sub_eq_zero.mp (h 6),
    sub_eq_zero.mp (h 7),sub_eq_zero.mp (h 8),sub_eq_zero.mp (h 9),?_⟩
  intro b
  have p : (1-(e m:Base))*((u.j+u.q+u.slack+u.v+u.w+u.h+u.l+u.h'+u.l':ℤ):Base)=0 :=
    h 10
  rwa [b,Int.cast_zero,sub_zero,one_mul] at p

def localTests {k : ℕ} (a : Q4State.Candidate k) (d : Q4Bank.Plan) (r : Place) :=
  vec (pack r.1.val (Q4Bank.fields a r) (d r))

/--
id: F6130
from: [I0792, F6129, F6122]
keywords: [all stages, guards, scalar transfer, physical inputs]

The row tests can be fixed independently of the folded state or
of the virtual range conclusions.
-/
theorem checks {k : ℕ} (a : Q4State.Candidate k) (d : Q4Bank.Plan)
    (h : ∀ r i, localTests a d r i=0) : Q4Bank.checks a d :=
  fun r => enforce _ _ _ (h r)

end
end Akita.Q4Enforce
