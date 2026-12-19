import Akita.Q4Pairing

/-! I0792. Recover a row with only the three channel reads used
in the 47-slot formula, the bank and the sparse jump correction. -/
namespace Akita.Q4RowFold
open Q4Pairing Q4Bank Q4Sheet Q4Raw Q4Prefix Q4Field Q4Choice Finset
open Q4State (Candidate)
open scoped Q4Field
noncomputable section
variable {k : ℕ} (a : Candidate k) (d : Plan) (r : Prices) (c : Seed)
  (p : Probe) (rho eta : E) (u : Place)

def terms : Q4Stage.Terms where
  data := Q4Clauses.pack u.1.val (fields a u) (d u)
  ch := ∑ i, p.coord i*(H a u i:E)
  lh := ∑ i, high r u i*(H a u i:E)
  lc := ∑ i, high r u i*(lo a.x u i:E)
  out := out (d u)
  half := (out (d u)/2:ℤ)
  ta := r.time u.2*alpha (d u)
  tr := r.time u.2
  sc := r.time u.2*∑ i, high r u i
  dc := rho*axis p u*r.time u.2*∑ i, p.coord i*high r u i
  add := r.time u.2*∑ i, r.below u.1 i
  b := b c u
  axis := axis p u

def extra :=
  b c u*((postedC (d u):E)+z c*postedN (d u))+g c u*postedJ (d u)+
  r.time u.2*(∑ i, r.below u.1 i)*((Q4Choice.extra (d u):E)-1048576)+
  ∑ i, pay a d r c p u i rho

def err := b c u*(Q4Prior.cross a d u+z c*Q4Prior.norm a d u)+
    g c u*Q4Prior.jumpDiff a d u

/--
id: F6157
from: [I0792, F6124, F6125, F6126, F6144, F6155]
keywords: [row polynomial, deferred terms, active row, implicit denominator, sparse jump]

The first part of the row sum uses all claims, the full selected
limit and both corrections. Expand only the coefficients read
at this row. No restriction on the 29 packed fields is needed.
-/
theorem expand :
    Q4Stage.rest (terms a d r c p rho u) (z c) rho eta+extra a d r c p rho u=
      b c u*(inc (claimC (fields a u) (d u) u.1.val)+
        z c*inc (claimN (fields a u) (d u) u.1.val))+
      g c u*postedJ (d u)+
      ∑ i, (share a d r c p u i rho eta+pay a d r c p u i rho) := by
  have split (i) : share a d r c p u i rho eta=
      (r.time u.2*((limit (fields a u) (d u):E)-1048576))*r.below u.1 i+
      ((fields a u).inv:E)*
       ((r.time u.2*z c)*(high r u i*H a u i)+
        (r.time u.2*alpha (d u))*(high r u i*lo a.x u i)-
        (r.time u.2*inc (floor (fields a u) (d u)))*high r u i-
        (rho*axis p u*r.time u.2)*(p.coord i*high r u i))-
      (axis p u*(rho*b c u+eta*((D (fields a u) (d u):E)-z c)))*(p.coord i*H a u i) := by
    rw [share,w,Q4Pairing.read]
    ring
  have q := (Q4Clauses.adjusted u.1.val (fields a u) (d u))
  simp only [Q4Stage.rest,terms,q.1,q.2,(Q4Clauses.clauses _ _ _).2.2.2.2.1,
    (Q4Clauses.selectors _ _ _).2.1]
  simp only [Q4Clauses.pack,extra,split,D,limit,claimC,claimN,
    map_add,map_intCast,Int.cast_add,sum_add_distrib,sum_sub_distrib,← mul_sum]
  ring

/--
id: F6158
from: [I0792, F6155, F6156, F6157]
keywords: [row contraction, common point, both terminal factors, three discrepancies]

The first and second terminal values have distinct downstream
checks. The true high words and the selected claim errors remain.
-/
theorem row :
    Q4Stage.rest (terms a d r c p rho u) (z c) rho eta+extra a d r c p rho u=
      (∑ i, left a d c u i*right a d r c u i)-(∑ i, fee a d r u i)+err a d c u-
      rho*(∑ i, Q4Pairing.read p u i*right a d r c u i)-
      eta*(∑ i, correction a d c p u i) := by
  obtain ⟨h,e,j⟩ := sums a d u
  rw [expand]
  simp only [Q4Pairing.cell,sum_sub_distrib,← mul_sum,sum_add_distrib,h,e,j,err,
    Q4Prior.cross,Q4Prior.norm,Q4Prior.jumpDiff,map_sub,map_intCast]
  ring

/--
id: F6159
from: [I0792, F6130, F6149, F6157]
keywords: [active terms, all identities, local conditions]

Use exactly the packed fields in the expansion when recovering
the header checks.
-/
theorem headers (f : ∀ u i, Q4Clauses.vec (terms a d r c p rho u).data i=0) :
    checks a d := Q4Enforce.checks _ _ f

end
end Akita.Q4RowFold
