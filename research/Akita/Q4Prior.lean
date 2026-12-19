import Akita.Q4RowProbe

/-! I0792. Use the actual public factors of the high-bank and
jump corrections before any bound on the hidden header. -/
namespace Akita.Q4Prior
open Q4Sheet Q4Bank Q4Field Q4Choice Q4Digits Q4Raw Finset
open Q4State (Candidate)
open Q4Local (improvement bank)
open scoped Q4Field
noncomputable section

def change (u : Fields) (m : Mode) (x : Channel → Base) (y : Row) :=
  improvement x y m-2*(u.d:Base)*∑ i, (jump m i:Base)*y i

variable {k : ℕ} (a : Candidate k) (d : Plan) (r : Place) (j : Channel)
def value :=
  virtual (fields a r) (d r) (X a r j) (H a r j) (lo a.x r j)-
    ((alpha (d r)*Q4Bank.ext a.x (d r) j:ℤ):Base)
def other := value a d r j+1048576-(limit (fields a r) (d r):Base)
def Placed (z : Q4Words.Source) := ∀ u i,
  z.word (loc u i)=value a d u i ∧ z.word (Q4Bank.guard u i)=other a d u i ∧
  (bank (d u) → z.word (partner (d u) i)=((hi a.x (d u) i+B-16:ℤ):Base))

def norm := inc (claimN (fields a r) (d r) r.1.val-(SquaredRadius.energy (H a r):Base))
def cross := inc (claimC (fields a r) (d r) r.1.val-
  Q4Direction.C (X a r) (H a r) (D (fields a r) (d r)))
def jumpDiff := inc ((postedJ (d r):Base)-change (fields a r) (d r) (X a r) (H a r))
def All := ∀ u, norm a d u=0 ∧ cross a d u=0 ∧ jumpDiff a d u=0

variable {u : Fields} {m : Mode} {s : ℕ} {h : Short u}

/--
id: F6150
from: [I0792, E05595, F6113, F6114]
keywords: [upper bank, public beta, high words, inverse, timing]

A wide public row forces the claimed inverse to be one. An ordinary
row does not use that coefficient on any high word.
-/
theorem high (t : Tests u m s h) (x : Raw) (i : Channel) :
    (u.inv:Base)*((alpha m*Q4Bank.ext x m i:ℤ):Base)=
    ((alpha m*Q4Bank.ext x m i:ℤ):Base) := by
  cases m with
  | none => simp [Q4Bank.ext]
  | some b =>
    by_cases l : b.p.k≤20
    · simp [Q4Bank.ext,not_lt.mpr l]
    have q := t.inverse
    rw [(fallback t).1.2.2.1,scale,if_neg l,Int.cast_one,mul_one] at q
    rw [q,one_mul]

/--
id: F6151
from: [I0792, E05595, F6113]
keywords: [predecessor, inactive scale, actual sparse correction, effective statistic]

The effective discrepancy is defined with the public divisor on
sparse jumps. It agrees with the intended statistic on checked rows.
-/
theorem actual (t : Tests u m s h) (x : Channel → Base) (y : Row) :
    change u m x y=improvement x y m := by
  cases m with
  | none => simp [change,jump]
  | some b =>
    have e := (fallback t).1.1
    simp only [D,out,add_eq_right] at e
    simp [change,e]

variable {a d} {z : Q4Words.Source}

/--
id: F6152
from: [I0792, F6150, F6111, F6121]
keywords: [virtual digit, bank, late agreement, range conclusion]

Use shortness at this step, after obtaining the full range test.
None of the sites of the early table require this premise to exist.
-/
theorem late (ln : Linked a.x z) (ok : Q4Words.valid z)
    (ly : Placed a d z) (t : checks a d) : agrees a d z := by
  intro u i
  have f := high (t u (packed ln ok u).1) a.x i
  have e : value a d u i=digit a d u i := by
    unfold value digit source virtual
    rw [← f,mul_add (alpha _),Int.cast_add]
    ring
  obtain ⟨g,h,p⟩ := ly u i
  exact ⟨g.trans e,by rw [h,other,second,e],p⟩

/--
id: F6153
from: [I0792, F5917, F6111, F6151, F6152, F6122]
keywords: [physical direction, three statistics, bank, before and after membership]

All three statistics may be projected before the proof of
membership, even though their interpretation uses the header.
-/
theorem directions (ln : Linked a.x z) (ok : Q4Words.valid z) (ly : Placed a d z)
    (ap : checkedPlan d) (t : checks a d) (g : All a d) : Q4Even.Rows a := by
  apply rows ln ok (late ln ok ly t) ap t
  intro u
  obtain ⟨n,c,p⟩ := g u
  have recov {x y : Base} (f : inc (x-y)=0) : y=x :=
    (sub_eq_zero.mp (Q4Field.constants.1 (f.trans (map_zero inc).symm))).symm
  rw [jumpDiff,actual (t u (packed ln ok u).1)] at p
  exact ⟨recov n,recov c,recov p⟩

end
end Akita.Q4Prior
