import Akita.TernaryCell
import Akita.RatioBracket

/-! I0705. Integer normalization at the ceiling of the rational optimum. -/
namespace Akita.TernaryRow
open TernaryCell RatioDirection RatioBracket
variable {I : Type} [Fintype I]

def current (s : I → ℤ) := fun i => now (s i)
def prior (s : I → ℤ) := fun i => prev (s i)
def cells (x s u : I → ℤ) (d c r : ℤ) := ∀ i, cell (x i) (s i) (u i) d c r
def accepts (x s u : I → ℤ) (R a d c r : ℤ) :=
  cells x s u d c r ∧ score x (current s) R d ≤ 0 ∧ 0 < score x (prior s) R a

omit [Fintype I] in
/--
id: F5139
from: [I0705, F5136, F5138, E04997]
keywords: [row decoding, virtual low, nearest signed vector]

Only the current direction has to be nearest for the reader.
-/
theorem direction (x s u : I → ℤ) (d c r : ℤ) (hd : 0<d)
    (ok : plan d c r) (row : cells x s u d c r) :
    code x d 1=current s := by
  funext i
  simp only [code,one_mul,current]
  exact (rounding _ _ _ _ _ hd ok).mpr ⟨u i,(row i).2⟩

/--
id: F5140
from: [I0521, I0705, F5125, F5126, F5134, F5139, E04994, E05012]
keywords: [existential predecessor, extra corner, integer soundness, nearest upper]

There is no lower rounding check, even on an exceptional address.
-/
theorem decode (x s u : I → ℤ) (R a d c r : ℤ) (hd : 0<d)
    (ok : plan d c r) (acc : accepts x s u R a d c r) :
    test x (current s) (prior s) R a d :=
  ⟨direction _ _ _ _ _ _ hd ok acc.1,acc.2⟩

/--
id: F5141
from: [I0684, I0705, F5127, F5128, F5137, F5139, E04997, E05009, E05013]
keywords: [dense correction, integer completeness, shared quotient, signed row]

Every valid bracket admits a complete encoding with both directions nearest.
-/
theorem encode (x y : I → ℤ) (R a d p q c r : ℤ) (hr : 0<R) (ha : 0<a)
    (ad : a≤d) (fits : R≤10922) (gap : (d-a)*(2*R+1)≤2*a)
    (ok : plan d c r) (opt : cert x y R p q) (scale : a*q<p ∧ p≤d*q) :
    ∃ s u, accepts x s u R a d c r ∧ current s=code x d 1 ∧ prior s=code x a 1 := by
  have hd := ha.trans_le ad
  have t := (bracket _ _ _ _ _ _ _ hr ha hd opt).mpr scale
  have small := RatioBracket.bounded _ _ _ _ hr hd t.1 t.2.1
  have each (i : I) : ∃ s u, cell (x i) s u d c r ∧
      now s=code x d 1 i ∧ prev s=code x a 1 i := by
    have b := small i
    simp only [code,one_mul] at b ⊢
    exact witness _ _ _ _ _ _ ha ad b fits gap ok
  choose s u how using each
  have n : current s=code x d 1 := funext fun i => (how i).2.1
  have v : prior s=code x a 1 := funext fun i => (how i).2.2
  refine ⟨s,u,⟨fun i => (how i).1,?_⟩,n,v⟩
  rw [n,v]
  exact t.2

/--
id: F5142
from: [I0521, I0684, I0705, F5126, F5140, F5141, E05009, E05012]
keywords: [exact output, bracket, integer normalization, complete pair]

For any working plan and any admissible step, projection of
the witness relation gives exactly the intended output.
-/
theorem projection (x h y : I → ℤ) (R a d p q c r : ℤ) (hr : 0<R) (ha : 0<a)
    (ad : a≤d) (fits : R≤10922) (gap : (d-a)*(2*R+1)≤2*a)
    (ok : plan d c r) (opt : cert x y R p q) :
    (∃ s u, accepts x s u R a d c r ∧ current s=h) ↔
      (a*q<p ∧ p≤d*q) ∧ code x d 1=h := by
  constructor
  · rintro ⟨s,u,acc,rfl⟩
    have t := decode _ _ _ _ _ _ _ _ (ha.trans_le ad) ok acc
    exact ⟨sound _ _ _ _ _ _ _ _ _ hr (ha.trans_le ad) opt t,t.1⟩
  · rintro ⟨scale,rfl⟩
    obtain ⟨s,u,acc,eq,_⟩ := encode _ _ _ _ _ _ _ _ _ hr ha ad fits gap ok opt scale
    exact ⟨s,u,acc,eq⟩

/--
id: F5143
from: [I0684, I0695, I0703, I0705, F4763, F5113, F5142, E04997, E05013]
keywords: [unit grid, ceiling, two words, virtual low, normalized output]

Fix the public plan before the row or radius is known. Every nonzero
row and every supported radius admit exactly the output at the ceiling
of the rational optimum whenever that ceiling equals the chosen width.
-/
theorem unitGrid (d : ℤ) (lo : 109222≤d) (hi : d≤3340646626) :
    ∃ c r, 0≤c ∧ 0≤r ∧ plan d c r ∧ ∀ (x : I → ℤ) (R : ℤ),
      0<R → R≤10922 → (∃ i, x i≠0) →
      ∃ y p q, cert x y R p q ∧ ∀ h,
      (∃ s u, accepts x s u R (d-1) d c r ∧ current s=h) ↔
      ((d-1)*q<p ∧ p≤d*q) ∧ code x d 1=h := by
  obtain ⟨c,r,hc,hr,plan⟩ := LongerInterval.ternary.1 d lo hi
  refine ⟨c,r,hc,hr,plan,?_⟩
  intro x R pos fits nz
  obtain ⟨y,p,q,opt⟩ := RatioBox.existsCert x R pos nz
  exact ⟨y,p,q,opt,fun h => projection _ h _ _ _ _ _ _ _ _ pos (by omega) (by omega)
    fits (by rw [show d-(d-1)=1 by omega,one_mul]; omega) plan opt⟩

end Akita.TernaryRow
