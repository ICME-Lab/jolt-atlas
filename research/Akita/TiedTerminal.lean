import Akita.ChunkedResidues
import Akita.Reciprocals
import Akita.Entry

/-! I0570 and I0571. These are fixed-table interactive tests.
The projection does not establish any cause for the supplied updates. -/
namespace Akita.TiedTerminal
open Finset RowCheck Suffix
variable {F I J T U : Type} {k l : ℕ} [Field F]

/--
id: F3843
from: [I0570, F3562, E04016]
keywords: [initial state, exact lift, update sum, signed embedding]

A shifted difference identifies the input without a wrap under the
explicit checked interval on the two unscaled integers.
-/
theorem lift (x d w r p : ℤ) (eq : x - d = 2^24 * r)
    (hw : |w| ≤ 2048) (hr : |r| ≤ 2048) (hp : 4096 < p)
    (ok : r ≡ w [ZMOD p]) : x = d + 2^24 * w := by
  have small : |w-r| < p :=
    lt_of_le_of_lt ((abs_sub _ _).trans (add_le_add hw hr)) hp
  have dz : w-r = 0 := by
    by_contra h
    have q := Int.le_of_dvd (abs_pos.mpr h) ((dvd_abs _ _).mpr (Int.modEq_iff_dvd.mp ok))
    omega
  rw [show r = w by omega] at eq
  omega

/--
id: F3844
from: [I0571, E04018]
keywords: [known row, vocabulary dot product, repeated token, error localization]

An erroneous locally evaluated edge forces a discrepancy at its
chosen live input position, regardless of the order of positions.
-/
theorem localError [Fintype J] (tok : T → U) (w : U → J → F)
    (r : T → J → F) (t : T) (u : U) (y : J → F) (v : F)
    (hit : tok t = u) (checked : v = ∑ j, r t j * y j)
    (bad : v ≠ ∑ j, w u j * y j) : ∃ j, r t j ≠ w (tok t) j := by
  by_contra! agree
  apply bad
  simpa only [agree,hit] using checked

variable [Fintype F] [DecidableEq F]
abbrev Point (F : Type) (k l : ℕ) := (Fin k → F) × (Fin l → F)
def read (d : Row k → Row l → F) (z : Point F k l) :=
  ∑ j, (∑ i, d i j * eqWeight z.1 i) * eqWeight z.2 j

/--
id: F3845
from: [I0570, F0534, F1063, E04018]
keywords: [multilinear extension, live rows, padding, time and channel, fixed discrepancy]

The padded time and channel projection loses at most k+l field units.
-/
theorem projected (d : Row k → Row l → F) (i : Row k) (j : Row l) (ne : d i j ≠ 0)
    (s : Finset (Point F k l)) (ok : ∀ z ∈ s, read d z = 0) :
    bound (Q F) (k+l) s := by
  let a := fun (p : Fin k → F) b => ∑ t, d t b * eqWeight p t
  let bad := univ.filter (fun p => a p j = 0)
  refine Suffix.join s bad _ _ _ ?_ ?_
  · exact ChunkedResidues.project (fun t => d t j) i ne bad fun _ h => (mem_filter.mp h).2
  intro p hp
  have nz : a p j ≠ 0 := fun h => hp (mem_filter.mpr ⟨mem_univ _,h⟩)
  exact ChunkedResidues.project (a p) j nz _ fun c hc => ok (p,c) (mem_filter.mp hc).2

variable [Fintype I] [DecidableEq I]
/--
id: F3846
from: [I0570, I0571, F0534, F0614, F0615, F0945, F3844, F3845, E04018]
keywords: [joint test, independent tags, known row, conditional soundness, time and channel]

The distinguished tag pays for the chronological input. Any wrong
residual output has a fresh tag of its own. The same bound works
when no residual output is required.
-/
theorem tagged (d : Row k → Row l → F) (e : I → F)
    (bad : (∃ i j, d i j ≠ 0) ∨ ∃ i, e i ≠ 0)
    (s : Finset (Point F k l × (Option I → F)))
    (ok : ∀ z ∈ s, AffineBatch.form (fun i => i.elim (read d z.1) e) z.2 = 0) :
    bound (Q F) (k+l+1) s := by
  have one (z : Point F k l) (i : Option I) (h : i.elim (read d z) e ≠ 0) :
      bound (Q F) 1 (sectionAt s z) := by
    refine Reciprocals.affine 0 (fun i : Option I => i.elim (read d z) e) i h _ ?_
    intro u hu
    rw [zero_add]
    exact ok (z,u) (mem_filter.mp hu).2
  rcases bad with ⟨i,j,ne⟩ | ⟨i,ne⟩
  · let b := univ.filter (fun z => read d z = 0)
    refine Suffix.join s b _ _ _ (projected d i j ne b fun _ h => (mem_filter.mp h).2) ?_
    exact fun z h => one z none (fun e0 => h (mem_filter.mpr ⟨mem_univ _,e0⟩))
  · exact Entry.weaker (Entry.sections s _ 1 (fun z => one z (some i) ne)) (by omega)

end Akita.TiedTerminal
