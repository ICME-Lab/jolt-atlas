import Akita.Q4LocalTests

/-! I0807. The three vectors and the moment scalar precede the
cross term. The quadratic test follows the cross term. -/
namespace Akita.Q4AtScore
open Q4Field Q4Question Q4LocalTests Q4ListFault Q4Bilinear
  Q4Vote Q4List Q4Even Q4State Q4ListValues Suffix Finset
open scoped Q4Field Classical
noncomputable section

variable {I J : Type} [Fintype I] [Fintype J] [DecidableEq I] [DecidableEq J]
  (v : Discrepancy I J E)

def Early (r e n u : E) := r+u*e=0 ∧ u*n=0

/--
id: F6543
from: [I0807, F5488]
keywords: [moment residuals, two affine tests, first scalar, common zero]

Both conditions hold on at most one first scalar if some
discrepancy remains. A cross total has yet to be chosen.
-/
theorem one (r e n : E) (bad : ¬(r=0 ∧ e=0 ∧ n=0)) (s : Finset E)
    (h : ∀ u ∈ s, Early r e n u) : bound (Q E) 1 s := by
  suffices s.card≤1 from Nat.mul_le_mul_right _ this
  apply card_le_one.mpr
  intro u hu y hy
  obtain ⟨a,c⟩ := h _ hu
  obtain ⟨f,g⟩ := h _ hy
  by_contra diff
  have he := (mul_eq_zero.mp (show (u-y)*e=0 by linear_combination a-f)).resolve_left
    (sub_ne_zero.mpr diff)
  have hn := (mul_eq_zero.mp (show (u-y)*n=0 by linear_combination c-g)).resolve_left
    (sub_ne_zero.mpr diff)
  exact bad ⟨by simpa only [he,mul_zero,add_zero] using a,he,hn⟩

def pre (x : Tags I J E × E) := Early (mix v.score x.1.1)
  (AffineBatch.form v.err x.1.2) (AffineBatch.form v.norm x.1.2) x.2

/--
id: F6544
from: [I0807, F6062, F6543]
keywords: [joint challenge, exact scores, row moments, before cross total]

Three field units cover the entire block. Its test sees
none of the later reports.
-/
theorem before (bad : ¬Exact v) (a : Finset (Tags I J E × E))
    (h : ∀ x ∈ a, pre v x) : bound (Q E) 3 a := by
  let s := univ.filter (Detected v)
  refine Suffix.join a s _ 2 1 (select v bad s (fun _ t => (mem_filter.mp t).2)) ?_
  intro x hx
  apply one (mix v.score x.1) (AffineBatch.form v.err x.2) (AffineBatch.form v.norm x.2)
  · exact fun t => hx (mem_filter.mpr ⟨mem_univ _,t⟩)
  intro u t
  simp only [sectionAt,mem_filter] at t
  exact h (x,u) t.2

variable {Ω : Type*} {k : ℕ} {a : Ω → Candidate k} (s : Tape a) (w : Ω) (b : Book)
def afterCross :=
  let x := s.x.get w
  let u := (s.r.get w).1
  Quad b (mix (d s w).score x.1+u*AffineBatch.form (d s w).err x.2) (c s w)
    (-(u*AffineBatch.form (d s w).norm x.2)) (s.r.get w).2

structure Stage : Prop where
  block : Seen b 3 (Exact (d s w)) (pre (d s w)) (s.x.get w,(s.r.get w).1)
  cross : afterCross s w b
  merged : Q4Rounds.Merged s.m (l s) (r s) (g s) s.old w b

/--
id: F6545
from: [I0807, F6066, F6073, F6516, F6542, F6544]
keywords: [screen, adaptive cross, residual propagation, 22 rounds]

Two separate questions respect the placement of the cross
total. Recover the scores for every listed item at once.
-/
theorem restore (run : Stage s w b) (safe : Safe b)
    (ord : Ordered (a w) (s.u w)) (ok : passed s w) :
    s.old w=0 ∧ Moments (a w) ∧ Scores (a w) := by
  obtain ⟨z,g⟩ := Q4Rounds.two _ _ _ _ _ _ safe run.merged ok.1 ok.2
  have eq := Q4ListProduct.reduce (a w) (s.u w) (s.x.get w)
    (s.r.get w).1 (s.r.get w).2 (s.cross w) g
  unfold Equation at eq
  have t := quad safe run.cross (by unfold d c; linear_combination eq)
  exact ⟨z,discharge _ _ ord
    (safe.read run.block ⟨t.1,neg_eq_zero.mp t.2.2⟩ (by decide) (before _))⟩

end
end Akita.Q4AtScore
