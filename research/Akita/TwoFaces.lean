import Akita.IncrementTest
import Akita.LevelModel
import Akita.IntervalStride

/-! I0539. Two independent matrix refinements with a common late column.
X is sampled first, Y second. -/
namespace Akita.TwoFaces
open Finset Polynomial LateResidues IncrementTest ColumnLookup
noncomputable section
variable {F I : Type*} [Field F]

/--
id: F3618
from: [I0539, F1749, E03787]
keywords: [two faces, signed digit, overlapping intervals, carry freedom]

Every fine value in this interval fits two signed endpoints.
The upper endpoint excludes a short tail of the usual signed range.
-/
theorem span (H r m : ℤ) (hh : 1 ≤ H) (hr : 2 ≤ r ∧ r-1 ≤ 2*H) :
    (∃ a c, -H ≤ a ∧ a < H ∧ -H ≤ c ∧ c < H ∧ m=(r-1)*a+c) ↔
    -r*H ≤ m ∧ m ≤ r*(H-1) := by
  have e := IntervalStride.image (2*H) (2*H-1) (r-1) (m+r*H) (by omega) ⟨by omega,hr.2⟩
  have f : (2*H+(r-1)*(2*H-1):ℤ) = r*H+r*(H-1)+1 := by ring
  rw [f] at e
  have g : (∃ a c, -H ≤ a ∧ a < H ∧ -H ≤ c ∧ c < H ∧ m=(r-1)*a+c) ↔
      IntervalStride.enc (2*H) (2*H-1) (r-1) (m+r*H) := by
    unfold IntervalStride.enc SharedDivisor.low
    constructor
    · rintro ⟨a,c,ha,ha',hc,hc',rfl⟩
      refine ⟨a+H,by omega,by omega,?_⟩
      constructor <;> linarith
    · rintro ⟨k,hk,hk',u,v⟩
      refine ⟨k-H,m-(r-1)*(k-H),by omega,by omega,by linarith,by linarith,by ring⟩
  rw [g,e,neg_mul]
  unfold SharedDivisor.low
  omega

/--
id: F3619
from: [I0539, I0535, F3592, E03746, E03787]
keywords: [affine face, multilinear evaluation, signed endpoint, universal chart]

No denominator is needed to open the linear digit series at any point.
-/
theorem face {R : Type*} [CommRing R] (a b x : R) :
    (1-x)*a+x*(a+b)=a+x*b := by ring

def mix {R : Type*} [CommRing R] (a b c d e f g h : R) :=
    a*c*e+b*c*f+a*d*g+b*d*h

/--
id: F3620
from: [I0539, I0536, E03786, E03787, E03788]
keywords: [radix carry, mixed correction, table increment, two levels]

Moving a carry within the first pair changes only two increments.
-/
theorem carry {R : Type*} [CommRing R] (a b c d e f g h r j : R) :
    mix (a+j) (b-r*j) c d e f g h - mix a b c d e f g h =
      j*(c*(e-r*f)+d*(g-r*h)) := by unfold mix; ring

def lin (a b : F) := C a+X*C b
def quad (a b c : F) := lin a b+X^2*C c
def atY (w : F[X] × F[X]) (x : F) := lin (w.1.eval x) (w.2.eval x)
def occ (a b c d u v : F) := (quad (a*c+u) (b*c) v,quad (a*d) (b*d) 1)
def lab (e f g h l : F) := (lin h g,quad f e l)
def mid (w t : F[X] × F[X]) := w.1*t.2+w.2*t.1

/--
id: F3621
from: [I0539, F3574, F3601, F3602, E03788, E03789, E03792]
keywords: [bivariate, two matrix digits, fine mass, predecessor, exact coefficient]

The Y-linear message carries both the ordinary return and the two
attention slack directions. Set u,v,l to zero for an activation.
-/
theorem value (a b c d u v e f g h l : F) :
    let p := mid (occ a b c d u v) (lab e f g h l)
    p.coeff 1 = mix a b c d e f g h + u*e ∧ p.coeff 4 = v*l := by
  dsimp only [mid,occ,lab,mix]
  simp [quad,lin,coeff_add,coeff_mul,Finset.Nat.sum_antidiagonal_eq_sum_range_succ_mk,
    sum_range_succ,coeff_C,coeff_X_pow,coeff_X]
  all_goals ring

/--
id: F3622
from: [I0539, F3619, F3621, E03788, E03789, E03792]
keywords: [occurrence weight, guard monomial, shared digit projection, table value]

At the two sampled coordinates the matrix evaluations multiply
directly. Their two independent chart parameters need no relation.
-/
theorem point (a b c d u v e f g h l x y : F) :
    (atY (occ a b c d u v) x).eval y=(a+x*b)*(c+y*d)+u+x^2*(v+y) ∧
    (atY (lab e f g h l) x).eval y=h+x*g+y*(f+x*e+x^2*l) := by
  constructor <;> simp [occ,lab,atY,quad,lin] <;> ring

private theorem qdeg (a b c : F) : (quad a b c).natDegree ≤ 2 := by
  unfold quad lin
  compute_degree!

/--
id: F3623
from: [I0539, F3621, E03789, E03792]
keywords: [bidegree, unit coefficient, minimum message, missing key]

The first honest degree is at most four, or three when the last label is
zero. The Y coefficient of the occurrence has a fixed leading unit.
-/
theorem limits (a b c d u v e f g h l : F) :
    let w := occ a b c d u v
    let p := mid w (lab e f g h l)
    w.2.natDegree ≤ 2 ∧ w.2.coeff 2 = 1 ∧ p.natDegree ≤ 4 ∧
    (l=0 → p.natDegree ≤ 3) := by
  dsimp only [occ,lab,mid]
  refine ⟨qdeg ..,?_,?_,?_⟩
  · simp [quad,lin,coeff_X_pow,coeff_X_mul]
  · unfold quad lin
    compute_degree!
  · rintro rfl
    simp only [quad,lin,map_zero,mul_zero,add_zero]
    compute_degree!

def first (s : Finset I) (u : I → F) (w : I → F[X] × F[X]) (f : F → F[X] × F[X]) :=
  ∑ i ∈ s, mid (w i) (f (u i))

def sectionP {J : Type*} (w : J → F[X] × F[X]) (x : F) (i : J) := atY (w i) x

/--
id: F3624
from: [I0539, F3574, F3621, E03792]
keywords: [two stage column, adaptive message, coefficient consistency, honest histogram]

The first evaluation fixes the linear coefficient of the second
message, even though that message is chosen after seeing x.
-/
theorem link (s : Finset I) (u : I → F) (w : I → F[X] × F[X]) (f : F → F[X] × F[X])
    (x : F) :
    (full s u (sectionP w x) (sectionP f x)).coeff 1 = (first s u w f).eval x := by
  rw [full,first,finset_sum_coeff,eval_finset_sum]
  apply sum_congr rfl
  intro i _
  simp [mid,sectionP,atY,lin,coeff_mul,Finset.Nat.sum_antidiagonal_eq_sum_range_succ_mk,
    sum_range_succ,coeff_C,coeff_X]

variable [DecidableEq F] [Fintype F]

private theorem root (m g : F[X]) (d : ℕ) (hm : m.natDegree ≤ d) (hg : g.natDegree ≤ d)
    (ne : m ≠ g) : Suffix.bound (Suffix.Q F*Suffix.Q F) (d*Suffix.Q F)
    (univ.filter fun r => m.eval r=g.eval r) := by
  let t := univ.filter fun r => m.eval r=g.eval r
  have h : t.card ≤ d := by
    by_contra! h
    exact ne (eq_of_natDegree_lt_card_of_eval_eq' _ _ t (fun _ hr => (mem_filter.mp hr).2)
      (lt_of_le_of_lt (max_le hm hg) h))
  unfold Suffix.bound
  rw [← mul_assoc]
  exact Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ h)

omit [DecidableEq F] [Fintype F] in
private theorem linear (a b : F) : (lin a b).natDegree ≤ 1 := by
  unfold lin
  compute_degree!

/--
id: F3625
from: [I0539, F0534, F0666, F0949, F1811, F3603, F3604, F3623, F3624, E03789, E03792]
keywords: [adaptive histogram, bivariate sumcheck, missing key, two fresh poles, exact support]

A false first message or a missing key incurs D+2 degrees and two
independent pole losses. The second message depends on x, the histogram
on both coordinates. The same histogram must pass both pole tests.
-/
theorem risk {p : ℕ} [CharP F p] (s : Finset I) (u : I → F)
    (w : I → F[X] × F[X]) (f : F → F[X] × F[X]) (D : ℕ) (hd : 2 ≤ D)
    (guard : ∀ i, (w i).2.natDegree ≤ 2 ∧ (w i).2.coeff 2 = 1)
    (degree : (first s u w f).natDegree ≤ D)
    (K : Finset F) (small : s.card < p)
    (m : F[X]) (n : F → F[X]) (size : m.natDegree ≤ D)
    (step : ∀ x, (n x).natDegree ≤ 2 ∧ (n x).coeff 1=m.eval x)
    (bad : (∃ i ∈ s, u i ∉ K) ∨ m ≠ first s u w f)
    (c : F → F → F → F) (a : Finset (F × F × F × F))
    (table : ∀ y ∈ a, (n y.1).eval y.2.1 =
      ∑ k ∈ K, c y.1 y.2.1 k * (sectionP f y.1 k).eval y.2.1)
    (ok : ∀ y ∈ a, let x := y.1; let r := y.2.1
      let weights := atPoint (sectionP w x) r
      passes s u weights K (c x r) y.2.2.1 ∧ passes s u weights K (c x r) y.2.2.2) :
    Suffix.bound (Suffix.Q F*Suffix.Q F)
      (D*Suffix.Q F+(2*Suffix.Q F+(s.card+K.card-1)*(s.card+K.card-1))) a := by
  classical
  have later (x r : F) (wrong : ∃ k ∈ poles s u K,
      bins s u (atPoint (sectionP w x) r) k-pad K (c x r) k ≠ 0) :=
    both s u (atPoint (sectionP w x) r) K (c x r) wrong
      (Suffix.sectionAt (Suffix.sectionAt a x) r)
      (fun z hz => ok (x,r,z) (mem_filter.mp (mem_filter.mp hz).2).2)
  by_cases valid : ∀ i ∈ s, u i ∈ K
  · have h := root _ _ D size degree (bad.resolve_left (fun ⟨i,hi,ne⟩ => ne (valid i hi)))
    refine Suffix.join _ _ _ _ _ h ?_
    intro x hx
    let v := full s u (sectionP w x) (sectionP f x)
    have cap : v.natDegree ≤ 2 := natDegree_sum_le_of_forall_le _ _ fun i _ =>
      natDegree_mul_le_of_le (linear ..) (linear ..)
    have ne : n x ≠ v := by
      intro he
      apply hx
      exact mem_filter.mpr ⟨mem_univ _,(step x).2.symm.trans
        ((congrArg (fun q : F[X] => q.coeff 1) he).trans (link ..))⟩
    refine Suffix.join _ _ _ _ _ (root _ _ 2 (step x).1 cap ne) ?_
    intro r hr
    by_cases z : (Suffix.sectionAt (Suffix.sectionAt a x) r).Nonempty
    · obtain ⟨y,hy⟩ := z
      apply later
      by_contra! heq
      have hc : ∀ k ∈ K, bins s u (atPoint (sectionP w x) r) k = c x r k := fun k hk =>
        by simpa only [pad,if_pos hk] using sub_eq_zero.mp (heq k (mem_union_right _ hk))
      apply hr
      refine mem_filter.mpr ⟨mem_univ _,?_⟩
      rw [table (x,r,y) (mem_filter.mp (mem_filter.mp hy).2).2]
      unfold v full
      rw [eval_finset_sum]
      simp only [eval_mul]
      exact (sum_congr rfl (fun k hk => congrArg (·*(sectionP f x k).eval r) (hc k hk).symm)).trans
        (regroup s u (atPoint (sectionP w x) r) K valid (fun k => (sectionP f x k).eval r)).symm
    · rw [not_nonempty_iff_eq_empty] at z
      simp [Suffix.bound,z]
  push Not at valid
  obtain ⟨i,hi,miss⟩ := valid
  let t := fiber s u (u i)
  let g := ∑ j ∈ t, (w j).2
  have sizeG : g.natDegree ≤ D :=
    natDegree_sum_le_of_forall_le _ _ fun j _ => (guard j).1.trans hd
  have constant : g.coeff 2 = (t.card : F) := by
    simp only [g,finset_sum_coeff,fun j => (guard j).2,sum_const,nsmul_eq_mul,mul_one]
  have nz : g ≠ 0 := by
    intro e
    have h : (t.card : F) ≠ 0 := Poles.missing (p:=p) _
      ⟨card_pos.mpr ⟨i,mem_filter.mpr ⟨hi,rfl⟩⟩,lt_of_le_of_lt (card_filter_le _ _) small⟩
    exact h (constant.symm.trans (by rw [e,coeff_zero]))
  refine Suffix.join _ _ _ _ _ (root g 0 D sizeG (by simp) nz) ?_
  intro x hx
  let q := ∑ j ∈ t, sectionP w x j
  have hq : q.natDegree ≤ 2 := natDegree_sum_le_of_forall_le _ _ fun _ _ =>
    (linear ..).trans (by decide)
  have ne : q ≠ 0 := by
    intro e
    have he : q.coeff 1=g.eval x := by
      simp [q,g,finset_sum_coeff,eval_finset_sum,sectionP,atY,lin]
    apply hx
    exact mem_filter.mpr ⟨mem_univ _,he.symm.trans (by rw [e,coeff_zero,eval_zero])⟩
  refine Suffix.join _ _ _ _ _ (root q 0 2 hq (by simp) ne) ?_
  intro r hr
  apply later
  refine ⟨u i,mem_union_left _ (mem_image_of_mem u hi),?_⟩
  rw [pad,if_neg miss,sub_zero]
  intro e
  apply hr
  refine mem_filter.mpr ⟨mem_univ _,?_⟩
  rw [eval_zero]
  simpa only [q,eval_finset_sum,t] using
    (show (∑ j ∈ t, (sectionP w x j).eval r)=0 from e)

end
end Akita.TwoFaces
