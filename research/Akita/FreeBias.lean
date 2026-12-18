import Akita.AnchoredSlope
import Akita.CoarsePhase

/-! I0681. A choice of integer intercept can be made anew for
each mass. Every condition is on exact integer reads. -/
namespace Akita.FreeBias
open Finset CornerReads AxisGrid AnchoredSlope
variable {I : Type*} [Fintype I]

def same (M d g : ℤ) (r w : I → ℤ) (s : ℤ) :=
  ∀ x, mass M x → dot x r/(M*d) = (dot x w+s)/(M*g)

def ceilingSpan (d g x y : ℤ) := g*(y/d-x/d+1)

/--
id: F4722
from: [I0669, I0681, F4527, F4584, F4585, E04801, E04802]
keywords: [free intercept, corner restriction, feasible symbols, integer division]

After absorbing the quotient of the intercept by the mass, each
coefficient has only g consecutive possibilities.
-/
theorem corner (M d g : ℤ) (r w : I → ℤ) (s : ℤ)
    (hm : 0 < M) (hg : 0 < g) (ok : same M d g r w s) (i : I) :
    g*(r i/d) ≤ s/M+w i ∧ s/M+w i < g*(r i/d+1) := by
  classical
  obtain ⟨row,read⟩ := CoarsePhase.atVertex M hm i
  have h := ok _ row
  rw [read,read,← Int.ediv_ediv_of_nonneg hm.le,Int.mul_ediv_cancel_left _ hm.ne',
    add_comm (M*w i),ReadingClasses.coarse _ _ _ _ hm] at h
  have lo := (Int.le_ediv_iff_mul_le hg).mp h.le
  have hi := (Int.ediv_lt_iff_lt_mul hg).mp
    (show (s/M+w i)/g < r i/d+1 by omega)
  constructor <;> linarith

/--
id: F4723
from: [I0681, F4722, E04803, E04809]
keywords: [endpoint range, positive divisor, uniform span, bias-independent threshold]

The extreme target labels bound every candidate span independently
of the intercept and the chosen table.
-/
theorem width (M d g : ℤ) (r w : I → ℤ) (s : ℤ) (a b : I)
    (hm : 0 < M) (hd : 0 < d) (hg : 0 < g)
    (box : ∀ i, r a ≤ r i ∧ r i ≤ r b) (ok : same M d g r w s) (i j : I) :
    w j-w i < ceilingSpan d g (r a) (r b) := by
  have lo := (corner _ _ _ _ _ _ hm hg ok i).1
  have hi := (corner _ _ _ _ _ _ hm hg ok j).2
  have x := mul_le_mul_of_nonneg_left (Int.ediv_le_ediv hd (box i).1) hg.le
  have y := mul_le_mul_of_nonneg_left (Int.ediv_le_ediv hd (box j).2) hg.le
  unfold ceilingSpan
  linarith

/--
id: F4724
from: [I0671, I0681, F4601, F4715, E04805]
keywords: [free bias, restriction, exact two-coordinate input, fixed mass]

The segment test used to identify the residual follows from
agreement of the two responses on the full mass simplex.
-/
theorem edge (M d g : ℤ) (r w : I → ℤ) (s : ℤ) (hm : 0 < M)
    (ok : same M d g r w s) (i j : I) :
    CutDistance.matchesOn M d g (r i) (r j) (w i) (w j) s := by
  have cancel (z : ℤ) : M*z/(M*(M*g)) = z/(M*g) := by
    rw [← Int.ediv_ediv_of_nonneg hm.le,Int.mul_ediv_cancel_left _ hm.ne']
  let v := fun i => s + M*w i
  have h (x : I → ℤ) (row : mass M x) : dot x r/(M*d) = dot x v/(M*(M*g)) := by
    have eq : dot x v = M*(dot x w+s) := by
      have z (l : I) : x l*v l = x l*s+M*(x l*w l) := by unfold v; ring
      simp only [dot,z,sum_add_distrib,← sum_mul,← mul_sum,row.2]
      ring
    rw [eq,cancel]
    exact ok x row
  intro k lo hi
  have p := MassRigidity.restrict r v M d (M*g) h i j k lo hi
  unfold MassRigidity.read at p
  rw [show (M-k)*v i+k*v j = M*((M-k)*w i+k*w j+s) by unfold v; ring,
    cancel] at p
  exact p

/--
id: F4725
from: [I0671, I0681, F4602, F4721, F4723, F4724, E04805, E04809]
keywords: [bias-independent rigidity, finite cutoff, universal mass, normalized differences]

At a target-only cutoff every exact candidate has the same
normalized slope on every coordinate pair.
-/
theorem rigid (M d g : ℤ) (r w : I → ℤ) (s : ℤ) (a b : I) (t : ℤ)
    (hm : 0 < M) (hd : 0 < d) (hg : 0 < g)
    (box : ∀ i, r a ≤ r i ∧ r i ≤ r b)
    (left : r a < t*d) (right : (t+1)*d ≤ r b)
    (fine : 2*d*(r b-r a)*ceilingSpan d g (r a) (r b) ≤ M)
    (ok : same M d g r w s) :
    ∀ i, residual d g (r i) (w i) = residual d g (r a) (w a) := by
  have limit := width M d g r w s a b hm hd hg box ok
  let K := ceilingSpan d g (r a) (r b)
  have pk : 0 < K := by simpa using limit a a
  have pd : 0 < r b-r a := by linarith
  apply column r w a b M d g s t hm hd hg left right _ _ (fun i j _ => edge _ _ _ _ _ _ hm ok i j)
  · have c : r b-r a ≤ d*(r b-r a) := by
      simpa only [one_mul] using mul_le_mul_of_nonneg_right (show 1 ≤ d by omega) pd.le
    have z := (mul_le_mul_of_nonneg_left (limit a b).le pd.le).trans
      (mul_le_mul_of_nonneg_right c pk.le)
    linarith only [z,fine]
  · intro i j incident
    have p : 0 ≤ r j-r i := by
      rcases incident with rfl|rfl
      · exact sub_nonneg.mpr (box j).1
      · exact sub_nonneg.mpr (box i).2
    have q : r j-r i ≤ r b-r a := sub_le_sub (box j).2 (box i).1
    have z := mul_le_mul_of_nonneg_left (add_le_add (limit a b).le (limit i j).le)
      (mul_nonneg hd.le p)
    have h := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left q hd.le) pk.le
    unfold K at h
    linarith only [z,h,fine]

/--
id: F4726
from: [I0661, I0666, I0681, F4527, F4602, E04803]
keywords: [common residual, scale change, nested floors, single correction, signed weights]

A constant residual is sufficient at every mass. The correction
is one integer per column, including for a negative residual.
-/
theorem reproduce (M d g : ℤ) (r w : I → ℤ) (h : ℤ) (hd : 0 < d) (hg : 0 < g)
    (eq : ∀ i, residual d g (r i) (w i) = h) :
    same M d g r w (M*h/d) := by
  intro x row
  have p : g*dot x r = M*h+d*dot x w := by
    have single (i : I) : g*(x i*r i) = x i*h+d*(x i*w i) := by
      specialize eq i
      unfold AnchoredSlope.residual at eq
      linear_combination x i * eq
    simp only [dot,mul_sum,single,sum_add_distrib,← sum_mul,row.2]
  rw [← Int.mul_ediv_mul_of_pos_left (dot x r) (M*d) hg,mul_comm (dot x r),p,
    show M*d*g=d*(M*g) by ring,ReadingClasses.coarse _ _ _ _ hd,add_comm (M*h/d)]

/--
id: F4727
from: [I0661, I0671, I0681, F4725, F4726, E04803, E04809]
keywords: [coarsening criterion, modular congruence, all masses, exact affine quantization]

A fresh table and bias at a single sufficiently large mass
exist exactly when all scaled target coordinates are congruent.
The right side also gives the same table for all positive masses.
-/
theorem criterion (M d g : ℤ) (r : I → ℤ) (a b : I) (t : ℤ)
    (hm : 0 < M) (hd : 0 < d) (hg : 0 < g)
    (box : ∀ i, r a ≤ r i ∧ r i ≤ r b)
    (left : r a < t*d) (right : (t+1)*d ≤ r b)
    (fine : 2*d*(r b-r a)*ceilingSpan d g (r a) (r b) ≤ M) :
    (∃ w s, same M d g r w s) ↔ ∀ i, d ∣ g*(r i-r a) := by
  constructor
  · rintro ⟨w,s,ok⟩ i
    have h := rigid _ _ _ _ _ _ a b t hm hd hg box left right fine ok i
    unfold AnchoredSlope.residual at h
    exact ⟨w i-w a,by linarith only [h]⟩
  · intro congruence
    choose w hw using congruence
    exact ⟨w,M*(g*r a)/d,reproduce _ _ _ _ _ _ hd hg fun i => by
      unfold AnchoredSlope.residual
      linarith only [hw i]⟩

end Akita.FreeBias
