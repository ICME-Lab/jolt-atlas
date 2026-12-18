import Akita.CornerReads

/-! I0671. Threshold order is observable on a sufficiently fine mass
grid. Integer thresholds include equality on the upper side. -/
namespace Akita.MassRigidity
open CornerReads AxisGrid Finset

/--
id: F4595
from: [I0671, F4523, O0361, E04685, E04749]
keywords: [rational separation, mass resolution, half-open interval, constructive witness]

A grid point lies in [a/d,b/e) as soon as the interval width
times M is at least one. The integer determinant gives a tighter
test than replacing every nonzero determinant by one.
-/
theorem detect (M a b d e : ℤ) (hm : 0 < M) (hd : 0 < d) (he : 0 < e)
    (ha : 0 ≤ a ∧ a ≤ d) (gap : d*e ≤ M*(b*d-a*e)) :
    ∃ k : ℤ, 0 ≤ k ∧ k ≤ M ∧ M*a ≤ k*d ∧ k*e < M*b := by
  let k := -((-M*a)/d)
  have low : M*a ≤ k*d := by
    unfold k
    linarith only [Int.emod_add_mul_ediv (-M*a) d,Int.emod_nonneg (-M*a) hd.ne']
  have high : k*d < M*a+d := by
    unfold k
    linarith only [Int.emod_add_mul_ediv (-M*a) d,Int.emod_lt_of_pos (-M*a) hd]
  have kn := nonneg_of_mul_nonneg_left ((mul_nonneg hm.le ha.1).trans low) hd
  have ku : k < M+1 := by
    apply lt_of_mul_lt_mul_right _ hd.le
    linarith only [high,mul_le_mul_of_nonneg_left ha.2 hm.le]
  refine ⟨k,kn,by omega,low,?_⟩
  apply lt_of_mul_lt_mul_right _ hd.le
  linarith only [mul_lt_mul_of_pos_right high he,gap]

/--
id: F4596
from: [I0671, F4595, E04749]
keywords: [rational equality, identical cut, determinant, integer thresholds]

Above the product of denominators a common cut fixes the fraction.
No coprimality of the displayed numerator and denominator is needed.
-/
theorem fraction (M a b d e : ℤ) (hm : 0 < M) (hd : 0 < d) (he : 0 < e)
    (ha : 0 ≤ a ∧ a ≤ d) (hb : 0 ≤ b ∧ b ≤ e) (fine : d*e ≤ M)
    (same : ∀ k : ℤ, 0 ≤ k → k ≤ M → (M*a ≤ k*d ↔ M*b ≤ k*e)) :
    a*e = b*d := by
  rcases lt_trichotomy (a*e) (b*d) with lt|eq|gt
  · have gap := mul_le_mul_of_nonneg_left (show 1 ≤ b*d-a*e by omega) hm.le
    obtain ⟨k,lo,hi,p,q⟩ := detect M a b d e hm hd he ha (by linarith only [fine,gap])
    exact (q.not_ge ((same k lo hi).mp p)).elim
  · exact eq
  · have gap := mul_le_mul_of_nonneg_left (show 1 ≤ a*e-b*d by omega) hm.le
    obtain ⟨k,lo,hi,p,q⟩ := detect M b a e d hm he hd hb (by linarith only [fine,gap])
    exact (q.not_ge ((same k lo hi).mpr p)).elim

def read (M d x y k : ℤ) := ((M-k)*x+k*y)/(M*d)
def agrees (M d e x y u v : ℤ) :=
  ∀ k : ℤ, 0 ≤ k → k ≤ M → read M d x y k = read M e u v k

/--
id: F4597
from: [I0671, F4523, E04749]
keywords: [two-coordinate row, crossing threshold, signed division, mass mixture]

Move k units from the first coordinate to the second.
-/
theorem cut (M d x y k t : ℤ) (hm : 0 < M) (hd : 0 < d) :
    t ≤ read M d x y k ↔ M*(t*d-x) ≤ k*(y-x) := by
  rw [read,Int.le_ediv_iff_mul_le (mul_pos hm hd)]
  constructor <;> intro h <;> linarith

/--
id: F4598
from: [I0671, F4596, F4597, E04749]
keywords: [mass segment, identifiability, exact threshold, slope ratio]

The same observed answers on a sufficiently fine edge force
coincidence of each rational crossing on that edge.
-/
theorem pin (M d e x y u v t : ℤ) (hm : 0 < M) (hd : 0 < d) (he : 0 < e)
    (left : x < t*d) (right : t*d ≤ y) (fine : (y-x)*(v-u) ≤ M)
    (ok : agrees M d e x y u v) :
    (t*d-x)*(v-u) = (t*e-u)*(y-x) := by
  have same (k : ℤ) (lo : 0 ≤ k) (hi : k ≤ M) :
      M*(t*d-x) ≤ k*(y-x) ↔ M*(t*e-u) ≤ k*(v-u) := by
    rw [← cut _ _ _ _ _ _ hm hd,← cut _ _ _ _ _ _ hm he,ok k lo hi]
  have first : u < t*e := by
    by_contra! bad
    have h := (same 0 le_rfl hm.le).mpr
      (by rw [zero_mul]; exact mul_nonpos_of_nonneg_of_nonpos hm.le (by omega))
    rw [zero_mul] at h
    exact (mul_pos hm (sub_pos.mpr left)).not_ge h
  have last : t*e ≤ v := by
    have h := (same M hm.le le_rfl).mp (mul_le_mul_of_nonneg_left (by omega) hm.le)
    exact (sub_le_sub_iff_right u).mp (le_of_mul_le_mul_left h hm)
  exact fraction M _ _ _ _ hm (by omega) (by omega) (by omega) (by omega) fine same

/--
id: F4599
from: [I0671, F4598, E04749]
keywords: [two crossings, coefficient rigidity, normalized weights, exact response]

Once two distinct consecutive boundaries separate the endpoints,
both normalized endpoint values are fixed.
-/
theorem endpoints (M d e x y u v t : ℤ) (hm : 0 < M) (hd : 0 < d) (he : 0 < e)
    (left : x < t*d) (right : (t+1)*d ≤ y) (fine : (y-x)*(v-u) ≤ M)
    (ok : agrees M d e x y u v) :
    e*x = d*u ∧ e*y = d*v := by
  have a := pin M d e x y u v t hm hd he left (by linarith) fine ok
  have b := pin M d e x y u v (t+1) hm hd he (by linarith) right fine ok
  have slope : d*(v-u) = e*(y-x) := by linear_combination b-a
  have test : (e*x-d*u)*(y-x) = 0 := by linear_combination (t*d-x)*slope-d*a
  have eq := sub_eq_zero.mp ((mul_eq_zero.mp test).resolve_right (by linarith))
  exact ⟨eq,by linarith⟩

/--
id: F4600
from: [I0671, F4598, F4599, E04749]
keywords: [weighted mean, universal equivalence, mass resolution, affine column, rigidity]

Two fixed endpoints and their segments to every other coordinate
suffice. No density assumption on the workload replaces these tests.
-/
theorem column {I : Type*} (w v : I → ℤ) (a b : I) (M d e t : ℤ)
    (hm : 0 < M) (hd : 0 < d) (he : 0 < e)
    (left : w a < t*d) (right : (t+1)*d ≤ w b)
    (fine : ∀ i j, (w j-w i)*(v j-v i) ≤ M)
    (ok : ∀ i j, i=a ∨ j=b → agrees M d e (w i) (w j) (v i) (v j)) :
    ∀ i, e*w i = d*v i := by
  obtain ⟨low,high⟩ := endpoints M d e _ _ _ _ t hm hd he left right (fine a b)
    (ok a b (.inl rfl))
  intro i
  by_cases side : w i < t*d
  · have h := pin M d e _ _ _ _ t hm hd he side (by linarith : t*d ≤ w b)
      (fine i b) (ok i b (.inr rfl))
    have eq : (e*w i-d*v i)*(w b-t*d) = 0 := by
      linear_combination (w i-t*d)*high-d*h
    exact sub_eq_zero.mp ((mul_eq_zero.mp eq).resolve_right (by linarith))
  · have h := pin M d e _ _ _ _ t hm hd he left (not_lt.mp side)
      (fine a i) (ok a i (.inl rfl))
    have eq : (e*w i-d*v i)*(w a-t*d) = 0 := by
      linear_combination (w i-t*d)*low+d*h
    exact sub_eq_zero.mp ((mul_eq_zero.mp eq).resolve_right (by linarith))

variable {I : Type*} [Fintype I]

/--
id: F4601
from: [I0671, F4584, F4597, E04749]
keywords: [two-point mixture, complete simplex, signed score, vertex inclusion]

The edge tests are actual rows of the nonnegative simplex,
including the degenerate case of coincident coordinates.
-/
theorem restrict (w v : I → ℤ) (M d e : ℤ)
    (h : ∀ x, mass M x → dot x w/(M*d) = dot x v/(M*e)) (i j : I) :
    agrees M d e (w i) (w j) (v i) (v j) := by
  classical
  intro k lo hi
  let x := fun t => (if t=i then M-k else 0)+(if t=j then k else 0)
  have row : mass M x := by
    constructor
    · intro t
      unfold x
      split_ifs <;> omega
    · simp [x,sum_add_distrib]
  have mix (a : I → ℤ) : dot x a = (M-k)*a i+k*a j := by
    simp [dot,x,add_mul,sum_add_distrib]
  simpa only [mix,read] using h x row

/--
id: F4602
from: [I0671, F4600, F4601, E04749]
keywords: [exact column quantization, full simplex, identifiability, normalized weight]

When the column spans two thresholds and the grid resolves each
edge, exactness on this one mass is equivalent to equality of all
normalized coefficients, including the built-in bias.
-/
theorem full (w v : I → ℤ) (a b : I) (M d e t : ℤ)
    (hm : 0 < M) (hd : 0 < d) (he : 0 < e)
    (left : w a < t*d) (right : (t+1)*d ≤ w b)
    (fine : ∀ i j, (w j-w i)*(v j-v i) ≤ M) :
    (∀ x, mass M x → dot x w/(M*d) = dot x v/(M*e)) ↔
      ∀ i, e*w i = d*v i := by
  constructor
  · exact fun h => column w v a b M d e t hm hd he left right fine
      (fun i j _ => restrict _ _ _ _ _ h i j)
  · intro h x _
    have eq : e*dot x w = d*dot x v := by
      simp only [dot,mul_sum]
      refine sum_congr rfl fun i _ => ?_
      linear_combination x i * h i
    rw [← Int.mul_ediv_mul_of_pos_left (dot x w) (M*d) he,
      ← Int.mul_ediv_mul_of_pos_left (dot x v) (M*e) hd,
      mul_comm (dot x w),mul_comm (dot x v),eq,
      show M*d*e=M*e*d by ring]

end Akita.MassRigidity
