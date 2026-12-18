import Akita.MassRigidity

/-! I0681. Comparing two signed columns on a segment with a free
integer intercept. -/
namespace Akita.CutDistance
open MassRigidity

/--
id: F4714
from: [I0671, I0681, F4595, E04805]
keywords: [threshold separation, unknown intercept, grid distance, determinant bound]

When the sample grid sees identical half-open cuts, the two
locations differ by strictly less than the grid spacing. The
second threshold numerator includes the unknown intercept.
-/
theorem near (M a b D V : ℤ) (hm : 0 < M) (hd : 0 < D) (ha : 0 < a ∧ a ≤ D)
    (same : ∀ k : ℤ, 0 ≤ k → k ≤ M → (M*a ≤ k*D ↔ b ≤ k*V)) :
    0 < V ∧ |D*b-M*a*V| < D*V := by
  have hb : 0 < b := by
    by_contra! no
    have h := (same 0 le_rfl hm.le).mpr (by simpa using no)
    rw [zero_mul] at h
    exact (mul_pos hm ha.1).not_ge h
  have endp := (same M hm.le le_rfl).mp (mul_le_mul_of_nonneg_left ha.2 hm.le)
  have hv := pos_of_mul_pos_right (hb.trans_le endp) hm.le
  have agree (k : ℤ) (lo : 0 ≤ k) (hi : k ≤ M) :
      M*a ≤ k*D ↔ M*b ≤ k*(M*V) := by
    rw [same k lo hi,mul_left_comm k M,mul_le_mul_iff_right₀ hm]
  refine ⟨hv,abs_lt.mpr ⟨?_,?_⟩⟩
  · by_contra! h
    have gap : (M*V)*D ≤ M*(a*(M*V)-b*D) := by
      linear_combination M*h
    obtain ⟨k,lo,hi,p,q⟩ := detect M b a (M*V) D hm (mul_pos hm hv) hd
      ⟨hb.le,endp⟩ gap
    exact q.not_ge ((agree k lo hi).mpr p)
  · by_contra! h
    have gap : D*(M*V) ≤ M*(b*D-a*(M*V)) := by
      linear_combination M*h
    obtain ⟨k,lo,hi,p,q⟩ := detect M a b D (M*V) hm hd (mul_pos hm hv)
      ⟨ha.1.le,ha.2⟩ gap
    exact q.not_ge ((agree k lo hi).mp p)

def matchesOn (M d g x y u v s : ℤ) :=
  ∀ k : ℤ, 0 ≤ k → k ≤ M →
    read M d x y k = ((M-k)*u+k*v+s)/(M*g)

def err (M d g x y u v s t : ℤ) :=
  (y-x)*(M*(t*g-u)-s) - M*(t*d-x)*(v-u)

/--
id: F4715
from: [I0681, F4597, F4714, E04802, E04805]
keywords: [biased cut, signed score, mass segment, determinant error]

The target must cross the threshold, including a possible equality
at the right endpoint. The other span must then be positive.
-/
theorem atCut (M d g x y u v s t : ℤ)
    (hm : 0 < M) (hd : 0 < d) (hg : 0 < g)
    (left : x < t*d) (right : t*d ≤ y) (ok : matchesOn M d g x y u v s) :
    0 < v-u ∧ |err M d g x y u v s t| < (y-x)*(v-u) := by
  apply near M (t*d-x) (M*(t*g-u)-s) (y-x) (v-u) hm (by omega) (by omega)
  intro k lo hi
  rw [← cut _ _ _ _ _ _ hm hd,ok k lo hi,Int.le_ediv_iff_mul_le (mul_pos hm hg)]
  constructor <;> intro h <;> linarith only [h]

/--
id: F4716
from: [I0681, F4599, F4715, E04802, E04805]
keywords: [bias cancellation, slope test, separated crossings, resolution bound]

The intercept disappears by differencing any two crossing tests.
A wider separation in output levels sharpens the slope bound.
-/
theorem slope (M d g x y u v s t j : ℤ)
    (hm : 0 < M) (hd : 0 < d) (hg : 0 < g) (lt : t < j)
    (left : x < t*d) (right : j*d ≤ y) (ok : matchesOn M d g x y u v s) :
    0 < v-u ∧ M*(j-t)*|g*(y-x)-d*(v-u)| < 2*((y-x)*(v-u)) := by
  have tr := mul_lt_mul_of_pos_right lt hd
  obtain ⟨p,a⟩ := atCut _ _ _ _ _ _ _ _ t hm hd hg left (tr.le.trans right) ok
  have b := (atCut _ _ _ _ _ _ _ _ j hm hd hg (left.trans tr) right ok).2
  refine ⟨p,?_⟩
  have eq : M*(j-t)*(g*(y-x)-d*(v-u)) =
      err M d g x y u v s j - err M d g x y u v s t := by unfold err; ring
  have h := (abs_sub (err M d g x y u v s j) (err M d g x y u v s t)).trans_lt (add_lt_add b a)
  rw [← eq,abs_mul,abs_of_pos (mul_pos hm (sub_pos.mpr lt))] at h
  linarith only [h]

/--
id: F4717
from: [I0671, I0681, F4595, F4715, E04803]
keywords: [zero bias, rational separation, single crossing, exact finite cutoff]

With no extra intercept a single cut bounds the determinant of
the two normalized threshold locations.
-/
theorem fixed (M d g x y u v t : ℤ)
    (hm : 0 < M) (hd : 0 < d) (hg : 0 < g)
    (left : x < t*d) (right : t*d ≤ y) (ok : matchesOn M d g x y u v 0) :
    M*|(y-x)*(t*g-u) - (t*d-x)*(v-u)| < (y-x)*(v-u) := by
  have h := (atCut _ _ _ _ _ _ _ _ t hm hd hg left right ok).2
  rw [show err M d g x y u v 0 t = M*((y-x)*(t*g-u) - (t*d-x)*(v-u))
      by unfold err; ring,abs_mul,abs_of_pos hm] at h
  exact h

end Akita.CutDistance
