import Akita.RatioBox

/-! I0696. Replace a rational scale without changing the two
signed endpoint decisions. The represented scale need not be reduced. -/
namespace Akita.NearComparison

def edges (a E h y : ℤ) :=
  (-a < 2*y ∨ -a = 2*y ∧ E*(2*h-1) ≤ 0) ∧
  (2*y < a ∨ 2*y = a ∧ 0 < E*(2*h+1))

def mark (a E h e : ℤ) :=
  e=0 ∨ a%2=0 ∧ ((e= -1 ∧ E*(2*h-1) ≤ 0) ∨ (e=1 ∧ 0 < E*(2*h+1)))

def core (a E h y : ℤ) := ∃ e, mark a E h e ∧ |2*(y-e)| < a

/--
id: F4892
from: [I0446, I0658, I0696, F3039, E04685, E04901, E04906]
keywords: [signed comparison, rational approximation, integer margin, equality case]

A cross product accurate to strictly less than one unit after
scaling preserves the sign of every nonzero short comparison.
The zero case depends only on the signed perturbation.
-/
theorem signs (L S b D t : ℤ) (hb : 0 < b) (bound : |t| < D)
    (eq : b*L=D*S-t) :
    (0 ≤ L ↔ 0 < S ∨ S=0 ∧ t ≤ 0) ∧ (L < 0 ↔ S < 0 ∨ S=0 ∧ 0 < t) := by
  have hd := (abs_nonneg _).trans_lt bound
  obtain ⟨lo,hi⟩ := abs_lt.mp bound
  have split : 0 ≤ L ↔ 0 < S ∨ S=0 ∧ t ≤ 0 := by
    rw [← mul_nonneg_iff_of_pos_left hb,eq]
    rcases lt_trichotomy S 0 with neg|zero|pos
    · have := mul_le_mul_of_nonneg_left (show S ≤ -1 by omega) hd.le
      constructor
      · intro a
        exfalso
        linarith only [lo,this,a]
      · omega
    · simp [zero]
    · have := mul_le_mul_of_nonneg_left (show 1 ≤ S by omega) hd.le
      exact iff_of_true (by linarith only [hi,this]) (Or.inl pos)
  exact ⟨split,by omega⟩

/--
id: F4893
from: [I0684, I0696, F4892, E04687, E04901]
keywords: [scale comparison, cross product error, odd threshold, short denominator]

The same error E works at every comparison z within a public cap.
There is no parity restriction on a or z.
-/
theorem compare (x z N D a b E M : ℤ) (hb : 0 < b)
    (eq : E=b*N-a*D) (cap : |z| ≤ M) (fit : M*|E| < D) :
    (0 ≤ 2*D*x-N*z ↔ 0 < 2*b*x-a*z ∨ 2*b*x-a*z=0 ∧ E*z ≤ 0) ∧
    (2*D*x-N*z < 0 ↔ 2*b*x-a*z < 0 ∨ 2*b*x-a*z=0 ∧ 0 < E*z) := by
  apply signs _ _ b D _ hb
  · rw [abs_mul,mul_comm]
    exact (mul_le_mul_of_nonneg_right cap (abs_nonneg _)).trans_lt fit
  · rw [eq]
    ring

/--
id: F4894
from: [I0446, I0684, I0696, F3039, F4893, E04901, E04906]
keywords: [nearest integer, half-up rounding, signed tie, exact transfer]

The lower endpoint is closed when its perturbation is nonpositive.
At the upper endpoint strict positivity is required.
-/
theorem nearest (x h N D a b E H : ℤ) (hn : 0 < N) (hb : 0 < b)
    (eq : E=b*N-a*D) (cap : |h| ≤ H) (fit : (2*H+1)*|E| < D) :
    RadiusCrossing.rn (D*x) N=h ↔ edges a E h (b*x-a*h) := by
  rw [RadiusCrossing.nearest _ _ _ hn]
  have t := abs_le.mp cap
  have low := (compare x (2*h-1) N D a b E _ hb eq (abs_le.mpr (by omega)) fit).1
  have high := (compare x (2*h+1) N D a b E _ hb eq (abs_le.mpr (by omega)) fit).2
  rw [show 2*D*x-N*(2*h-1)=2*(D*x-N*h)+N by ring,
    show 2*b*x-a*(2*h-1)=2*(b*x-a*h)+a by ring] at low
  rw [show 2*D*x-N*(2*h+1)=2*(D*x-N*h)-N by ring,
    show 2*b*x-a*(2*h+1)=2*(b*x-a*h)-a by ring] at high
  unfold edges
  omega

/--
id: F4895
from: [I0268, I0548, I0695, I0696, F4878, F4879, E04906]
keywords: [uniform strict core, endpoint labels, signed interval, even numerator]

One strict interval suffices in every coordinate. Moving it by
one at an admitted tie cannot cross the opposite endpoint.
-/
theorem translated (a E h y : ℤ) (ha : 0 < a) :
    edges a E h y ↔ core a E h y := by
  unfold edges core mark
  constructor
  · rintro ⟨l,r⟩
    by_cases left : 2*y= -a
    · exact ⟨-1,by omega,abs_lt.mpr (by omega)⟩
    by_cases right : 2*y=a
    · exact ⟨1,by omega,abs_lt.mpr (by omega)⟩
    exact ⟨0,Or.inl rfl,abs_lt.mpr (by omega)⟩
  · rintro ⟨e,ok,bd⟩
    rw [abs_lt] at bd
    omega

/--
id: F4896
from: [I0684, I0696, F4894, F4895, E04906]
keywords: [exact normalization, single strict interval, signed integer, direction label]

The short residual and joint label together give exactly the
nearest answer at N/D. An odd numerator needs only label zero.
-/
theorem exactCore (x h N D a b E H : ℤ) (hn : 0 < N) (ha : 0 < a) (hb : 0 < b)
    (eq : E=b*N-a*D) (cap : |h| ≤ H) (fit : (2*H+1)*|E| < D) :
    RadiusCrossing.rn (D*x) N=h ↔ core a E h (b*x-a*h) :=
  (nearest _ _ _ _ _ _ _ _ hn hb eq cap fit).trans (translated _ _ _ _ ha)

/--
id: F4897
from: [I0268, I0548, I0696, F1749, F3687, F4895, E04906]
keywords: [uniform residual, power-of-two bank, odd length, exact endpoint]

The strict core is a single odd-length ordinary interval for each
row. Its length is a for odd a and a minus one for even a.
-/
theorem width (y a : ℤ) :
    |2*y| < a ↔ 0 ≤ y+(a-1)/2 ∧ y+(a-1)/2 < 2*((a-1)/2)+1 := by
  rw [abs_lt]
  omega

end Akita.NearComparison
