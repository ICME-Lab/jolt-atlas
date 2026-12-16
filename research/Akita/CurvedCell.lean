import Akita.RadiusPivot

/-! I0463. Two short words certify the signed output and the width
of a shifted quadratic rounding interval. -/
namespace Akita.CurvedCell
open SharedDivisor
abbrev P := RoundTie.P
abbrev B : ℤ := 65536
def tri (j : ℤ) := j*(j-1)/2
def cut (d A h : ℤ) := d*h - d/2 + tri (h-A)
def cell (x d A h : ℤ) := cut d A h ≤ x ∧ x < cut d A (h+1)
def top (d L : ℤ) := max 0 ((d-(B-L)+2046)/2047)

/--
id: F3171
from: [I0463, E03278, E03290, E03291]
keywords: [quadratic rounding, triangular number, integer evaluation, signed code]

The half-product in each threshold is an exact integer even
for negative displacements from the predictor. -/
theorem twice (j : ℤ) : 2*tri j=j*(j-1) := by
  have parity : j = 2*(j/2) ∨ j-1 = 2*(j/2) := by omega
  have div : 2 ∣ j*(j-1) := by
    rcases parity with e|e
    · exact dvd_mul_of_dvd_left ⟨_,e⟩ _
    · exact dvd_mul_of_dvd_right ⟨_,e⟩ _
  exact Int.mul_ediv_cancel' div

/--
id: F3172
from: [I0463, F3171, E03278, E03291]
keywords: [cell width, first difference, shifted quadratic, integer threshold]

Each extra output unit adds exactly one unit to the cell width. -/
theorem width (d A h : ℤ) : cut d A (h+1)=cut d A h + (d+h-A) := by
  unfold cut
  linarith only [twice (h+1-A),twice (h-A)]

/--
id: F3173
from: [I0463, F3171, F3172, E03278, E03290]
keywords: [strict threshold, uniqueness, lower tie, signed rounding]

Adjacent intervals have common endpoints. Above the minimum code
with positive width there are no second answers. -/
theorem ordered (d A h k : ℤ) (lo : 0<d+h-A) (hk : h≤k) :
    cut d A h ≤ cut d A k := by
  unfold cut
  have q : 0 ≤ (k-h)*(2*(d+h-A)+(k-h)-1) := by
    exact mul_nonneg (by omega) (by omega)
  linarith only [twice (h-A),twice (k-A),q]

/--
id: F3174
from: [I0463, F3172, F3173, E03290]
keywords: [signed quantizer, unique code, positive width, half-open interval]

A passing interval always has positive width, which suffices
for uniqueness even when the function has another algebraic branch. -/
theorem unique (d A h k x : ℤ) (u : cell x d A h) (v : cell x d A k) : h=k := by
  have w := width d A h
  have y := width d A k
  unfold cell at u v
  by_cases t : h<k
  · have := ordered d A (h+1) k (by omega) (by omega)
    omega
  by_cases t' : k<h
  · have := ordered d A (k+1) h (by omega) (by omega)
    omega
  omega

/--
id: F3175
from: [I0463, F3171, F3172, E03278, E03291]
keywords: [curvature error, normalized input, predictor, innovation, asymmetric rounding]

The two endpoints of the error depend on the square of h−A.
The parity term retains the direction of every tie. -/
theorem error (x d A h : ℤ) (ok : cell x d A h) :
    (h-A)*(h-A-1) - 2*(d/2) ≤ 2*(x-d*h) ∧
    2*(x-d*h) < (h-A+1)*(h-A)+2*d-2*(d/2) := by
  unfold cell cut at ok
  constructor <;> linarith only [ok.1,ok.2,twice (h-A),twice (h+1-A)]

/--
id: F3176
from: [I0463, F1749, F3048, E03281, E03289, E03291]
keywords: [adaptive stride, high limb, overlap, signed displacement, normalization]

For this parameter range a high digit from zero through 2047
is sufficient. If d fits with its margin, the stride vanishes. -/
theorem geometry (d L j : ℤ) (lim : 0≤L ∧ L≤16384) (hj : |j|≤L)
    (hd : L<d ∧ d≤2^25) :
    let C := top d L
    let M := d-2047*C+j
    0≤C ∧ C≤M ∧ 0<M ∧ M≤B ∧ (C=0 ↔ d≤B-L) := by
  dsimp only [top,B]
  rw [abs_le] at hj
  omega

/--
id: F3177
from: [I0463, F1749, F3049, F3172, F3176, E03278, E03281, E03291]
keywords: [overlapping intervals, virtual cells, quadratic rounding, range proof]

Two 16-bit virtual tests suffice in the narrow case. A single
additional 11-bit digit extends coverage through 2^25. -/
theorem cover (x d L A h : ℤ) (lim : 0≤L ∧ L≤16384) (hj : |h-A|≤L)
    (hd : L<d ∧ d≤2^25) :
    let C := top d L
    let M := d-2047*C+(h-A)
    cell x d A h ↔ ∃ k : ℤ, 0≤k ∧ k≤2047 ∧
      low B (x-cut d A h-C*k) ∧ low B (x-cut d A h-C*k+B-M) := by
  dsimp only
  obtain ⟨c0,c1,m0,m1,_⟩ := geometry d L (h-A) lim hj hd
  let C := top d L
  let M := d-2047*C+(h-A)
  have inner (y : ℤ) : low M y ↔ low B y ∧ low B (y+B-M) := by
    unfold low M C
    omega
  have outer : IntervalStride.enc M 2047 C (x-cut d A h) ↔ low (M+C*2047) (x-cut d A h) := by
    rcases c0.eq_or_lt with e|e
    · have cz : C=0 := e.symm
      simp only [IntervalStride.enc,cz,zero_mul,add_zero,sub_zero]
      exact ⟨fun ⟨_,_,_,q⟩ => q,fun q => ⟨0,le_rfl,by decide,q⟩⟩
    · exact IntervalStride.image _ _ _ _ (by decide) ⟨e,c1⟩
  have ok : cell x d A h ↔ low (M+C*2047) (x-cut d A h) := by
    unfold cell low M
    rw [width]
    omega
  rw [ok,←outer]
  exact exists_congr fun _ => and_congr_right fun _ => and_congr_right fun _ => inner _

/--
id: F3178
from: [I0463, F1758, F3050, E03278, E03291]
keywords: [field code, integer recovery, short words, predictor, Akita fp64]

Recover the code from the two authenticated words before trusting
its energy. No smallness assumption on the field code is needed. -/
theorem recover (y : ZMod P) (D A u v : ℤ)
    (du : 0≤D ∧ D≤B) (aa : |A|≤16384)
    (hu : low B u) (hv : low B v)
    (e : (v:ZMod P)=(u:ZMod P)+B-D-(y-A)) :
    ∃ h : ℤ, y=h ∧ |h|≤147455 ∧ h=u-v+B-D+A := by
  refine ⟨u-v+B-D+A,?_,?_,rfl⟩
  · push_cast
    linear_combination e
  · rw [abs_le] at aa ⊢
    unfold low B at *
    omega

/--
id: F3179
from: [I0463, F3171, F3176, F3177, F3178, F3050, E03277, E03281, E03291]
keywords: [integer lift, normalized residual, signed interval, Akita fp64]

After the energy and displacement bounds, the short digit
identities lift a raw input with up to 60 magnitude bits. -/
theorem lift (x d L A h : ℤ) (lim : 0≤L ∧ L≤16384) (hj : |h-A|≤L)
    (hd : L<d ∧ d≤2^25) (hx : |x|≤2^60) (hh : |h|≤16384) :
    let C := top d L
    let M := d-2047*C+(h-A)
    cell x d A h ↔ ∃ k u v : ℤ, 0≤k ∧ k≤2047 ∧ low B u ∧ low B v ∧
      (x : ZMod P)=((cut d A h+C*k+u : ℤ) : ZMod P) ∧ v=u+B-M := by
  have cc := cover x d L A h lim hj hd
  dsimp only at cc ⊢
  rw [cc]
  constructor
  · rintro ⟨k,k0,k1,hu,hv⟩
    refine ⟨k,_,_,k0,k1,hu,hv,?_,rfl⟩
    congr 1
    ring
  · rintro ⟨k,u,v,k0,k1,hu,hv,e,f⟩
    obtain ⟨c0,c1,_,m,_⟩ := geometry d L (h-A) lim hj hd
    have z : |d*h|≤(2:ℤ)^25*16384 := by
      rw [abs_mul,abs_of_nonneg (show 0≤d by omega)]
      exact mul_le_mul hd.2 hh (abs_nonneg _) (by decide)
    have b : |(h-A)*(h-A-1)|≤(16384:ℤ)*16385 := by
      rw [abs_mul]
      refine mul_le_mul (hj.trans lim.2) ?_ (abs_nonneg _) (by decide)
      rw [abs_le] at hj ⊢
      omega
    have t := twice (h-A)
    have ck : 0≤top d L*k ∧ top d L*k≤B*2047 :=
      ⟨mul_nonneg c0 k0,mul_le_mul (c1.trans m) k1 k0 (by decide)⟩
    rw [ZMod.intCast_eq_intCast_iff_dvd_sub] at e
    rw [abs_le] at hx z b
    unfold cut at e
    have u0 := hu.1
    have u1 := hu.2
    have eq := Int.eq_zero_of_dvd_of_natAbs_lt_natAbs e (by norm_num [P,RoundTie.P,B] at *; omega)
    have z' : x-cut d A h-top d L*k=u := by unfold cut; omega
    exact ⟨k,k0,k1,by rwa [z'],by rwa [z',←f]⟩

end Akita.CurvedCell
