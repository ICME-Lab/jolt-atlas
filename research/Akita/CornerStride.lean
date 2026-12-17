import Akita.PrimeKeys

/-! I0550. A partially occupied highest row changes the two coefficients
of the attained span without losing a single valid address. -/
namespace Akita.CornerStride
open SharedDivisor RectangularStride
noncomputable section

def shape (a b c i k : ℤ) : Prop :=
  low a i ∧ 0 ≤ k ∧ k ≤ b ∧ (k=b → i ≤ c)

def admissible (a b c u v : ℤ) : Prop :=
  2 ≤ a ∧ a ≤ 256 ∧ 2 ≤ b ∧ b < 256 ∧ 0 ≤ c ∧ c < a ∧ c*u+b*v=1 ∧
  (a*b+c)*((a-1-c)*b+c) ≤ (c+1)*65536

/--
id: F3704
from: [I0550, F3687, E03850, E03852]
keywords: [missing corner, truncated rectangle, overlapping strides, last endpoint]

The shortened last row must touch the preceding union and reach
at least its upper endpoint. Zero strides are allowed.
-/
theorem cover (a b c C T W x : ℤ) (ha : 2 ≤ a) (hb : 2 ≤ b) (hc : 0 ≤ c ∧ c < a)
    (hC : 0 ≤ C ∧ C ≤ W) (hT : (a-1-c)*C ≤ T ∧ T ≤ W+(a-1)*C) :
    (∃ i k, shape a b c i k ∧ low W (x-T*k-C*i)) ↔ low (W+c*C+b*T) x := by
  have pos : 0 ≤ T := le_trans (mul_nonneg (by omega) hC.1) hT.1
  have prev := bank (W+(a-1)*C) b T x (by omega) ⟨pos,hT.2⟩
  have last := bank W (c+1) C (x-T*b) (by omega) hC
  rw [show c+1-1=c by omega] at last
  have endpt : W+(a-1)*C+(b-1)*T ≤ W+c*C+b*T := by linarith only [hT.1]
  have join : T*b ≤ W+(a-1)*C+(b-1)*T := by linarith only [hT.2]
  have base := mul_nonneg (show 0 ≤ b by omega) pos
  constructor
  · rintro ⟨i,k,⟨hi,hk,up,short⟩,l⟩
    by_cases z : k=b
    · subst k
      have t := last.mp ⟨i,⟨hi.1,by have := short rfl;omega⟩,l⟩
      rw [mul_comm T b] at t
      unfold low at *
      omega
    · have t := prev.mp ⟨k,⟨hk,by omega⟩,(bank W a C _ (by omega) hC).mp ⟨i,hi,l⟩⟩
      unfold low at *
      omega
  · intro h
    by_cases y : x < W+(a-1)*C+(b-1)*T
    · obtain ⟨k,hk,t⟩ := prev.mpr ⟨h.1,y⟩
      obtain ⟨i,hi,l⟩ := (bank W a C _ (by omega) hC).mpr t
      exact ⟨i,k,⟨hi,hk.1,hk.2.le,fun eq => (hk.2.ne eq).elim⟩,l⟩
    · have t : low (W+c*C) (x-T*b) := by
        have hx := h.2
        rw [mul_comm b T] at hx
        unfold low
        omega
      obtain ⟨i,hi,l⟩ := last.mpr t
      unfold low at hi
      exact ⟨i,b,⟨⟨hi.1,by omega⟩,by omega,le_rfl,fun _ => by omega⟩,l⟩

/--
id: F3705
from: [I0550, F3689, E03850, E03852]
keywords: [coprime stride, ceiling, Euclidean division, residue representative]

Find a first stride in a half-open band of length b. The Bezout
identity then determines the second stride exactly.
-/
theorem choose (L S b c u v : ℤ) (hl : 0 < L) (hb : 0 < b) (inv : c*u+b*v=1) :
    ∃ C T, S ≤ L*C ∧ L*C < S+L*b ∧ c*C+b*T=S := by
  let w := S+L-1
  let h := w/L
  let z := S-c*h
  let r := (z*u)%b
  have lo : S ≤ L*h ∧ L*h < S+L := by
    have e : L*h = S+L-1 - w%L := by rw [Int.emod_def]; unfold w h;ring
    have l := Int.emod_nonneg w hl.ne'
    have t := Int.emod_lt_of_pos w hl
    omega
  have hr : 0 ≤ r ∧ r < b := ⟨Int.emod_nonneg _ hb.ne',Int.emod_lt_of_pos _ hb⟩
  refine ⟨h+r,z*v+c*((z*u)/b),?_,?_,?_⟩
  · linarith only [lo.1,mul_nonneg hl.le hr.1]
  · linarith only [lo.2,mul_le_mul_of_nonneg_left (show r+1 ≤ b by omega) hl.le]
  · have a := congrArg (fun t : ℤ => z*t) inv
    have e : r=z*u-b*((z*u)/b) := Int.emod_def _ _
    rw [e]
    change c*(h+_) + b*_ = S
    dsimp only at a
    have t : S=z+c*h := by unfold z;ring
    linear_combination a + (-1)*t

/--
id: F3706
from: [I0550, F3705, E03852, E03859]
keywords: [upper slack, lower slack, attainable width, interval union]

The near-top condition only costs (ab+c)b units of width.
-/
theorem strides (a b c u v W S : ℤ) (ok : admissible a b c u v)
    (hs : 65536 ≤ S ∧ S ≤ (a*b+c)*(W-b)) :
    ∃ C T, 0 ≤ C ∧ C ≤ W ∧ (a-1-c)*C ≤ T ∧ T ≤ W+(a-1)*C ∧ c*C+b*T=S := by
  obtain ⟨ha,_,hb,_,hc,lt,inv,size⟩ := ok
  let L := a*b+c
  let G := (a-1-c)*b+c
  have lp : 0 < L := by unfold L;nlinarith
  have bp : 0 < b := by omega
  have gp : 0 ≤ G := add_nonneg (mul_nonneg (by omega) bp.le) hc
  obtain ⟨C,T,l,r,eq⟩ := choose L S b c u v lp bp inv
  have s : S ≤ L*(W-b) := hs.2
  have upper : C ≤ W := le_of_mul_le_mul_left (by linarith only [r,s]) lp
  have pos : 0 ≤ C := le_of_mul_le_mul_left (by linarith only [l,hs.1]) lp
  have bound : L*G ≤ (c+1)*S :=
    le_trans size (mul_le_mul_of_nonneg_left hs.1 (by omega))
  have g : G*C ≤ S := by
    have p := mul_le_mul_of_nonneg_left r.le gp
    have t := mul_le_mul_of_nonneg_left bound bp.le
    apply le_of_mul_le_mul_left _ lp
    have diff : L=G+(c+1)*b := by unfold L G;ring
    rw [diff] at p t ⊢
    linarith only [p,t]
  refine ⟨C,T,pos,upper,le_of_mul_le_mul_left ?_ bp,le_of_mul_le_mul_left ?_ bp,eq⟩
  · unfold G at g
    linarith only [g,eq]
  · unfold L at l
    linarith only [l,eq,mul_le_mul_of_nonneg_left upper bp.le]

/--
id: F3707
from: [I0550, F3687, F3704, F3706, E03852, E03859]
keywords: [low word, direction refinement, variable denominator, bounded coefficients]

Combine the inner full words with the truncated high addresses
for every divisor satisfying the two span margins.
-/
theorem band (a b c u v N e d : ℤ) (ok : admissible a b c u v)
    (hn : 1 ≤ N) (he : 0 ≤ e ∧ e ≤ 65536)
    (hs : 65536 ≤ d-(65536+(N-1)*e) ∧
      d-(65536+(N-1)*e) ≤ (a*b+c)*(65536+(N-1)*e-b)) :
    ∃ C T, ∀ x, (∃ i k, shape a b c i k ∧
      ∃ z, low N z ∧ low 65536 (x-T*k-C*i-e*z)) ↔ low d x := by
  let W := 65536+(N-1)*e
  obtain ⟨C,T,p,q,r,s,t⟩ := strides a b c u v W (d-W) ok hs
  obtain ⟨ha,_,hb,_,hc,lt,_,_⟩ := ok
  refine ⟨C,T,fun x => ?_⟩
  simp only [bank 65536 N e _ hn he]
  exact (cover a b c C T W x ha hb ⟨hc,lt⟩ ⟨p,q⟩ ⟨r,s⟩).trans
    (by rw [show W+c*C+b*T=d by omega])

/--
id: F3708
from: [I0550, F3687, F3704, E03850, E03852]
keywords: [mixed radix, maximal stride, ordinary ladder, top band]

The full monotone radix realizes the original upper band exactly.
-/
theorem top (a b c u v N e x : ℤ) (ok : admissible a b c u v)
    (hn : 1 ≤ N) (he : 0 < e ∧ e ≤ 65536) :
    (∃ i k, shape a b c i k ∧
      ∃ z, low N z ∧ low 65536 (x-a*(N*e)*k-N*e*i-e*z)) ↔
      low (65536+((a*b+c+1)*N-1)*e) x := by
  obtain ⟨ha,_,hb,_,hc,lt,_,_⟩ := ok
  have pos : 0 ≤ N*e := by nlinarith
  have l : (a-1-c)*(N*e) ≤ a*(N*e) :=
    mul_le_mul_of_nonneg_right (by omega) pos
  simp only [bank 65536 N e _ hn ⟨he.1.le,he.2⟩]
  rw [cover _ _ _ _ _ _ _ ha hb ⟨hc,lt⟩ ⟨pos,by linarith⟩ ⟨l,by linarith⟩]
  ring_nf

/--
id: F3709
from: [I0550, F3691, F3704, E03848, E03849, E03850]
keywords: [short interval, affine restriction, corner avoidance, binary digit]

Two adjacent rows below the truncated row encode the binary range.
-/
theorem tiny (a b c m k d x : ℤ) (hm : 0<m ∧ m<a ∧ a≤2*m)
    (hk : 0≤k ∧ k+1<b) (hd : 65536≤d ∧ d≤131072) :
    (∃ t, shape a b c (m*t) (t+k) ∧ low 65536 (x-(d-65536)*t)) ↔ low d x := by
  have h := bank 65536 2 (d-65536) x (by decide) ⟨by omega,by omega⟩
  rw [show 65536+(2-1)*(d-65536)=d by omega] at h
  rw [← h]
  refine exists_congr fun t => and_congr ?_ Iff.rfl
  constructor
  · rintro ⟨⟨z,l⟩,_⟩
    unfold low
    exact ⟨le_of_mul_le_mul_left (by simpa using z) hm.1,
      lt_of_mul_lt_mul_left (by linarith) hm.1.le⟩
  · rintro ⟨s,l⟩
    have : t=0 ∨ t=1 := by omega
    rcases this with rfl|rfl <;> unfold shape low <;> simp only [mul_zero,mul_one] <;> omega

/--
id: F3710
from: [I0550, F3706, F3707, F3708, E03850, E03852, E03859]
keywords: [small rectangles, one missing point, signed refinement, 61, dictionary]

The eight dyadic sizes and the odd alternative all meet the shape
conditions. Columns in the application still need their own bounds.
-/
theorem examples :
    admissible 128 255 127 (-2) 1 ∧ admissible 145 112 143 47 (-60) ∧
    admissible 64 127 63 (-2) 1 ∧ admissible 32 127 31 41 (-10) ∧
    admissible 32 63 31 (-2) 1 ∧ admissible 25 40 23 7 (-4) ∧
    admissible 16 31 15 (-2) 1 ∧ admissible 8 31 7 9 (-2) ∧
    admissible 18 59 11 (-16) 3 := by
  norm_num [admissible]

/--
id: F3711
from: [I0550, F3688, F3707, F3710, E03857, E03859]
keywords: [prime refinement, unrestricted divisors, indexed residual, nearest division]

At 61 the larger alphabet removes all congruence conditions through
the six-bit word threshold, except for tiny rows handled separately.
-/
theorem odd (N d : ℤ) (hn : 1 ≤ N) (min : N=1 ∨ 65536 ≤ N ∧ 4*N<d)
    (hd : 131072 ≤ d ∧ d ≤ 1024*(65536*N)) :
    ∃ e C T, 0 ≤ e ∧ e ≤ 65536 ∧
      ∀ x, (∃ i k, shape 18 59 11 i k ∧ ∃ z, low N z ∧ low 65536 (x-T*k-C*i-e*z)) ↔
        low d x := by
  obtain ⟨_,_,_,_,_,_,_,_,ok⟩ := examples
  obtain ⟨e,l,h,p,t⟩ := width 1024 N d (by decide) min hd
  have w : 65536 ≤ 65536+(N-1)*e := by nlinarith
  obtain ⟨C,T,x⟩ := band _ _ _ _ _ N e d ok hn ⟨l,h⟩ ⟨by omega,by omega⟩
  exact ⟨e,C,T,l,h,x⟩

end
end Akita.CornerStride
