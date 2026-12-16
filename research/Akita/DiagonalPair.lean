import Akita.SplitGate
import Akita.RouterRanges
import Akita.GuardedUpdate

/-! I0511. One pair at a time, even with a post-write dependency. -/
namespace Akita.DiagonalPair
open CoupledRounding

def pair (k m s d x y z u w : ℤ) :=
  box 65536 x ∧ box (256*k) y ∧ box 65536 z ∧
  m=65536*k*u+x+256*y ∧ s+256*d*u=16777216*w+y+256*z

/--
id: F3440
from: [I0511, F3011, F3013, F3437, E03599, E03603]
keywords: [instantaneous feedback, Gated DeltaNet, causal pair, diagonal divisibility, variable divisor]

Take the residue of the first numerator minus 256 times the pre-write
second. The resulting carry determines both the update and the middle digit.
-/
theorem existsPair (k m s d : ℤ) (hk : 0 < k) :
    ∃ x y z u w, pair k m s d x y z u w := by
  let x := (m-256*s)%65536
  let p := (m-256*s)/65536
  let v := s+256*p
  let u := v/(256*k)
  let y := v%(256*k)
  let c := d*u-p+k*u
  let w := c/65536
  let z := c%65536
  have h : x+65536*p=m-256*s := Int.emod_add_mul_ediv _ _
  have hy : y+256*k*u=v := Int.emod_add_mul_ediv _ _
  have hz : z+65536*w=c := Int.emod_add_mul_ediv _ _
  refine ⟨x,y,z,u,w,⟨Int.emod_nonneg _ (by decide),Int.emod_lt_of_pos _ (by decide)⟩,
    ⟨Int.emod_nonneg _ (by positivity),Int.emod_lt_of_pos _ (by positivity)⟩,
    ⟨Int.emod_nonneg _ (by decide),Int.emod_lt_of_pos _ (by decide)⟩,?_,?_⟩
  · unfold v at hy
    linear_combination -h-256*hy
  · unfold v at hy
    unfold c at hz
    linear_combination -hy-256*hz

/--
id: F3441
from: [I0511, F3009, F3012, F3013, F3440, E03603]
keywords: [unique coupled quotient, feedback, same position, short remainder]

Even the representation is unique. No bound on d is required here.
-/
theorem unique {k m s d x y z u w X Y Z U W : ℤ}
    (h : pair k m s d x y z u w) (g : pair k m s d X Y Z U W) :
    x=X ∧ y=Y ∧ z=Z ∧ u=U ∧ w=W := by
  obtain ⟨hx,hy,hz,hm,hs⟩ := h
  obtain ⟨gx,gy,gz,gm,gs⟩ := g
  have e : x=X+65536*((k+d)*(U-u)+z-Z+65536*(w-W)) := by
    linear_combination gm-hm+256*(hs-gs)
  have xx := (uniqueWord hx gx e).1
  have mid : y=Y+256*k*(U-u) := by
    have eq : 256*y=256*(Y+256*k*(U-u)) := by
      linear_combination gm-hm-xx
    omega
  obtain ⟨yy,uu⟩ := uniqueWord hy gy mid
  have ux : U=u := by omega
  subst U
  have last : z=Z+65536*(W-w) := by omega
  obtain ⟨zz,ww⟩ := uniqueWord hz gz last
  exact ⟨xx,yy,zz,rfl,by omega⟩

def first (k : ℤ) := 32768*k+32640
def second (k : ℤ) := 8388480+128*k

/--
id: F3442
from: [I0511, F3015, F3437, F3440, E03603]
keywords: [coupled residual, unequal alphabets, asymmetric error, negative tie]

The two centered errors have different radii.
-/
theorem errors {k m s d x y z u w : ℤ}
    (h : pair k (m+first k) (s+second k) d x y z u w) :
    |m-65536*k*u| ≤ first k ∧ |s+256*d*u-16777216*w| ≤ second k := by
  unfold pair box first second at *
  rw [abs_le,abs_le]
  omega

/--
id: F3443
from: [I0511, F3298, F3437, F3438, F3442, E03600, E03603]
keywords: [energy induction, scaled gate, innovation error, normalization, clock]

The two radii still pay at most a half in interpreted units.
-/
theorem allowance (k r M : ℝ) (hk : 1 ≤ k) (top : k ≤ 256)
    (hr : 0 ≤ r) (eq : r^2*k=256) (lo : 16842752 ≤ M) :
    r*(32768*k+32640) ≤ M/2 ∧ 8388480+128*k ≤ M/2 := by
  have a : (k+1)^2*256 ≤ 257^2*k := by
    nlinarith [mul_nonneg (sub_nonneg.mpr top) (by linarith : 0 ≤ 256*k-1)]
  have h : r*(k+1) ≤ 257 := by
    have sq : (r*(k+1))^2 ≤ (257:ℝ)^2 := by
      apply le_of_mul_le_mul_right _ (by linarith : 0 < k)
      calc
        _ = (k+1)^2*(r^2*k) := by ring
        _ ≤ _ := by rwa [eq]
    nlinarith
  constructor <;> linarith

/--
id: F3444
from: [I0511, F3014, F3197, F3424, F3438, F3442, E03595, E03603, E03606]
keywords: [causal lift, short response, post-write query, residue, Akita]

Use only the pre-write integer bound on the second equation.
The diagonal term contains the possibly dishonest current innovation.
-/
theorem lift (n a u x y z q c : ℤ) (hn : |n| ≤ 2^50)
    (ha : |a| ≤ 2^24) (hu : |u| ≤ 2*(2^38-2^26))
    (hx : box 65536 x) (hy : box 65536 y) (hz : |z| ≤ 2*(2^38-2^26))
    (hq : 0 ≤ q ∧ q ≤ 2^24) (hc : 0 ≤ c ∧ c ≤ 2^24)
    (e : ((n+a*u+c-x-256*y:ℤ):ZMod RoundTie.P) =
      (q:ZMod RoundTie.P)*(z:ZMod RoundTie.P)) :
    n+a*u+c=q*z+x+256*y := by
  have p : |a*u| ≤ 2^24*(2*(2^38-2^26)) := by
    rw [abs_mul]
    exact mul_le_mul ha hu (abs_nonneg _) (by norm_num)
  unfold box at hx hy
  rw [abs_le] at p hn
  have qe : ((Int.toNat q):ZMod RoundTie.P) = (q:ZMod RoundTie.P) := by
    rw [← Int.cast_natCast, Int.toNat_of_nonneg hq.1]
  have eq := WeakDivision.integer (P:=RoundTie.P) (Int.toNat q) (n+a*u+c-x-256*y) z
    (2^50+2^24*(2*(2^38-2^26))+2^25) _ hz
    (show |n+a*u+c-x-256*y| ≤ _ by rw [abs_le]; omega)
    (by unfold RoundTie.P; omega) (by rw [qe]; exact e)
  rw [Int.toNat_of_nonneg hq.1] at eq
  omega

/--
id: F3445
from: [I0511, F1670, F3440, E02109, E03604, E03605]
keywords: [complementary key, 16-bit range, Maverick router, three words, gated feedback]

The old router lemma handles a changing middle alphabet through two
keys in the same fixed table, even if the source began as a field value.
-/
theorem middle (k y v : ℤ) (hk : 1 ≤ k ∧ k ≤ 256)
    (hy : box 65536 y) (hv : box 65536 v)
    (link : ((y+v:ℤ):ZMod RoundTie.P)=((256*k-1:ℤ):ZMod RoundTie.P)) :
    box (256*k) y := by
  unfold box at *
  have h := RouterRanges.pair y v (256*k-1)
    (by unfold RouterRanges.small; omega) (by unfold RouterRanges.small; omega)
    (by unfold RouterRanges.small; omega) link
  omega

/--
id: F3446
from: [I0511, F1670, F2382, F3445, E03604, E03605]
keywords: [two poles, common histogram, reflected digit, public sum, variable alphabet]

At any pole the quadratic part of the middle leaf is identical.
-/
theorem product {F : Type*} [CommRing F] (p y s : F) :
    (p+y)*(p+(s-y)) = p^2+p*s+y*(s-y) := by ring

end Akita.DiagonalPair
