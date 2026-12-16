import Akita.DiagonalPair

/-! I0512. Redistribute the two radices without exposing future writes. -/
namespace Akita.PairClock
open CoupledRounding Readback DeltaEnergy Finset
noncomputable section

/--
id: F3447
from: [I0512, F2656, F3295, F3436, E03609]
keywords: [accumulator units, scaled key, state representation, Gated DeltaNet]

Normalize the direction and the accumulator in opposite ways.
-/
theorem read {I : Type*} [Fintype I] (h p : I → ℝ) (L M : ℝ) (hl : L ≠ 0) :
    dot (fun i => h i/L) (fun i => L*p i/M) = dot h p/M := by
  unfold dot
  rw [sum_div]
  apply sum_congr rfl
  intro i _
  rw [← mul_div_assoc]
  congr 1
  field_simp

/--
id: F3448
from: [I0512, F3295, F3436, F3447, E03600, E03607, E03609]
keywords: [state scale, diagonal feedback, moving denominator, current write]

A current accumulator term must produce the state update on the
interpreted key and the interpreted innovation, even if the divisor varies.
-/
theorem update (L M w h u r D : ℝ) (hl : L ≠ 0) (law : r^2*D=L^2*w) :
    L*(w*h*u)/M = (r*h/L)*(r*D*u/M) := by
  rw [← mul_div_assoc]
  congr 1
  apply mul_right_cancel₀ hl
  calc
    _ = L^2*w*h*u := by ring
    _ = r^2*D*h*u := by rw [law]
    _ = _ := by field_simp

def pair (a b k m s d x y z u w : ℤ) :=
  box (a*b) x ∧ box (b*k) y ∧ box (a*b) z ∧
  m=(a*b)*k*u+x+a*y ∧ s+b*d*u=(a*b)*b*w+y+b*z

/--
id: F3449
from: [I0512, F3011, F3013, F3440, E03603, E03607, E03608, E03610]
keywords: [asymmetric pair, shared alphabet, simultaneous decoding, diagonal multiple]

Existence is independent of the sizes of the numerators and diagonal.
-/
theorem decode (a b k m s d : ℤ) (ha : 0 < a) (hb : 0 < b) (hk : 0 < k) :
    ∃ x y z u w, pair a b k m s d x y z u w := by
  let x := (m-a*s)%(a*b)
  let p := (m-a*s)/(a*b)
  let v := s+b*p
  let u := v/(b*k)
  let y := v%(b*k)
  let c := d*u-p+k*u
  let w := c/(a*b)
  let z := c%(a*b)
  have h : x+a*b*p=m-a*s := Int.emod_add_mul_ediv _ _
  have hy : y+b*k*u=v := Int.emod_add_mul_ediv _ _
  have hz : z+a*b*w=c := Int.emod_add_mul_ediv _ _
  refine ⟨x,y,z,u,w,⟨Int.emod_nonneg _ (by positivity),Int.emod_lt_of_pos _ (by positivity)⟩,
    ⟨Int.emod_nonneg _ (by positivity),Int.emod_lt_of_pos _ (by positivity)⟩,
    ⟨Int.emod_nonneg _ (by positivity),Int.emod_lt_of_pos _ (by positivity)⟩,?_,?_⟩
  · unfold v at hy
    linear_combination -h-a*hy
  · unfold v at hy
    unfold c at hz
    linear_combination -hy-b*hz

/--
id: F3450
from: [I0512, F3009, F3441, F3449, E03603, E03607, E03610]
keywords: [ordered carry, variable alphabet, pair uniqueness, feedback]

The diagonal must contain a factor b. Then the lower residual
determines the carry at every positive factorization of the word.
-/
theorem unique {a b k m s d x y z u w X Y Z U W : ℤ}
    (ha : 0 < a) (hb : 0 < b)
    (h : pair a b k m s d x y z u w) (g : pair a b k m s d X Y Z U W) :
    x=X ∧ y=Y ∧ z=Z ∧ u=U ∧ w=W := by
  obtain ⟨hx,hy,hz,hm,hs⟩ := h
  obtain ⟨gx,gy,gz,gm,gs⟩ := g
  have e : x=X+a*b*((k+d)*(U-u)+z-Z+a*b*(w-W)) := by
    linear_combination gm-hm+a*(hs-gs)
  have xx := (uniqueWord hx gx e).1
  have mid : y=Y+b*k*(U-u) := by
    apply mul_left_cancel₀ ha.ne'
    linear_combination gm-hm-xx
  obtain ⟨yy,uu⟩ := uniqueWord hy gy mid
  have ux : U=u := by omega
  subst U
  have last : z=Z+a*b*(W-w) := by
    apply mul_left_cancel₀ hb.ne'
    linear_combination gs-hs-yy
  obtain ⟨zz,ww⟩ := uniqueWord hz gz last
  exact ⟨xx,yy,zz,rfl,by omega⟩

/--
id: F3451
from: [I0512, F3015, F3442, F3449, E03607, E03610]
keywords: [coupled rounding error, variable digit, centered numerator, sequential lift]

Bound the first output before claiming uniqueness of the pair.
The same inequality applies to the second digit equation.
-/
theorem localError (n p q c x y z : ℤ) (hp : 0 < p) (hx : box q x)
    (bound : 0 ≤ y ∧ p*y ≤ 2*c-q) (eq : n+c=z+x+p*y) :
    |n-z| ≤ c ∧ n-z < c := by
  unfold box at hx
  have h := mul_nonneg hp.le bound.1
  rw [abs_le]
  omega

/--
id: F3452
from: [I0512, F3437, F3443, F3451, E03602, E03607]
keywords: [25-bit innovation, 23-bit query, interpreted units, clock mantissa]

The 25 plus 23 orientation preserves the real half-unit allowance
even at the smallest admissible clock.
-/
theorem allowance (k r M : ℝ) (hk : 1 ≤ k) (top : k ≤ 256)
    (hr : 0 ≤ r) (eq : r^2*k=64) (lo : 16842752 ≤ M) :
    r*(65536*k+32512) ≤ M/2 ∧ 4194240+128*k ≤ M/2 := by
  have a : (k+1)^2*64 ≤ (257/2)^2*k := by
    nlinarith [mul_nonneg (sub_nonneg.mpr top) (by linarith : 0 ≤ 256*k-1)]
  have h : r*(k+1) ≤ 257/2 := by
    have sq : (r*(k+1))^2 ≤ (257/2:ℝ)^2 := by
      apply le_of_mul_le_mul_right _ (by linarith : 0 < k)
      calc
        _ = (k+1)^2*(r^2*k) := by ring
        _ ≤ _ := by rwa [eq]
    nlinarith
  constructor <;> linarith

/--
id: F3453
from: [I0512, F3016, F3446, F3449, E03603, E03604]
keywords: [paired residual, projection weights, virtual digit, middle word, linear terminal]

For outer evaluation weights p and b r only the two residuals and
a single extra read of the middle input are required.
-/
theorem endpoint {F : Type*} [CommRing F] (a b x y z p r : F) :
    p*x+b*r*z=p*(x+a*y)+r*(y+b*z)-(a*p+r)*y := by ring

end
end Akita.PairClock
