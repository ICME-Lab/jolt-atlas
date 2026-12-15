import Akita.ProductLeaves
import Akita.StageProduct

/-! I0198. Three rounds on eight adjacent pairs. A face contains
four pairs in the same low-coordinate order as ProductLeaves. -/
namespace Akita.WarpGrid
open Finset LowProjection TreeEndpoints WeightedRound ProductLeaves
variable {F I : Type*} [Field F]

structure Face (R : Type*) where
  a : R × R
  b : R × R
  c : R × R
  d : R × R

def project (p : Face F) (r t : F) :=
  line t (line r p.a p.b) (line r p.c p.d)

def step (p : Face F) (z x y r t : F) :=
  let u := mix y (prod z p.a) (prod z p.c)
  let v := mix y (prod z p.b) (prod z p.d)
  let w := update x ((1-x)*u+x*v) (v-u) (mix y (bend p.a p.b) (bend p.c p.d)) r
  update y w (quad r (delta z p.a p.c) (delta z p.b p.d) (bend p.c p.d - bend p.a p.b))
    (quad r (bend p.a p.c) (bend p.b p.d) (mixed p.a p.b p.c p.d)) t

/--
id: F1275
from: [I0198, F0835]
keywords: [sumcheck, product tree, finite differences, face]

Two sequential weighted updates on a four-pair face give the product of the two interpolated shifted leaves.
-/
theorem faceResult (p : Face F) (z x y r t : F) :
    step p z x y r t = prod z (project p r t) :=
  ProductLeaves.finish z x y r t p.a p.b p.c p.d

/--
id: F1276
from: [I0198]
keywords: [round batching, weighted sumcheck, challenge order]

A Boolean average commutes with the update if claims, slopes and curvatures all carry the same old weight.
-/
theorem combine (v x a b d e k h r : F) :
    mix v (update x a d k r) (update x b e h r) =
      update x (mix v a b) (mix v d e) (mix v k h) r := by
  unfold update mix
  ring

def along (p : Face F) (z r : F) :=
  quad r (delta z p.a p.c) (delta z p.b p.d) (bend p.c p.d - bend p.a p.b)

def curve (p : Face F) (r : F) :=
  quad r (bend p.a p.c) (bend p.b p.d) (mixed p.a p.b p.c p.d)

def thirdSlope (p q : Face F) (z r t : F) :=
  let lo := quad r (delta z p.a q.a) (delta z p.b q.b) (bend q.a q.b - bend p.a p.b)
  lo + t * (along q z r - along p z r) + t*(t-1) * (curve q r - curve p r)

/--
id: F1277
from: [I0198, F0830, F0832, F0833]
keywords: [third round, product difference, common shift, slope]

Two extra shifted differences at the first row of the two faces suffice for the third slope given their existing low-coordinate grids.
-/
theorem difference (p q : Face F) (z r t : F) :
    thirdSlope p q z r t = prod z (project q r t) - prod z (project p r t) := by
  unfold thirdSlope project along curve
  rw [shifted z t,shifted z t,← ProductLeaves.slope,← ProductLeaves.slope,
    ← ProductLeaves.slope,← ProductLeaves.leading,← ProductLeaves.leading]
  unfold quad
  ring

def sub (a b : F × F) : F × F := (b.1 - a.1, b.2 - a.2)

def deltas (p q : Face F) : Face F := ⟨sub p.a q.a, sub p.b q.b, sub p.c q.c, sub p.d q.d⟩

/--
id: F1278
from: [I0198]
keywords: [affine interpolation, signed difference]

The interpolation of two differences is the difference of two interpolations in the corresponding order.
-/
theorem subLine (r : F) (a b c d : F × F) :
    line r (sub a c) (sub b d) = sub (line r a b) (line r c d) := by
  apply Prod.ext <;> simp only [sub,line,mix] <;> ring

/--
id: F1279
from: [I0198, F1278]
keywords: [finite difference, bilinear interpolation]

The two low coordinates of a face commute with taking a difference across the high coordinate.
-/
theorem subFace (p q : Face F) (r t : F) :
    project (deltas p q) r t = sub (project p r t) (project q r t) := by
  simp only [project,deltas,subLine]

def raw (p : Face F) (r t : F) :=
  quad t (quad r (p.a.1*p.a.2) (p.b.1*p.b.2) (bend p.a p.b))
    (quad r (p.c.1*p.c.2) (p.d.1*p.d.2) (bend p.c p.d)) (curve p r)

/--
id: F1280
from: [I0198, F0830, F0833]
keywords: [unshifted grid, interpolation, curvature]

A product on an unshifted face needs four corner products, four edge curvatures and one mixed curvature.
-/
theorem direct (p : Face F) (r t : F) :
    raw p r t = prod 0 (project p r t) := by
  unfold raw project curve
  rw [shifted (0:F) t, shifted (0:F) r, shifted (0:F) r, ProductLeaves.leading]
  simp [prod]

/--
id: F1281
from: [I0198, F1279, F1280]
keywords: [third round, leading coefficient, signed grid]

The curvature at the last coordinate is the unshifted product on the face of differences.
-/
theorem thirdLeading (p q : Face F) (r t : F) :
    raw (deltas p q) r t = bend (project p r t) (project q r t) := by
  rw [direct,subFace]
  simp [prod,sub,bend]
  ring

/--
id: F1282
from: [I0198, F0830, F1275, F1277, F1281]
keywords: [weighted sumcheck, affine interpolation, three rounds]

The three updates with arbitrary old and new coordinates recover the product of the folded pair. No equality weight is inverted.
-/
theorem third (p q : Face F) (z x y v r t u : F) :
    update v (mix v (step p z x y r t) (step q z x y r t))
        (thirdSlope p q z r t) (raw (deltas p q) r t) u =
    prod z (line u (project p r t) (project q r t)) := by
  rw [faceResult, faceResult, difference, thirdLeading, shifted z u]
  unfold update mix quad
  ring

/--
id: F1283
from: [I0198, F1282]
keywords: [heterogeneous shifts, split equality, suffix weights]

The final update works on a weighted sum of tiles with individual shifts fixed within each tile.
-/
theorem whole (s : Finset I) (w z : I → F) (p q : I → Face F) (x y v r t u : F) :
    update v (∑ i ∈ s, w i * mix v (step (p i) (z i) x y r t) (step (q i) (z i) x y r t))
      (∑ i ∈ s, w i * thirdSlope (p i) (q i) (z i) r t)
      (∑ i ∈ s, w i * raw (deltas (p i) (q i)) r t) u =
      ∑ i ∈ s, w i * prod (z i) (line u (project (p i) r t) (project (q i) r t)) := by
  simp only [update, mul_sum, ← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  rw [← third (p i) (q i) (z i) x y v]
  unfold update
  ring

/--
id: F1284
from: [I0198]
keywords: [Boolean average, interpolation, counterexample]

Evaluating a product at a future old weight in place of taking its Boolean average can introduce a false curvature.
-/
theorem noEarlyCurvature :
    let a : ℚ × ℚ := (0,0)
    let b : ℚ × ℚ := (1,1)
    mix 2 (prod 0 a) (prod 0 b) ≠ prod 0 (line 2 a b) := by
  norm_num [mix,prod,line]

/--
id: F1285
from: [I0198, F0836]
keywords: [delayed shift, table restoration, mixed precision]

One eight-word dot product reconstructs each shifted extension value after the third draw.
-/
theorem restore (z r t u a b c d e f g h : F) :
    mix u (mix t (mix r (z-a) (z-b)) (mix r (z-c) (z-d)))
           (mix t (mix r (z-e) (z-f)) (mix r (z-g) (z-h))) =
    z - ((1-u)*((1-r)*(1-t)*a+r*(1-t)*b+(1-r)*t*c+r*t*d) +
      u*((1-r)*(1-t)*e+r*(1-t)*f+(1-r)*t*g+r*t*h)) := by
  rw [ProductLeaves.restore, ProductLeaves.restore]
  unfold mix
  ring

/--
id: F1286
from: [I0198]
keywords: [16-bit words, finite difference, signed magnitude]

A mixed difference of four differences of unsigned words has absolute value at most 262,140.
-/
theorem signed (a b c d : ℤ)
    (ha : |a| ≤ 65535) (hb : |b| ≤ 65535)
    (hc : |c| ≤ 65535) (hd : |d| ≤ 65535) :
    |(d-c)-(b-a)| ≤ 262140 := by
  simp only [abs_le] at *
  omega

/--
id: F1287
from: [I0198]
keywords: [signed products, integer bound, 36 bits]

The product of two bounded mixed differences fits in 36 magnitude bits.
-/
theorem term (a b : ℤ) (ha : |a| ≤ 262140) (hb : |b| ≤ 262140) :
    |a*b| < 2^36 := by
  rw [abs_mul]
  exact lt_of_le_of_lt (mul_le_mul ha hb (abs_nonneg _) (by decide)) (by decide)

/--
id: F1288
from: [I0198, F0817]
keywords: [split equality, wide accumulator, signed magnitude]

A sum of up to 1,024 products of a 64-bit coordinate and a signed statistic of magnitude below 2³⁶ fits in a signed 128-bit accumulator.
-/
theorem accumulate (s : Finset I) (w a : I → ℤ) (n : s.card ≤ 1024)
    (hw : ∀ i ∈ s, |w i| < 2^64) (ha : ∀ i ∈ s, |a i| < 2^36) :
    |∑ i ∈ s, w i * a i| < 2^127 :=
  EnergyWindow.lane s w a n hw (fun i hi => lt_trans (ha i hi) (by decide))

/--
id: F1289
from: [I0198]
keywords: [CUDA, aligned access, sector]

All bytes in an aligned group of 16 consecutive two-byte words have the same 32-byte sector index.
-/
theorem aligned (k j : ℕ) (h : j < 16) :
    (2*(16*k+j))/32 = k ∧ (2*(16*k+j)+1)/32 = k := by
  omega

/--
id: F1290
from: [I0198]
keywords: [warp, integer statistics, ternary grid]

Both the ternary basis count and the two-face decomposition give 31 statistics per 32 input bytes.
-/
theorem lanes :
    3^3 - 2^3 + 2*(2^3-2) = 31 ∧ 2*9+2*2+9 = 31 ∧ 16*2 = 32 := by
  decide

/--
id: F1291
from: [I0198]
keywords: [Qwen3-0.6B, memory traffic, short witness]

On the padded residual and packed attention shapes the extra statistics and the removable intermediate write and read have different sizes. This counts logical array traffic.
-/
theorem dimensions :
    let n : ℕ := 2^28 + 28*(200*128*1024 + 8*1024*1024)
    n = 1237319680 ∧ n/16*31 = 2397306880 ∧ n/8*9 = 1391984640 ∧
    2*16*(n/4) = 9898557440 ∧ 2*n = 2474639360 := by
  decide

end Akita.WarpGrid
