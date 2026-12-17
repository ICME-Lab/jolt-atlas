import Akita.ProductSlabs
import Akita.PublicFractions

/-! I0638. Keep independent root and endpoint checks on each slab.
The two occurrence terminals share the partition and the point. -/
namespace Akita.MixedSlabs
open Finset PackedForest ProductSlabs
open QuotientReads (weight)
variable {F : Type*} [Field F]

/--
id: F4353
from: [I0638, F0918, E04570]
keywords: [Gate calls, reflected triangle, half diagonal, address, padded height]

Every initial address and either proposed cap is a multiple of
the next block size. The last diagonal starts at a 512-head boundary.
-/
theorem divisors (b : ℕ) (lo : 4≤b) (hi : b≤10) :
    let n := (2:ℕ)^b
    let g := 1024*n
    let t := n*n/2
    let d := n/2
    (t ∣ g) ∧ (d ∣ t) ∧ (g ∣ 2^27) ∧ (g ∣ 2^28) ∧
    (512*d ∣ 84*g+448*t) ∧ (512*d ∣ 2^27) ∧
    84*g+448*t+448*d = 84*1024*n+224*n*(n+1) ∧
    84*g+448*t+448*d ≤ 323190784 := by
  interval_cases b <;> decide

/--
id: F4354
from: [I0638, F0919, F4353]
keywords: [slab split, aligned high address, tail placement, dyadic unit]

An aligned unit starting inside a slab fits. Its local high
address is the local element address divided by the unit size.
-/
theorem place (base start cap size : ℕ) (p : 0<size) (b : size ∣ base)
    (h : size ∣ start) (c : size ∣ cap) (lo : base≤start) (hi : start<base+cap) :
    let k := (start-base)/size
    base+size*k=start ∧ (k+1)*size≤cap ∧
    ∀ j<size, (start-base+j)/size=k ∧ (start-base+j)%size=j := by
  have d : size ∣ start-base := Nat.dvd_sub h b
  have e := Nat.mul_div_cancel' d
  have f := fits size (start-base) cap d c (by omega)
  dsimp only
  refine ⟨by omega,?_,?_⟩
  · rw [Nat.add_mul,one_mul,mul_comm,e]
    exact f
  · intro j hj
    generalize (start-base)/size = k at *
    rw [← e,add_comm, Nat.add_mul_div_left j k p, Nat.div_eq_of_lt hj,
        Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hj, zero_add]
    exact ⟨rfl,rfl⟩

/--
id: F4355
from: [I0638, F3847, F3848, F0922, F0929]
keywords: [key and weight, mixed occurrence, linear terminal, common point, product slabs]

Stitch both terminal vectors at a single fresh point with one tag
for the key and one for the weight. The tags are per slab.
-/
theorem joined (k w : ℕ → F) (x : List F) (ds : List ℕ) (g v : F)
    (order : ds.Pairwise (fun i j => j ≤ i)) (total : spanOf ds = 2^x.length) :
    g*QuotientReads.bind x k 0 + v*QuotientReads.bind x w 0 =
      ((calls x 0 ds).map (fun c => g*read k c + v*read w c)).sum := by
  rw [(repack k x ds order total).2,(repack w x ds order total).2]
  generalize calls x 0 ds = cs
  induction cs with
  | nil => simp
  | cons c cs ih =>
    simp only [List.map_cons,List.sum_cons,← ih]
    ring

/--
id: F4356
from: [I0638, F0920, F4353]
keywords: [diagonal labels, compressed equality, high block, shifted head index]

A 512-slot window with aligned start needs only nine low
coordinates and one fixed weight on the remaining high bits.
-/
theorem labels (x y : List F) (base j : ℕ) (nx : x.length=9) (hj : j<448) :
    weight (x++y) (512*base+j) = weight x j * weight y base := by
  simpa [nx] using factorWeight x y base j (by rw [nx]; omega)

/--
id: F4357
from: [I0638, F4355, F4168]
keywords: [advice shift, marked gap, affine bias, rank one, offset]

A marked gap shift accounts for its constant over precisely
the active rows and the labels assigned to this slab.
-/
theorem bias {I J : Type*} (s : Finset I) (t : Finset J) (a : I → F) (b : J → F)
    (lo hi : J → F) (base offset : F) :
    (∑ i ∈ s, ∑ j ∈ t, a i*b j*(lo j+base*hi j+offset)) =
    (∑ i ∈ s, a i)*((∑ j ∈ t, b j*(lo j+base*hi j))+offset*∑ j ∈ t, b j) := by
  rw [sum_mul]
  refine sum_congr rfl fun i _ => ?_
  rw [mul_sum,← sum_add_distrib,mul_sum]
  exact sum_congr rfl fun _ _ => by ring

/--
id: F4358
from: [I0638, F4295, F4296, F4355]
keywords: [occurrence padding, fraction sum, mixed poles, zero weight]

Removing or adding vacant sites preserves the fraction sum when
the denominators are nonzero. A vacant denominator needs a pole check.
-/
theorem vacant {I : Type*} [DecidableEq I] (s t : Finset I) (k w : I → F) (a b c : F)
    (sub : s ⊆ t) (zero : ∃ i ∈ s, k i=0) (nz : ∀ i ∈ s, a ≠ k i ∧ b ≠ k i) :
    let x := fun i => if i ∈ s then k i else 0
    let y := fun i => if i ∈ s then w i else 0
    (∏ i ∈ t, (a-x i)*(b-x i)) ≠ 0 ∧
    (∑ i ∈ t, ((c-x i)*y i)/((a-x i)*(b-x i))) =
    ∑ i ∈ s, ((c-k i)*w i)/((a-k i)*(b-k i)) := by
  refine ⟨(PublicFractions.pad s t k a b sub zero).mpr nz,?_⟩
  dsimp only
  rw [← sum_subset sub (f:=fun i =>
    (c-(if i ∈ s then k i else 0))*(if i ∈ s then w i else 0)/
    ((a-(if i ∈ s then k i else 0))*(b-(if i ∈ s then k i else 0)))) (by
      intro i _ hi; simp [hi])]
  exact sum_congr rfl fun i hi => by simp [hi]

/--
id: F4359
from: [I0638, F0923, E04571]
keywords: [ordinary zero, padded range product, truncation, tail factor]

The newly addressed planes are known ordinary zeros. A mark
on any of their entries would change this equation.
-/
theorem extended (x : ℕ → F) (z : F) (n r : ℕ)
    (vac : ∀ j < r, x (n+j)=0) :
    (∏ i ∈ range (n+r), (z-x i)) = (∏ i ∈ range n, (z-x i))*z^r := by
  rw [prod_range_add]
  congr 1
  have h : (∏ j ∈ range r, (z-x (n+j))) = ∏ _j ∈ range r, z :=
    prod_congr rfl fun j hj => by rw [vac j (mem_range.mp hj),sub_zero]
  simpa using h

/--
id: F4360
from: [I0638, F4359, F4321, E04571]
keywords: [histogram, dummy multiplicity, nonzero pole, characteristic product]

Correct the public side at a nonzero pole. No resampling or
division by a product of untrusted witness factors is needed.
-/
theorem cancel (x : ℕ → F) (z d y : F) (n r : ℕ)
    (vac : ∀ j < r, x (n+j)=0) (nz : z≠0) :
    (∏ i ∈ range (n+r), (z-x i))*d = y*z^r ↔ (∏ i ∈ range n, (z-x i))*d = y := by
  rw [extended x z n r vac,mul_right_comm]
  exact mul_left_inj' (pow_ne_zero r nz)

/--
id: F4361
from: [I0638, F0784, F4359]
keywords: [ordinary zero, masked terminal, known suffix, non-power-of-two support]

The longer terminal still reads only the old support, using
weights at the actual full point.
-/
theorem masked (v : List F) (x : ℕ → F) (n : ℕ)
    (le : n≤2^v.length) (outside : ∀ i, n ≤ i → i < 2^v.length → x i = 0) :
    QuotientReads.bind v x 0 = ∑ i ∈ range n, weight v i*x i := by
  rw [QuotientReads.dense]
  simp only [Nat.mul_zero,zero_add]
  symm
  apply sum_subset (range_mono le)
  intro i hi nmem
  rw [outside i (by simpa using nmem) (mem_range.mp hi),mul_zero]

def scal (d : ℕ) := 2 + ∑ j ∈ range d, (3*(j+1)+2)
def frac (d : ℕ) := 2 + (∑ j ∈ range d, (3*j+4)) + (3*d+2)

/--
id: F4362
from: [I0638, F1240, F1242, E04570]
keywords: [cubic messages, retained endpoints, root fields, trace size]

Charge all cubic messages and terminal pairs including the
last projected fraction leaf and both exposed roots.
-/
theorem wire (d : ℕ) :
    2*scal d=4+d*(3*d+7) ∧ 2*frac d=8+d*(3*d+11) := by
  induction d with
  | zero => simp [scal,frac]
  | succ d ih =>
    unfold scal frac at *
    rw [sum_range_succ,sum_range_succ]
    constructor <;> nlinarith [ih.1,ih.2]

/--
id: F4363
from: [I0638, F4362, E04570]
keywords: [full height, application messages, slab count, wire savings]

At full height the two alternatives save these byte counts
per lane, holding all unrelated application messages fixed.
-/
theorem price :
    let old := 7*scal 27+scal 26+4*frac 26+2*frac 25+frac 18
    16*old=269248 ∧
    16*(2*scal 29+2*frac 27+frac 26)+167120=16*old ∧
    16*(scal 30+frac 28+frac 26)+206016=16*old := by
  decide

/--
id: F4364
from: [I0638, F4353, E04571]
keywords: [accelerator workspace, signed offset, checkpoint depth, array bounds]

The largest individual word index and the six-field scratch count
fit a signed 32-bit index. The retained double heap must be widened.
-/
theorem memory (n m : ℕ) (hn : n≤2^30) (hm : m≤2^28) :
    n<2^31 ∧ 6*m<2^31 ∧ 16*(6*m)≤24*2^30 ∧ 16*(2*n)≤32*2^30 ∧
    2*(2^30:ℕ)≥2^31 := by omega

end Akita.MixedSlabs
