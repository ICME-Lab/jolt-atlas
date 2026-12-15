import Akita.GateIntervals
import Akita.VirtualLow

/-! I0262. A shared width bit for exact packed quotient clamps, and a
shorter public list for saturated gates. -/
namespace Akita.ClampStarts
open Finset
open GateIntervals (key scalar)
noncomputable section

def tail (a b : ℤ) : Prop :=
  (a = -16128 ∧ b = 1) ∨ (GateIntervals.tail a b ∧ b ≠ 1)
def central (g : ℤ) : Prop := -16640 ≤ g ∧ g < 16640
def row (ts : ℤ → ℤ) (a b s : ℤ) : Prop :=
  (central a ∧ b=0 ∧ s=ts (a-128)) ∨ (tail a b ∧ s=4095) ∨ (tail (-1-a) (-b) ∧ s=0)

/--
id: F1695
from: [I0262, F1686]
keywords: [SiLU plateau, signed scalar, affine range, saturation threshold]

Lowering the first base still keeps every admissible scalar on the plateau. -/
theorem right (a b t : ℤ) (h : tail a b) (ht : scalar t) :
    16640 ≤ a+b*(65536+t) ∧ a+b*(65536+t) < 4194304 := by
  rcases h with ⟨rfl,rfl⟩|⟨hp,_⟩
  · unfold scalar at ht
    omega
  have h0 := GateIntervals.right a b t hp ht
  omega

/--
id: F1696
from: [I0262, F1687, F1688]
keywords: [SiLU interval, overlap, transition point, affine block]

Switching to slope two at 82048 bridges the changed first interval. -/
theorem cover (g : ℤ) (h : 16640 ≤ g ∧ g < 4194304) :
    ∃ a b t, tail a b ∧ scalar t ∧ g = a+b*(65536+t) := by
  by_cases h1 : g < 82048
  · exact ⟨-16128,1,g-49408,Or.inl ⟨rfl,rfl⟩,by unfold scalar;omega,by omega⟩
  by_cases h2 : g < 97920
  · obtain ⟨a,t,ha,ht,e⟩ := GateIntervals.block g 2 (by unfold GateIntervals.slope;omega)
      (by norm_num [GateIntervals.base];omega)
    exact ⟨a,2,t,Or.inr ⟨ha,by decide⟩,ht,e⟩
  obtain ⟨a,b,t,ha,ht,e⟩ := GateIntervals.cover g (by omega)
  refine ⟨a,b,t,Or.inr ⟨ha,?_⟩,ht,e⟩
  rintro rfl
  unfold GateIntervals.tail at ha
  norm_num [GateIntervals.base] at ha
  unfold scalar at ht
  omega

/--
id: F1697
from: [I0262, F1696]
keywords: [complete gate representation, sign reflection, zero slope, wide clamp]

Both tails and every ordinary value admit at least one representation. -/
theorem complete (ts : ℤ → ℤ) (g : ℤ) (hg : -4194304 ≤ g ∧ g < 4194304) :
    ∃ a b s t, row ts a b s ∧ scalar t ∧ g = a+b*(65536+t) := by
  by_cases hi : 16640 ≤ g
  · obtain ⟨a,b,t,r,u,e⟩ := cover g ⟨hi,hg.2⟩
    exact ⟨a,b,4095,t,Or.inr (Or.inl ⟨r,rfl⟩),u,e⟩
  by_cases lo : g < -16640
  · obtain ⟨a,b,t,r,u,e⟩ := cover (-1-g) (by omega)
    refine ⟨-1-a,-b,0,t,Or.inr (Or.inr ⟨?_,rfl⟩),u,?_⟩
    · simpa using r
    · rw [neg_mul];omega
  exact ⟨g,0,ts (g-128),0,Or.inl ⟨by unfold central;omega,rfl,rfl⟩,
    by unfold scalar;omega,by ring⟩

/--
id: F1698
from: [I0262, F1695]
keywords: [SiLU plateaus, saturation correctness, upper and lower tails, gate soundness]

For a table with the two larger plateaus, every representation gives
the specified clamped SiLU output and respects the high-word range. -/
theorem valid (ts : ℤ → ℤ)
    (hn : ∀ x, -32640 ≤ x → x < -16768 → ts x = 0)
    (hp : ∀ x, 16512 ≤ x → x < 32640 → ts x = 4095)
    (a b s t g : ℤ) (h : row ts a b s) (ht : scalar t) (e : g = a+b*(65536+t)) :
    (-4194304 ≤ g ∧ g < 4194304) ∧ s = ts (key g) := by
  rcases h with ⟨hc,rfl,rfl⟩|⟨hr,rfl⟩|⟨hr,rfl⟩
  · unfold central at hc
    simp only [zero_mul,add_zero] at e
    have k : key g = a-128 := by unfold key;omega
    exact ⟨by omega,by rw [k]⟩
  · have hz := right a b t hr ht
    exact ⟨by omega,(hp (key g) (by unfold key;omega) (by unfold key;omega)).symm⟩
  · have hz := right (-1-a) (-b) t hr ht
    rw [neg_mul] at hz
    exact ⟨by omega,(hn (key g) (by unfold key;omega) (by unfold key;omega)).symm⟩


def clip (z : ℤ) := max (-2047) (min 2047 z)
def start (a j c : ℤ) : Prop :=
  c = clip a ∧ ((j=0 ∧ -2048 ≤ a ∧ a < 2048) ∨
    (j=1 ∧ a % 4 = 0 ∧ -32768 ≤ a ∧ a < 32640 ∧ (a < -2048 ∨ 2048 ≤ a)))
def residual (m j r : ℤ) : Prop := 0 ≤ r ∧ r < m*(1+3*j)

/--
id: F1699
from: [I0262]
keywords: [packed quotient, singleton, block of four, width bit, Euclidean remainder]

Each word in the admitted interval has a matching pair of table entries. -/
theorem represent (g m : ℤ) (hm : m=1 ∨ m=2048) (hg : -32768*m ≤ g ∧ g < 32640*m) :
    ∃ a j c r, start a j c ∧ residual m j r ∧ g = m*a+r := by
  by_cases mid : -2048 ≤ g/m ∧ g/m < 2048
  · refine ⟨g/m,0,clip (g/m),g-m*(g/m),⟨rfl,Or.inl ⟨rfl,mid⟩⟩,?_,by ring⟩
    unfold residual
    rcases hm with rfl|rfl <;> omega
  let a := 4*((g/m)/4)
  refine ⟨a,1,clip a,g-m*a,⟨rfl,Or.inr ⟨rfl,?_⟩⟩,?_,by ring⟩
  · unfold a
    rcases hm with rfl|rfl <;> omega
  · unfold residual a
    rcases hm with rfl|rfl <;> omega

/--
id: F1700
from: [I0262]
keywords: [clamp, signed floor, query, key, value, shared width]

The start and residual with one common width determine the clipped output
for every legal representation, including both negative endpoints. -/
theorem sound (g m a j c r : ℤ) (hm : m=1 ∨ m=2048)
    (ha : start a j c) (hr : residual m j r) (e : g=m*a+r) :
    (-32768*m ≤ g ∧ g < 32640*m) ∧ c = clip (g/m) := by
  obtain ⟨rfl,h⟩ := ha
  unfold residual at hr
  unfold clip
  rcases hm with rfl|rfl <;> omega

/--
id: F1701
from: [I0262]
keywords: [mismatched widths, saturation, typed residual, invalid clamp]

A singleton start and a residual from a wide block can predict a false result
if the two lookups use different flags. -/
theorem separate : start 0 0 0 ∧ residual 2048 1 2048 ∧ clip ((2048*0+2048)/2048) ≠ 0 := by
  norm_num [start,clip,residual]

/--
id: F1702
from: [I0262]
keywords: [rotary range, signed numerator, exact dot product, adjacent pair]

The same upper bound works for either coordinate of a rotated pair,
the no-rotation case, and an unrotated value product. -/
theorem numerator (a b x y : ℤ) (ha : |a| ≤ 4096) (hb : |b| ≤ 4096)
    (hx : |x| ≤ 42928701440) (hy : |y| ≤ 42928701440) :
    |a*x+b*y| ≤ 2^49 := by
  apply le_trans (abs_add_le _ _)
  rw [abs_mul,abs_mul]
  have h := mul_le_mul ha hx (abs_nonneg _) (by decide)
  have k := mul_le_mul hb hy (abs_nonneg _) (by decide)
  omega

/--
id: F1703
from: [I0262, F1614, F1615, F1700]
keywords: [rotary rounding, normalized low word, modular alias, signed quotient, exact clamp]

For the two measured families the virtual low condition determines
both the admitted quotient and the exact clipped integer. -/
theorem recover {F : Type*} [Field F] {p : ℕ} [CharP F p] (hp : 2^61 < p)
    (g m a j c r z t h b : ℤ) (hm : m=1 ∨ m=2048)
    (ha : start a j c) (hr : residual m j r) (e : g=m*a+r)
    (hz : |z| ≤ 2^49) (ht : 0 < t ∧ t ≤ 128) (scale : t*(2*h) = 131072*m)
    (hb : 0 ≤ b ∧ b < 131072) (eq : (t:F)*(z+h) = b+(131072:F)*g) :
    (-32768 ≤ (z+h)/(2*h) ∧ (z+h)/(2*h) ≤ 32639) ∧ c = clip ((z+h)/(2*h)) := by
  obtain ⟨hg,hc⟩ := sound g m a j c r hm ha hr e
  have prod : |t*z| ≤ 2^60 := by
    rw [abs_mul, abs_of_pos ht.1]
    exact le_trans (mul_le_mul ht.2 hz (abs_nonneg _) (by decide)) (by decide)
  have off : 0 ≤ t*h ∧ t*h ≤ 2^27 := by
    rw [mul_left_comm] at scale
    omega
  have key' : |131072*g| ≤ 2^58 := by rw [abs_le];omega
  have lift := VirtualLow.recover (F:=F) hp t z h 131072 m g b ht.1 scale prod off key' hb
    (by decide) (by simpa using eq : (t:F)*(z+h) = b+((131072:ℤ):F)*g)
  rw [lift]
  exact ⟨(VirtualLow.interval g m (by omega)).mp hg,hc⟩

/--
id: F1704
from: [I0262]
keywords: [copy correction, mask, inactive pairs, multilinear extension]

The last two of 32 pairs are the only ones with inactive second children.
Their combined weight does not depend on the low bit. -/
theorem mask {F : Type*} [Field F] (a b c d e : F) :
    1-((1-a)*b*c*d*e+a*b*c*d*e)=1-b*c*d*e := by ring

/--
id: F1705
from: [I0262]
keywords: [signed response, uint64 offsets, sparse shifts, clamp trace]

291 polynomials require widened source indexing. The signed response
still fits int32 even when all shifts choose a largest magnitude digit. -/
theorem response {I : Type*} (s : Finset I) (n : s.card ≤ 291*4*31)
    (x : I → ℤ) (hx : ∀ i ∈ s, |x i| ≤ 32768) :
    2^32 < (291:ℕ)*2^24 ∧ |∑ i ∈ s, x i| < 2^31 := by
  refine ⟨by decide,?_⟩
  calc
    _ ≤ ∑ i ∈ s, |x i| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ _i ∈ s, (32768:ℤ) := sum_le_sum hx
    _ < _ := by rw [sum_const,nsmul_eq_mul];omega

end
end Akita.ClampStarts
