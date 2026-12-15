import Akita.StateLink
import Akita.BinaryTrace

/-! I0261. Exact affine cover for the admitted wide gate, conditional on
two plateaus of the fixed public SiLU table. -/
namespace Akita.GateIntervals
open Finset Suffix Tagged RowCheck
noncomputable section

def base (b : ℤ) : ℤ := if b = 43 then -27264 else -256
def slope (b : ℤ) : Prop := b=1 ∨ b=2 ∨ b=4 ∨ b=8 ∨ b=16 ∨ b=32 ∨ b=43
def tail (a b : ℤ) : Prop := slope b ∧ base b ≤ a ∧ a < base b + b
def scalar (t : ℤ) : Prop := -32768 ≤ t ∧ t < 32640
def central (g : ℤ) : Prop := -32512 ≤ g ∧ g < 32512
def key (g : ℤ) : ℤ := 256 * max (-127) (min 127 (g / 256)) + g % 256 - 128
def row (ts : ℤ → ℤ) (a b s : ℤ) : Prop :=
  (central a ∧ b=0 ∧ s=ts (a-128)) ∨ (tail a b ∧ s=4095) ∨ (tail (-1-a) (-b) ∧ s=0)

/--
id: F1685
from: [I0261]
keywords: [wide gate, balanced low byte, high clamp, offset, signed domain]

The balanced low digit of the unshifted gate word is g % 256 − 128. -/
theorem balanced (g : ℤ) :
    ((-4194304 ≤ g ∧ g < 4194304) ↔ (-16384 ≤ g / 256 ∧ g / 256 < 16384)) ∧
    g-128 = 256*(g/256) + g%256-128 ∧ -128 ≤ g%256-128 ∧ g%256-128 ≤ 127 := by
  omega

/--
id: F1686
from: [I0261]
keywords: [positive saturation, affine intervals, bounded slope, right endpoint]

Every admissible tail row and every allowed scalar stay within the upper tail. -/
theorem right (a b t : ℤ) (h : tail a b) (ht : scalar t) :
    32512 ≤ a+b*(65536+t) ∧ a+b*(65536+t) < 4194304 := by
  obtain ⟨h1,h2,h3⟩ := h
  unfold scalar at ht
  rcases h1 with rfl|rfl|rfl|rfl|rfl|rfl|rfl <;> norm_num [base] at h2 h3 <;> omega

/--
id: F1687
from: [I0261]
keywords: [residue class, block decomposition, signed auxiliary, interval coverage]

The B consecutive starting values cover every integer in the interval. -/
theorem block (g b : ℤ) (h : slope b)
    (hc : base b + 32768*b ≤ g ∧ g < base b + 98176*b) :
    ∃ a t, tail a b ∧ scalar t ∧ g = a+b*(65536+t) := by
  have pos : 0 < b := by unfold slope at h; omega
  let v := g - base b
  have lo := (Int.le_ediv_iff_mul_le pos).2 (show 32768*b ≤ v by unfold v; omega)
  have hi := (Int.ediv_lt_iff_lt_mul pos).2 (show v < 98176*b by unfold v; omega)
  have rem := Int.emod_nonneg v (ne_of_gt pos)
  have cap := Int.emod_lt_of_pos v pos
  refine ⟨base b + v%b, v/b - 65536, ⟨h,by omega,by omega⟩, ⟨by omega,by omega⟩, ?_⟩
  rw [show 65536 + (v/b - 65536) = v/b by omega,add_assoc,Int.emod_add_mul_ediv]
  unfold v
  omega

/--
id: F1688
from: [I0261, F1687]
keywords: [saturation coverage, overlap, integer gate, seven slopes]

The positive tail is fully covered including the last admitted value. -/
theorem cover (g : ℤ) (h : 32512 ≤ g ∧ g < 4194304) :
    ∃ a b t, tail a b ∧ scalar t ∧ g = a+b*(65536+t) := by
  have useBlock (b : ℤ) (hb : slope b)
      (hc : base b + 32768*b ≤ g ∧ g < base b + 98176*b) :
      ∃ a b t, tail a b ∧ scalar t ∧ g = a+b*(65536+t) := by
    obtain ⟨a,t,ha,ht,e⟩ := block g b hb hc
    exact ⟨a,b,t,ha,ht,e⟩
  by_cases h1 : g < 98176-256
  · exact useBlock 1 (by unfold slope;omega) (by norm_num [base];omega)
  by_cases h2 : g < 98176*2-256
  · exact useBlock 2 (by unfold slope;omega) (by norm_num [base];omega)
  by_cases h4 : g < 98176*4-256
  · exact useBlock 4 (by unfold slope;omega) (by norm_num [base];omega)
  by_cases h8 : g < 98176*8-256
  · exact useBlock 8 (by unfold slope;omega) (by norm_num [base];omega)
  by_cases h16 : g < 98176*16-256
  · exact useBlock 16 (by unfold slope;omega) (by norm_num [base];omega)
  by_cases h32 : g < 98176*32-256
  · exact useBlock 32 (by unfold slope;omega) (by norm_num [base];omega)
  exact useBlock 43 (by unfold slope;omega) (by norm_num [base];omega)

/--
id: F1689
from: [I0261, F1688]
keywords: [complete gate representation, sign reflection, zero slope, wide clamp]

Both tails and every ordinary value admit at least one representation. -/
theorem complete (ts : ℤ → ℤ) (g : ℤ) (hg : -4194304 ≤ g ∧ g < 4194304) :
    ∃ a b s t, row ts a b s ∧ scalar t ∧ g = a+b*(65536+t) := by
  by_cases hi : 32512 ≤ g
  · obtain ⟨a,b,t,r,u,e⟩ := cover g ⟨hi,hg.2⟩
    exact ⟨a,b,4095,t,Or.inr (Or.inl ⟨r,rfl⟩),u,e⟩
  by_cases lo : g < -32512
  · obtain ⟨a,b,t,r,u,e⟩ := cover (-1-g) (by omega)
    refine ⟨-1-a,-b,0,t,Or.inr (Or.inr ⟨?_,rfl⟩),u,?_⟩
    · simpa using r
    · rw [neg_mul];omega
  exact ⟨g,0,ts (g-128),0,Or.inl ⟨by unfold central;omega,rfl,rfl⟩,
    by unfold scalar;omega,by ring⟩

/--
id: F1690
from: [I0261, F1686]
keywords: [SiLU plateaus, saturation correctness, upper and lower tails, gate soundness]

For a table with the pinned two plateaus, every representation gives
the specified clamped SiLU output and respects the high-word range. -/
theorem valid (ts : ℤ → ℤ)
    (hn : ∀ x, -32640 ≤ x → x < -32384 → ts x = 0)
    (hp : ∀ x, 32384 ≤ x → x < 32640 → ts x = 4095)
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

/--
id: F1691
from: [I0261, F1681]
keywords: [gate rounding, up shift, exact integer division, normalized residual]

For the admitted gate and up domains, recover the integer rounding and
the divisibility of the low-word lift with a bounded matrix product. -/
theorem rounding (a w b t h : ℤ) (ha : |a| ≤ 42928701440) (hw : |w| ≤ 4194432)
    (hb : 0 ≤ b ∧ b < 131072) (ht : 0 < t ∧ t ≤ 256)
    (hh : 0 < h ∧ h ≤ 32768) (ex : t*(2*h)=131072)
    (e : ((t*(a+h) : ℤ) : ZMod RoundTie.P) = ((131072*w+b : ℤ) : ZMod RoundTie.P)) :
    (a+h)/(2*h) = w ∧ t ∣ b := by
  have cap : |t*(a+h)| ≤ 2^62-1 := by
    rw [abs_mul, abs_of_pos ht.1]
    have z := abs_add_le a h
    rw [abs_of_pos hh.1] at z
    exact (mul_le_mul ht.2 (show |a+h| ≤ 42928734208 by omega)
      (abs_nonneg _) (by decide)).trans (by decide)
  simpa using StateLink.rounded 0 w a b t h (by decide) (by omega) hb ht.1 ex cap (by simpa using e)

variable {F : Type*} [Field F]
def diff (x y : Fin 4 → F) : Fin 4 → Table 0 F :=
  fun i => ⟨0,Function.Embedding.refl _, fun _ => x i - y i⟩

/--
id: F1692
from: [I0261, F0172, F0616]
keywords: [lookup compression, tuple collision, random linear combination, type tag]

A fixed unequal pair of four-coordinate keys collides on at most one
field unit of the independent four-coordinate compression challenge. -/
theorem collision [Fintype F] [DecidableEq F] (x y : Fin 4 → F) (bad : x ≠ y) :
    bound (Q F) 1 (univ.filter fun a : V F (4+0) =>
      (∑ i, a (Fin.castAdd 0 i) * x i) = ∑ i, a (Fin.castAdd 0 i) * y i) := by
  have wrong : Entry.wrong (diff x y) := by
    by_contra h
    apply bad
    funext i
    by_contra ne
    exact h ⟨i,fun _ => false,sub_ne_zero.mpr ne⟩
  have h := Entry.tables (diff x y) (d:=0) (fun _ => le_rfl) wrong (Equiv.refl _)
  apply le_trans _ h
  apply Nat.mul_le_mul_right
  apply card_le_card
  intro a ha
  refine mem_filter.mpr ⟨mem_univ _,?_⟩
  have he := (mem_filter.mp ha).2
  unfold Entry.mix
  rw [Tagged.formula]
  simpa [diff,eqWeight,mul_sub,sum_sub_distrib,sub_eq_zero] using he

/--
id: F1693
from: [I0261]
keywords: [nonseparable lookup, table polynomial, public leaf coefficient, projected count]

An arbitrary public key needs its full weighted table at the terminal. -/
theorem table {I : Type*} (s : Finset I) (weight key bit : I → F) (z : F) :
    ∑ i ∈ s, weight i * (z - 1 - key i) * bit i =
      (z-1) * (∑ i ∈ s, weight i * bit i) - ∑ i ∈ s, weight i * key i * bit i := by
  rw [mul_sum, ← sum_sub_distrib]
  exact sum_congr rfl fun i _ => by ring

/--
id: F1694
from: [I0261]
keywords: [signed response, uint64 offsets, sparse shifts, gate trace]

267 polynomials require widened source indexing. The signed response
still fits int32 even when all shifts choose a largest magnitude digit. -/
theorem response {I : Type*} (s : Finset I) (n : s.card ≤ 267*4*31)
    (x : I → ℤ) (hx : ∀ i ∈ s, |x i| ≤ 32768) :
    2^32 < (267:ℕ)*2^24 ∧ |∑ i ∈ s, x i| < 2^31 := by
  refine ⟨by decide,?_⟩
  calc
    _ ≤ ∑ i ∈ s, |x i| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ _i ∈ s, (32768:ℤ) := sum_le_sum hx
    _ < _ := by rw [sum_const,nsmul_eq_mul];omega

end
end Akita.GateIntervals
