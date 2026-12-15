import Akita.ClampStarts
import Akita.AddressBanks

/-! I0270. Sparse translations of a typed graph and a shared range.
All facts concern a fixed encoding and already authenticated reads. -/
namespace Akita.SparseBranches
open Finset GateIntervals ClampStarts RoundTie
set_option exponentiation.threshold 256

def first (r : ℤ) := min (16640 + 65408*r) (4194304-65408)
def allowed (e k y : ℤ) : Prop :=
  (e=0 ∧ k=0 ∧ y=0) ∨
  (e=1 ∧ ∃ r, 0 ≤ r ∧ r < 64 ∧
    ((k=first r+32768 ∧ y=4095) ∨ (k= -first r-32640 ∧ y=0)))

def hit (f : ℤ → ℤ) (t a v : ℤ) : Prop :=
  (t=1 ∧ ClampStarts.central a ∧ v=f a) ∨ (t=0 ∧ scalar a ∧ v=0)

/--
id: F1780
from: [I0270]
keywords: [plateau, interval, minimum number of shifts]

The interval length needs 64 full windows per side.
The final window moves back to meet the exact endpoint. -/
theorem span :
    (63:ℤ)*65408 < 4194304-16640 ∧ 4194304-16640 ≤ (64:ℤ)*65408 ∧
    first 63 = 16640+65408*63-8448 ∧ first 63+65408=4194304 := by decide

/--
id: F1781
from: [I0270, F1780]
keywords: [interval cover, complete shift selection, signed gate]

Choosing the window before the end correction still covers the entire tail. -/
theorem cover (x : ℤ) (h : 16640 ≤ x ∧ x < 4194304) :
    ∃ r, 0 ≤ r ∧ r < 64 ∧ first r ≤ x ∧ x < first r+65408 := by
  refine ⟨(x-16640)/65408, ?_⟩
  unfold first
  omega

/--
id: F1782
from: [I0270, F1698]
keywords: [affine shift, translated lookup, malicious residual, gate soundness]

An adversarially chosen class and scalar cannot create a bad gate output.
The plateau assumptions are on the full specified function. -/
theorem sound (f : ℤ → ℤ)
    (hi : ∀ g, 16640 ≤ g → g < 4194304 → f g = 4095)
    (lo : ∀ g, -4194304 ≤ g → g < -16640 → f g = 0)
    (e k y a s : ℤ) (label : allowed e k y) (row : hit f (1-e) a (s-y)) :
    (-4194304 ≤ a+k ∧ a+k < 4194304) ∧ s=f (a+k) := by
  unfold hit scalar ClampStarts.central at row
  rcases label with ⟨rfl,rfl,rfl⟩|⟨rfl,r,h1,h2,h⟩
  · simp only [sub_zero,add_zero] at *
    omega
  · have hr : 16640 ≤ first r ∧ first r ≤ 4194304-65408 := by unfold first; omega
    rcases h with ⟨rfl,rfl⟩|⟨rfl,rfl⟩
    · rw [hi _ (by omega) (by omega)]
      omega
    · rw [lo _ (by omega) (by omega)]
      omega

/--
id: F1783
from: [I0270, F1781]
keywords: [plateau coverage, sparse exception, completeness]

The reflected shift has the asymmetric offset of the scalar alphabet.
Every admissible gate has an honest encoding. -/
theorem complete (f : ℤ → ℤ)
    (hi : ∀ g, 16640 ≤ g → g < 4194304 → f g = 4095)
    (lo : ∀ g, -4194304 ≤ g → g < -16640 → f g = 0)
    (g : ℤ) (hg : -4194304 ≤ g ∧ g < 4194304) :
    ∃ e k y a, allowed e k y ∧ hit f (1-e) a (f g-y) ∧ g=a+k := by
  by_cases hp : 16640 ≤ g
  · obtain ⟨r,hl,hu,ha,hb⟩ := cover g ⟨hp,hg.2⟩
    refine ⟨1, first r+32768, 4095, g-(first r+32768),
      Or.inr ⟨rfl,r,hl,hu,Or.inl ⟨rfl,rfl⟩⟩, Or.inr ?_, by omega⟩
    unfold scalar
    rw [hi g hp hg.2]
    omega
  by_cases hn : g < -16640
  · obtain ⟨r,hl,hu,ha,hb⟩ := cover (-1-g) (by omega)
    refine ⟨1, -first r-32640, 0, g-(-first r-32640),
      Or.inr ⟨rfl,r,hl,hu,Or.inr ⟨rfl,rfl⟩⟩, Or.inr ?_, by omega⟩
    unfold scalar
    rw [lo g hg.1 hn]
    omega
  exact ⟨0,0,0,g,Or.inl ⟨rfl,rfl,rfl⟩,
    Or.inl ⟨by decide,by unfold ClampStarts.central;omega,sub_zero _⟩,(add_zero g).symm⟩

/--
id: F1784
from: [I0270, F1691, F1782]
keywords: [SiLU, normalized low word, gate rounding, modular lift]

The original low check forces the translated key to be the rounded
integer gate, including for negative values. -/
theorem rounded (f : ℤ → ℤ)
    (hi : ∀ g, 16640 ≤ g → g < 4194304 → f g = 4095)
    (lo : ∀ g, -4194304 ≤ g → g < -16640 → f g = 0)
    (e k y a s z b t h : ℤ) (label : allowed e k y) (row : hit f (1-e) a (s-y))
    (hz : |z| ≤ 42928701440) (hb : 0 ≤ b ∧ b < 131072)
    (ht : 0 < t ∧ t ≤ 256) (hh : 0 < h ∧ h ≤ 32768) (ex : t*(2*h)=131072)
    (eq : ((t*(z+h) : ℤ) : ZMod P) = ((131072*(a+k-128)+b : ℤ) : ZMod P)) :
    (z+h)/(2*h)=a+k-128 ∧ s=f ((z+h)/(2*h)+128) := by
  obtain ⟨ha,hf⟩ := sound f hi lo e k y a s label row
  have h0 := (rounding _ _ _ _ _ hz (by rw [abs_le];omega) hb ht hh ex eq).1
  rw [h0,sub_add_cancel]
  exact ⟨rfl,hf⟩

def record (a e u c : ℤ) : Prop :=
  (e=0 ∧ -2047 ≤ a ∧ a ≤ 2047 ∧ u=0 ∧ c=0) ∨
  (e=1 ∧ a=0 ∧ scalar u ∧ (u < -2047 ∨ 2047 < u) ∧ c=clip u)

/--
id: F1785
from: [I0270, I0262]
keywords: [clipping, sparse override, omission, completeness]

Read an ordinary center or a forced zero with a sparse correction.
Even a dropped record must give the exact clip of the reconstructed quotient. -/
theorem exactClip (u c : ℤ) :
    (∃ a e v w, record a e v w ∧ u=a+v ∧ c=a+w) ↔ scalar u ∧ c=clip u := by
  constructor
  · rintro ⟨a,e,v,w,h,h1,h2⟩
    unfold record scalar clip at *
    omega
  · rintro ⟨h,rfl⟩
    by_cases t : u < -2047 ∨ 2047 < u
    · exact ⟨0,1,u,clip u,Or.inr ⟨rfl,rfl,h,t,rfl⟩,by omega,by omega⟩
    · exact ⟨u,0,0,0,Or.inl ⟨rfl,by omega,by omega,rfl,rfl⟩,by omega,by unfold clip; omega⟩

/--
id: F1786
from: [I0270, F1614, F1785]
keywords: [normalized quotient, rotated query, signed clamp, residue]

The hypothesis on the low key is the unchanged field equation. No
integer bound on a hidden Akita coefficient is assumed. -/
theorem recoverClip {F : Type*} [Field F] {p : ℕ} [CharP F p] (hp : 2^61 < p)
    (m a e u c r z t h b : ℤ) (hm : m=1 ∨ m=2048) (rec : record a e u c)
    (hr : 0 ≤ r ∧ r < m) (hz : |z| ≤ 2^49) (ht : 0 < t ∧ t ≤ 128)
    (scale : t*(2*h) = 131072*m) (hb : 0 ≤ b ∧ b < 131072)
    (eq : (t:F)*(z+h) = b+(131072:F)*((m*(a+u)+r : ℤ):F)) :
    (z+h)/(2*h)=a+u ∧ a+c=clip ((z+h)/(2*h)) := by
  obtain ⟨hs,he⟩ := (exactClip (a+u) (a+c)).mp ⟨a,e,u,c,rec,rfl,rfl⟩
  have prod : |t*z| ≤ 2^60 := by
    rw [abs_mul, abs_of_pos ht.1]
    exact le_trans (mul_le_mul ht.2 hz (abs_nonneg _) (by decide)) (by decide)
  have off : 0 ≤ t*h ∧ t*h ≤ 2^27 := by rw [mul_left_comm] at scale;omega
  have key' : |131072*(m*(a+u)+r)| ≤ 2^58 := by
    unfold scalar at hs
    rcases hm with rfl|rfl <;> rw [abs_le] <;> omega
  have lift := VirtualLow.recover (F:=F) hp t z h 131072 m _ b ht.1 scale prod off key' hb
    (by decide) (by simpa using eq : (t:F)*(z+h)=b+((131072:ℤ):F)*((m*(a+u)+r : ℤ):F))
  have right : (m*(a+u)+r)/m=a+u := by rcases hm with rfl|rfl <;> omega
  rw [lift,right]
  exact ⟨rfl,he⟩

/--
id: F1787
from: [I0270, F0058]
keywords: [duplicate address, indicator sum, typed lookup, field alias]

Overlapping active records cannot be valid tag values below the cap.
The gate and clamp tables have distinct sets of allowed tags. -/
theorem unique (n t : ℤ) (hn : 0 ≤ n ∧ n ≤ 2^24)
    (test : (0 ≤ t ∧ t ≤ 1 ∧ ((1-n:ℤ):ZMod P)=(t:ZMod P)) ∨
      (0 ≤ t ∧ t ≤ 46 ∧ ((45+n:ℤ):ZMod P)=(t:ZMod P))) : n=0 ∨ n=1 := by
  rcases test with ⟨_,_,h⟩|⟨_,_,h⟩
  · have := Parity.no_wrap (M:=2^25) (by rw [abs_le];omega) (by rw [abs_le];omega)
      (by decide) h
    omega
  · have := Parity.no_wrap (M:=2^25) (by rw [abs_le];omega) (by rw [abs_le];omega)
      (by decide) h
    omega

/--
id: F1788
from: [I0270, I0168]
keywords: [sparse transposition, affine lookup, projected correction]

Arbitrary weights, including non-Boolean interpolation weights, need
one sparse term per record and no separate dense correction table. -/
theorem push {I J F : Type*} [DecidableEq I] [Field F]
    (s : Finset I) (l : Finset J) (x w : I → F) (p : J → I) (v : J → F)
    (hp : ∀ j ∈ l, p j ∈ s) :
    (∑ i ∈ s, w i*(x i+∑ j ∈ l, if p j = i then v j else 0)) =
    (∑ i ∈ s, w i*x i) + ∑ j ∈ l, w (p j)*v j := by
  simp_rw [mul_add, mul_sum, mul_ite, mul_zero]
  rw [sum_add_distrib, sum_comm (s:=s) (t:=l)]
  simp
  exact sum_congr rfl fun j hj => if_pos (hp j hj)

/--
id: F1789
from: [I0270, O0113]
keywords: [signed clip, second moment, hidden singleton]

The moment formula also counts the singleton input −2048. -/
theorem moments (a : ℤ) :
    let d := |a|-|clip a|
    0 ≤ d ∧ a^2-(clip a)^2=d^2+4094*d := by
  unfold clip
  dsimp
  rcases le_or_gt a (-2047) with h|h
  · rw [max_eq_left (by omega : min 2047 a ≤ -2047), abs_of_neg (by omega : a < 0)]
    norm_num
    constructor
    · omega
    · ring
  rcases le_or_gt a 2047 with k|k
  · rw [min_eq_right k, max_eq_right h.le]
    simp
  rw [min_eq_left k.le,max_eq_right (by decide : (-2047:ℤ) ≤ 2047),
    abs_of_pos (by omega : 0<a)]
  norm_num
  constructor
  · omega
  · ring

/--
id: F1790
from: [I0270, F1789]
keywords: [support size, moment equality, clipping count]

Equality in the second moment bound excludes two positive deviations. -/
theorem single {I : Type*} (s : Finset I) (d : I → ℤ)
    (hd : ∀ i ∈ s, 0 ≤ d i)
    (eq : (∑ i ∈ s, (d i ^ 2 + 4094*d i)) = (∑ i ∈ s, d i)^2 + 4094*∑ i ∈ s, d i)
    (i j : I) (hi : i ∈ s) (hj : j ∈ s) (pi : 0 < d i) (pj : 0 < d j) : i=j := by
  classical
  rw [sum_add_distrib, ← mul_sum] at eq
  have square := add_right_cancel eq
  have h : ∑ k ∈ s, d k * ((∑ t ∈ s, d t)-d k) = 0 := by
    simp_rw [mul_sub, ← pow_two]
    rw [sum_sub_distrib, ← sum_mul, ← pow_two, square, sub_self]
  have nonneg (k) (hk : k ∈ s) : d k ≤ ∑ t ∈ s, d t := single_le_sum hd hk
  have term := (sum_eq_zero_iff_of_nonneg
    (fun k hk => mul_nonneg (hd k hk) (sub_nonneg.mpr (nonneg k hk)))).mp h i hi
  have top := sub_eq_zero.mp ((mul_eq_zero.mp term).resolve_left pi.ne')
  by_contra e
  have hj' := mem_erase.mpr ⟨Ne.symm e,hj⟩
  have rem : d j ≤ ∑ t ∈ s.erase i, d t :=
    single_le_sum (fun k hk => hd k (mem_of_mem_erase hk)) hj'
  have remove := sum_erase_add _ d hi
  omega

/--
id: F1791
from: [I0270, I0268, I0269]
keywords: [padded roles, lookup capacity, sparse gate, physical count]

The combined role and row counts are conditional on compatible projections. -/
theorem capacity :
    (65408:ℕ)+2*16640=98688 ∧ (118954:ℕ)+4095+1 ≤ 2^17 ∧
    ((50+13:ℕ)*2^20 + 8*40*1024 + 3*202048 + 5120 ≤ 64*2^20) ∧
    (282:ℕ)-2*16-(28-13)=235 ∧ (235:ℕ)-5-9+10=231 := by decide

/--
id: F1792
from: [I0270, F1698, F1782]
keywords: [balanced low byte, clamped high byte, plateau, SiLU]

The same two intervals of the pinned SiLU table suffice after
reinstating the signed high-byte clamp. -/
theorem pinned (ts : ℤ → ℤ)
    (hn : ∀ x, -32640 ≤ x → x < -16768 → ts x = 0)
    (hp : ∀ x, 16512 ≤ x → x < 32640 → ts x = 4095)
    (e k y a s : ℤ) (label : allowed e k y) (row : hit (ts ∘ key) (1-e) a (s-y)) :
    (-4194304 ≤ a+k ∧ a+k < 4194304) ∧ s=ts (key (a+k)) := by
  apply sound (ts ∘ key) _ _ _ _ _ _ _ label row
  · intro g lo hi
    exact hp (key g) (by unfold key;omega) (by unfold key;omega)
  · intro g lo hi
    exact hn (key g) (by unfold key;omega) (by unfold key;omega)

end Akita.SparseBranches
