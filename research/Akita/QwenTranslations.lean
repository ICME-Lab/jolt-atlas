import Akita.Gate
import Akita.SparseBranches

/-! I0271. Translated gate inputs with low product residues. -/
namespace Akita.QwenTranslations
open Gate
set_option exponentiation.threshold 256

def alphabet (x t k y : ℤ) : Prop :=
  0 ≤ t ∧ t ≤ 384 ∧
  ((-2032 ≤ x ∧ x < 2032 ∧ t=0 ∧ k=0 ∧ y=0) ∨
   (-2048 ≤ x ∧ x < -2032 ∧ k= -16*t ∧ y=0) ∨
   (2032 ≤ x ∧ x < 2048 ∧ k=16*t ∧ y=16*t))

def centered (x c : ℤ) := (act x*c+8)%16-8
def carry (x c : ℤ) := (act x*c+8)/16

/--
id: F1793
from: [I0271, I0092, F0218]
keywords: [SiLU, integer plateaus, linear tail, defect]

The specified integer activation is exactly affine on both tails. -/
theorem tails (g : ℤ) :
    (82 ≤ g → act g=g) ∧ (g ≤ -82 → act g=0) := by
  unfold act defect
  constructor <;> intro <;> rw [show |g| = max g (-g) from abs_eq_max_neg] <;>
    split_ifs <;> omega

/--
id: F1794
from: [I0271, F1793]
keywords: [low residue, translated activation, signed gate, shift bound]

Every permitted tag gives an exact input and output translation. -/
theorem shift (x t k y : ℤ) (h : alphabet x t k y) :
    (-8192 ≤ x+k ∧ x+k < 8192) ∧ act (x+k)=act x+y ∧ 16 ∣ y := by
  rcases h with ⟨_,_,(⟨_,_,_,rfl,rfl⟩|⟨_,_,rfl,rfl⟩|⟨_,_,rfl,rfl⟩)⟩
  · simp;omega
  · rw [(tails (x+ -16*t)).2 (by omega), (tails x).2 (by omega)]
    simp;omega
  · rw [(tails (x+16*t)).1 (by omega), (tails x).1 (by omega)]
    exact ⟨by omega,rfl,dvd_mul_right _ _⟩

/--
id: F1795
from: [I0271]
keywords: [signed cover, Q4, negative shift, completeness]

The signs and all 385 steps are sufficient, including the two endpoints. -/
theorem cover (g : ℤ) (hg : -8192 ≤ g ∧ g < 8192) :
    ∃ x t k y, alphabet x t k y ∧ g=x+k := by
  by_cases p : 2032 ≤ g
  · exact ⟨2032+g%16,g/16-127,16*(g/16-127),16*(g/16-127),
      by unfold alphabet;omega,by omega⟩
  by_cases n : g < -2032
  · exact ⟨-2048+g%16,-128-g/16,-16*(-128-g/16),0,by unfold alphabet;omega,by omega⟩
  exact ⟨g,0,0,0,by unfold alphabet;omega,by omega⟩

/--
id: F1796
from: [I0271, F0223, F0224, F1794]
keywords: [centered remainder, rounded product, low nibble, exact field division]

For b signed 16-bit and c a nibble, a residual indexed by x and c
forces the correct rounding and the result fits signed 30 bits. -/
theorem product (x t k y b c : ℤ) (h : alphabet x t k y)
    (hb : -32768 ≤ b ∧ b < 32768) (hc : 0 ≤ c ∧ c < 16) :
    let u := 16*b+c
    let w := (act (x+k)*u+8)/16
    (-524288 ≤ u ∧ u < 524288) ∧
    16*w+centered x c=act (x+k)*u ∧ -(2:ℤ)^29 ≤ w ∧ w < 2^29 := by
  obtain ⟨hg,ha,hy⟩ := shift _ _ _ _ h
  have hu : -524288 ≤ 16*b+c ∧ 16*b+c < 524288 := by omega
  refine ⟨hu,Gate.rounding _ (act x) _ c _ (carry x c) ?_ ?_ ?_ ?_,Gate.autoBound _ _ hg hu⟩
  · rwa [ha,add_sub_cancel_left]
  · rw [add_sub_cancel_right]
    exact dvd_mul_right _ _
  · unfold centered;omega
  · unfold centered carry;omega

/--
id: F1797
from: [I0271, F1794, F1796]
keywords: [virtual output, bilinear projection, signed quotient, low carry]

The carry is a function of the packed index only. The product input is
affine in b for fixed index and exception record. -/
theorem expand (x t k y b c : ℤ) (h : alphabet x t k y)
    (hb : -32768 ≤ b ∧ b < 32768) (hc : 0 ≤ c ∧ c < 16) :
    (act (x+k)*(16*b+c)+8)/16 = act x*b+carry x c+y*b+(y/16)*c := by
  obtain ⟨_,ha,hy⟩ := shift _ _ _ _ h
  have eq := (product _ _ _ _ _ _ h hb hc).2.1
  have short : 16*carry x c+centered x c=act x*c := by unfold centered carry;omega
  have m : y=16*(y/16) := (Int.mul_ediv_cancel' hy).symm
  rw [ha] at eq
  have z : act (x+k)=act x+y := ha
  rw [z]
  apply mul_left_cancel₀ (by decide : (16:ℤ) ≠ 0)
  linear_combination eq - short + c*m

/--
id: F1798
from: [I0271]
keywords: [signed radix, joint index, full word, Euclidean remainder]

One signed 16-bit field can select both the gate row and the up residue
on the 4096 by 16 alphabet. -/
theorem packed (x c : ℤ) (hx : -2048 ≤ x ∧ x < 2048) (hc : 0 ≤ c ∧ c < 16) :
    -32768 ≤ 16*x+c ∧ 16*x+c < 32768 ∧ (16*x+c)/16=x ∧ (16*x+c)%16=c := by
  omega

/--
id: F1799
from: [I0271, F1795, F1798]
keywords: [signed up, complete encoding, two words, quotient]

There is a valid pair of short words and a permitted record for every
legal gate and up input. -/
theorem pair (g u : ℤ) (hg : -8192 ≤ g ∧ g < 8192) (hu : -524288 ≤ u ∧ u < 524288) :
    ∃ p b t k y, (-32768 ≤ p ∧ p < 32768) ∧ (-32768 ≤ b ∧ b < 32768) ∧
      alphabet (p/16) t k y ∧ g=p/16+k ∧ u=16*b+p%16 := by
  obtain ⟨x,t,k,y,h,eq⟩ := cover g hg
  obtain ⟨hl,hr,l,r⟩ := packed x (u%16) (by unfold alphabet at h;omega) (by omega)
  refine ⟨_,u/16,t,k,y,⟨hl,hr⟩,by omega,?_,?_,?_⟩
  · rwa [l]
  · rwa [l]
  · rw [r]; omega

/--
id: F1800
from: [I0271, E02208]
keywords: [disjoint lookup types, alphabet size, product bound]

Two fixed distinct types share a row budget. Their Cartesian product
cannot encode every pair of 14 and 20 bits without other information. -/
theorem rows (a b : ℕ) (h : a+b ≤ 2^17) :
    a*b ≤ 2^32 ∧ (2:ℕ)^32 < 2^14*2^20 := by
  refine ⟨?_,by decide⟩
  have e : ((a:ℤ)+b)^2 ≤ (131072:ℤ)^2 := by
    have k : (a:ℤ)+b ≤ 131072 := by omega
    nlinarith
  have t : (a:ℤ)*b ≤ 2^32 := by nlinarith [sq_nonneg ((a:ℤ)-b)]
  exact_mod_cast t

/--
id: F1801
from: [I0271, F1797, E02212]
keywords: [weighted lookup, shared carry, activation, virtual output, sparse correction]

The three linear forms use only functions of the joint index and
coefficients at most affine in the other source word. -/
theorem projection {F : Type*} [Field F] (g u w b x c a h k y d l m n : F)
    (hg : g=x+k) (hu : u=16*b+c) (hw : w=a*b+h+y*b+d*c) :
    l*g+m*u+n*w = l*k+(16*m+n*y)*b + (l*x+(m+n*d)*c+(n*b)*a+n*h) := by
  rw [hg,hu,hw]
  ring

end Akita.QwenTranslations
