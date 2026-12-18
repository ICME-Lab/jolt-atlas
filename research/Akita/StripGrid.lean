import Akita.StripBits
import Akita.RectangularStride

/-! I0697. A low binary word, a unit-source bank and one
final stride. Positive strides fix every digit at an extreme. -/
namespace Akita.StripGrid
open StripStep StripFrame StripBits
open SharedDivisor (low)
open RectangularStride (bank)

abbrev Q : ℤ := 8190*65536
def K (m : ℕ) : ℤ := 2^(18-m)
def W (m : ℕ) (b : ℤ) : ℤ := 2^m+(Q-1)*b
def jump (m : ℕ) (a b : ℤ) := 2*half a+1-W m b

structure Shape (m : ℕ) (a b : ℤ) : Prop where
  first : 2 ≤ m
  last : m ≤ 15
  pos : 0 < b
  word : b ≤ 2^m
  left : 0 < jump m a b
  right : jump m a b ≤ W m b
  cover : 16417+6*b ≤ b*K m
  cap : b*K m ≤ 262144

structure Digit where
  r : ℤ
  j : ℤ
  t : ℤ

def ok (m : ℕ) (i : Digit) := low (2^m) i.r ∧ low Q i.j ∧ low 2 i.t
def val (m : ℕ) (a b : ℤ) (i : Digit) := i.r+b*i.j+jump m a b*i.t-half a
def disp (m : ℕ) (a b v : ℤ) (i : Digit) :=
  move b v m i.r+mid b (v*jump m a b)*i.t
def lower (m : ℕ) (a b v : ℤ) := lo b v m+min (mid b (v*jump m a b)) 0
def upper (m : ℕ) (a b v : ℤ) := hi b v m+max (mid b (v*jump m a b)) 0

/--
id: F4942
from: [I0414, I0548, I0697, F2750, F3687, F4940, E04924, E04925, E04930, E04932]
keywords: [dyadic address, compensation, scale band, direction capacity]

Choose the least feasible bit count from two through fifteen.
Even a denominator immediately above a power of two has room.
-/
theorem choose (a b : ℤ) (hb : 0 < b) (cap : b ≤ 16417)
    (left : 720995226*b ≤ a) (right : a ≤ 805224406*b) :
    ∃ m, Shape m a b := by
  have ex : ∃ m : ℕ, 2 ≤ m ∧ b ≤ (2:ℤ)^m :=
    ⟨15,by decide,by norm_num; omega⟩
  let m := Nat.find ex
  obtain ⟨l,w⟩ : 2 ≤ m ∧ b ≤ (2:ℤ)^m := Nat.find_spec ex
  have h : m ≤ 15 := Nat.find_min' ex (m:=15) ⟨by decide,by norm_num; omega⟩
  have us : (2:ℤ)^m ≤ 2^15 := pow_le_pow_right₀ (by decide) h
  have k : 0 < K m := by unfold K; positivity
  have size : (2:ℤ)^m*K m=262144 := by
    unfold K
    rw [← pow_add,show m+(18-m)=18 by omega]
    decide
  refine ⟨m,l,h,hb,w,?_,?_,?_,(mul_le_mul_of_nonneg_right w k.le).trans_eq size⟩
  · unfold jump W half Q
    norm_num at us
    omega
  · unfold jump W half Q
    norm_num at us
    omega
  · by_cases eq : m=2
    · rw [eq] at w ⊢
      norm_num [K] at w ⊢
      omega
    have less := Nat.find_min ex (show m-1 < Nat.find ex from show m-1 < m by omega)
    have sm : (2:ℤ)^(m-1)<b := lt_of_not_ge fun f => less ⟨by omega,f⟩
    have u : (2:ℤ)^m < 2*b := by
      rw [show m=m-1+1 by omega,pow_succ]
      omega
    have e := mul_lt_mul_of_pos_right u k
    linarith only [e,size,cap]

/--
id: F4943
from: [I0548, I0690, I0696, I0697, F3687, F4824, F4897, E04925, E04932]
keywords: [affine strides, interval image, exact overlap, strict residual]

Every strict residual occurs. An arbitrary choice of digits
always remains strict, including in the overlap of the banks.
-/
theorem image (m : ℕ) (a b r : ℤ) (p : Shape m a b) :
    (∃ i, ok m i ∧ val m a b i=r) ↔ |2*r|<a := by
  have pair (x : ℤ) := bank (2^m) Q b x (by decide) ⟨p.pos.le,p.word⟩
  have extra := bank (W m b) 2 (jump m a b) (r+half a) (by decide) ⟨p.left.le,p.right⟩
  rw [show W m b+(2-1)*jump m a b=2*half a+1 by unfold jump; ring] at extra
  rw [NearComparison.width]
  change _ ↔ low (2*half a+1) (r+half a)
  rw [← extra]
  constructor
  · rintro ⟨i,⟨hr,hj,ht⟩,rfl⟩
    refine ⟨i.t,ht,(pair _).mp ⟨i.j,hj,?_⟩⟩
    rw [show val m a b i+half a-jump m a b*i.t-b*i.j=i.r by unfold val; ring]
    exact hr
  · rintro ⟨t,ht,h⟩
    obtain ⟨j,hj,hr⟩ := (pair _).mpr h
    exact ⟨⟨_,j,t⟩,⟨hr,hj,ht⟩,by simp only [val]; ring⟩

/--
id: F4944
from: [I0697, F4933, F4943, E04923, E04929, E04932]
keywords: [pinned extreme, positive strides, endpoint copy, unique digits]

A positive bank stride and final stride force all the digits at
either extreme, regardless of the overlaps in the interior.
-/
theorem ends (m : ℕ) (a b : ℤ) (p : Shape m a b) (i : Digit) (u : ok m i) :
    (val m a b i= -half a → i=⟨0,0,0⟩) ∧
    (val m a b i=half a → i=⟨2^m-1,Q-1,1⟩) := by
  rcases i with ⟨r,j,t⟩
  simp only [ok,low,val,Digit.mk.injEq] at u ⊢
  obtain ⟨⟨lr,ur⟩,⟨lj,uj⟩,⟨lt,ut⟩⟩ := u
  have bj := mul_nonneg p.pos.le lj
  have st := mul_nonneg p.left.le lt
  constructor
  · intro z
    have j0 : b*j=0 := by omega
    have t0 : jump m a b*t=0 := by omega
    exact ⟨by omega,(mul_eq_zero.mp j0).resolve_left p.pos.ne',
      (mul_eq_zero.mp t0).resolve_left p.left.ne'⟩
  · intro z
    have ju := mul_le_mul_of_nonneg_left (show j ≤ Q-1 by omega) p.pos.le
    have tu := mul_le_mul_of_nonneg_left (show t ≤ (1:ℤ) by omega) p.left.le
    have s : (2:ℤ)^m-1+b*(Q-1)+jump m a b*1=2*half a := by unfold jump W; ring
    have j1 : b*j=b*(Q-1) := by omega
    have t1 : jump m a b*t=jump m a b*1 := by omega
    exact ⟨by omega,mul_left_cancel₀ p.pos.ne' j1,mul_left_cancel₀ p.left.ne' t1⟩

/--
id: F4945
from: [I0697, F4936, F4937, F4941, F4943, F4944, E04929, E04932]
keywords: [strict bank, direction congruence, signed bit expansion, common endpoints]

The bank index contributes no direction displacement and the
binary word plus the final stride satisfy the frame hypotheses.
-/
theorem frame (m : ℕ) (a b v : ℤ) (p : Shape m a b) :
    Frame (ok m) (val m a b) (disp m a b v) a b v (lower m a b v) (upper m a b v) := by
  refine ⟨fun i h => (image m a b _ p).mp ⟨i,h,rfl⟩,fun r => (image m a b r p).mpr,?_,?_,?_⟩
  · intro i h
    obtain ⟨_,l,u⟩ := decode b v i.r m p.pos h.1
    have t : i.t=0 ∨ i.t=1 := by have := h.2.2; unfold low at this; omega
    unfold lower upper disp
    rcases t with t|t <;> rw [t] <;> simp only [mul_zero,mul_one] <;> omega
  · intro i h
    obtain ⟨r,hr⟩ := (decode b v i.r m p.pos h.1).1
    obtain ⟨s,hs⟩ := (StripBits.centered b v (jump m a b) p.pos).1
    refine ⟨r+s*i.t-v*i.j,?_⟩
    unfold disp val
    linear_combination hr+i.t*hs
  · intro i j u w eq hit
    apply congrArg (disp m a b v)
    rw [abs_eq_max_neg] at hit
    rcases (show val m a b j= -half a ∨ val m a b j=half a by omega) with l|r
    · exact ((ends m a b p i u).1 (eq.trans l)).trans ((ends m a b p j w).1 l).symm
    · exact ((ends m a b p i u).2 (eq.trans r)).trans ((ends m a b p j w).2 r).symm

/--
id: F4946
from: [I0697, F4936, F4940, F4942, F4945, E04925, E04932]
keywords: [three offsets, signed endpoint, shared public parameters, compensated direction]

The three offsets are chosen for the entire row before any
coordinate is encoded.
-/
theorem offsets (m : ℕ) (a b v E : ℤ) (p : Shape m a b) (ha : 0<a) :
    ∃ z : ℤ → ℤ, ∀ e, live a E e → ∀ i, ok m i →
      run a b v 8208 (K m) E e (val m a b i) (z e+disp m a b v i) := by
  apply shifts _ _ _ _ _ _ _ _ _ _ _ (frame m a b v p) ha p.pos (by decide)
  have t := span b v (jump m a b) m p.pos p.last
  unfold upper lower
  have := p.cover
  omega

end Akita.StripGrid
