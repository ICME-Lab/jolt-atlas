import Akita.AddressWindow
import Akita.StripPair

/-! I0699. Worst-case interval criterion and the public
address sizes for the original ratio band. -/
namespace Akita.WindowWidth
open AddressWindow StripFrame StripGrid StripAddress
open SharedDivisor (low)

def T (m : ℕ) : ℤ := 2^(17-m)

/--
id: F4994
from: [I0699, F4991, F4992, E04953]
keywords: [necessary window size, all offsets, overlapping bands, attained spread]

The width test is sharp when the displacement may be any
integer in the interval and the offset can be arbitrary.
-/
theorem sharp (b R L U K t : ℤ) (hb : 0<b) (hr : 0≤R)
    (ord : L≤U) (ht : 0≤t) (small : t<K) :
    (∀ z : ℤ, ∃ s : ℤ, 0≤s ∧ s+t≤K ∧ ∀ k d : ℤ, low K k →
      L≤d ∧ d≤U → |z+d+b*k|≤R → low t (k-s)) ↔
    2*R+1+U-L≤b*t := by
  constructor
  · intro covers
    by_contra! fail
    obtain ⟨s,_,_,take⟩ := covers (-R-U)
    have nn := mul_nonneg hb.le ht
    have f := take 0 U ⟨le_rfl,by omega⟩ ⟨ord,le_rfl⟩
      (by rw [mul_zero,abs_le]; omega)
    have g := take t (max L (U-b*t)) ⟨ht,small⟩ ⟨by omega,by omega⟩
      (abs_le.mpr (by omega))
    unfold low at f g
    omega
  · intro room z
    have h := (clip K t (last b R z L) small.le).1
    exact ⟨_,h.1,h.2,fun k d => retain b R z L U K t k d hb small.le room⟩

/--
id: F4995
from: [I0697, I0699, F4947, E04951, E04952]
keywords: [smaller address, compensation bits, common digit layout, word size]

For all the old layouts, exactly half of the compensation
alphabet leaves a 15-bit first address.
-/
theorem sizes (m : ℕ) (l : 2≤m) (h : m≤15) :
    0 < B m ∧ 0 < T m ∧ K m=T m+T m ∧ B m*T m=32768 := by
  obtain ⟨pos,_,size⟩ := StripAddress.sizes m l h
  have eq : K m=T m+T m := by
    unfold K T
    rw [show 18-m=17-m+1 by omega,pow_succ,mul_two]
  rw [eq,mul_add] at size
  exact ⟨pos,by unfold T; positivity,eq,by omega⟩

/--
id: F4996
from: [I0697, I0698, I0699, F4940, F4942, F4979, F4995, E04941, E04942, E04952]
keywords: [power of two boundary, direction span, least dyadic word, compensation capacity]

With denominator at most 16383 the least feasible word has
at most fourteen bits and half the compensations suffice.
-/
theorem choose (a b : ℤ) (hb : 0<b) (cap : b≤16383)
    (left : 720995226*b≤a) (right : a≤805224406*b) :
    ∃ m, Shape m a b ∧ m≤14 ∧ (m=2 ∨ (2:ℤ)^m<2*b) ∧ 16385+6*b≤b*T m := by
  have ex : ∃ m : ℕ, 2≤m ∧ b≤(2:ℤ)^m :=
    ⟨14,by decide,by norm_num; omega⟩
  let m := Nat.find ex
  obtain ⟨l,w⟩ : 2≤m ∧ b≤(2:ℤ)^m := Nat.find_spec ex
  have h : m≤14 := Nat.find_min' ex (m:=14) ⟨by decide,by norm_num; omega⟩
  have sm : (2:ℤ)^m≤2^14 := pow_le_pow_right₀ (by decide) h
  have least : m=2 ∨ (2:ℤ)^m<2*b := by
    by_cases eq : m=2
    · exact Or.inl eq
    have less := Nat.find_min ex (show m-1 < Nat.find ex from show m-1 < m by omega)
    have u : (2:ℤ)^(m-1)<b := lt_of_not_ge fun f => less ⟨by omega,f⟩
    right
    rw [show m=m-1+1 by omega,pow_succ]
    omega
  obtain ⟨_,pos,split,_⟩ := sizes m l (by omega)
  have full : (2:ℤ)^m*T m=131072 := by
    unfold T
    rw [← pow_add,show m+(17-m)=17 by omega]
    decide
  have room : 16385+6*b≤b*T m := by
    rcases least with eq|lt
    · rw [eq]
      norm_num [T]
      omega
    have big := mul_lt_mul_of_pos_right lt pos
    have eight : (2:ℤ)^3≤T m := pow_le_pow_right₀ (by decide) (show 3≤17-m by omega)
    have e := mul_le_mul_of_nonneg_left eight hb.le
    norm_num at e
    rw [mul_assoc] at big
    omega
  refine ⟨m,⟨l,by omega,hb,w,?_,?_,?_,?_⟩,h,least,room⟩
  · unfold jump W half Q
    norm_num at sm
    omega
  · unfold jump W half Q
    norm_num at sm
    omega
  · rw [split,mul_add]
    omega
  · rw [split,mul_add]
    have := mul_le_mul_of_nonneg_right w pos.le
    omega

/--
id: F4997
from: [I0697, I0699, F4922, F4940, F4946, F4952, F4996, E04951, E04952]
keywords: [public plan, displacement range, clipped direction, shared inverse]

The actual public displacement interval of this plan fits the
truncated compensation alphabet. The interval bound suffices
even if the binary displacement function has holes.
-/
theorem existsPlan (a b E : ℤ) (hb : 0<b) (cap : b≤16383)
    (left : 720995226*b≤a) (right : a≤805224406*b)
    (cop : Int.gcd a b=1) :
    ∃ p : StripPair.Plan a b E, p.m≤14 ∧
      16385+upper p.m a b p.v-lower p.m a b p.v≤b*T p.m := by
  obtain ⟨m,f,h,_,room⟩ := choose a b hb cap left right
  obtain ⟨v,hv⟩ := StripStep.inverse a b cop
  obtain ⟨z,hz⟩ := offsets m a b v E f (by omega)
  refine ⟨⟨m,v,z,f,hv,hz⟩,h,?_⟩
  change 16385+upper m a b v-lower m a b v≤b*T m
  have := StripBits.span b v (jump m a b) m hb f.last
  unfold upper lower
  omega

end Akita.WindowWidth
