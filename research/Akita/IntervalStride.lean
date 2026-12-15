import Akita.SharedDivisor

/-! I0268. Two range lookups, a common stride and one signed source per channel. -/
namespace Akita.IntervalStride
open SharedDivisor RoundTie Finset
set_option exponentiation.threshold 256

def enc (B q C y : ℤ) : Prop := ∃ k, 0 ≤ k ∧ k ≤ q ∧ low B (y-C*k)

/--
id: F1749
from: [I0268, F1737]
keywords: [overlapping intervals, integer stride, clipped quotient]

Clipping the ordinary quotient to the last permitted start covers every
integer up to the very end of the last interval. -/
theorem image (B q C y : ℤ) (hq : 0 ≤ q) (hC : 0 < C ∧ C ≤ B) :
    enc B q C y ↔ low (B+C*q) y := by
  constructor
  · rintro ⟨k,hk,hk',a,b⟩
    have := mul_nonneg hC.1.le hk
    have := mul_le_mul_of_nonneg_left hk' hC.1.le
    unfold low
    omega
  · rintro ⟨a,b⟩
    by_cases h : y < C*q
    · have ex := (digit C 0 q y hC.1).mpr ⟨by simpa using a, h⟩
      obtain ⟨k,⟨hk,hk'⟩,e,f⟩ := ex
      exact ⟨k,hk,hk'.le,e,f.trans_le hC.2⟩
    · exact ⟨q,hq,le_rfl,by omega,by omega⟩

/--
id: F1750
from: [I0268, F1749]
keywords: [interval scaling, shift, lattice, exact coverage]

The two endpoint inequalities are necessary and sufficient for a
particular row. This statement concerns every integer input. -/
theorem exactRange (B q C M S a : ℤ) (hq : 0 ≤ q) (hC : 0 < C ∧ C ≤ B)
    (hM : 0 < M) (ha : low S a) :
    (∀ x, enc B q C (S*x+a) ↔ low M x) ↔
      S*(M-1)+a < B+C*q ∧ B+C*q ≤ S*M+a := by
  simp_rw [image B q C _ hq hC]
  unfold low at *
  have hs : 0 < S := by omega
  constructor
  · intro h
    have one := (h (M-1)).mpr ⟨by omega,by omega⟩
    have two := h M
    have := mul_nonneg hs.le hM.le
    omega
  · rintro ⟨h₁,h₂⟩ x
    have e := (mul_lt_mul_iff_right₀ hs (b:=x) (c:=M))
    have f := (mul_le_mul_iff_right₀ hs (b:=x) (c:=M-1))
    have g := (mul_le_mul_iff_right₀ hs (b:=x) (c:=-1))
    have j := (mul_le_mul_iff_right₀ hs (b:=0) (c:=x))
    rw [mul_neg_one] at g
    rw [mul_zero] at j
    omega

/--
id: F1751
from: [I0268]
keywords: [rounding band, interval shift, endpoint control]

The search over shifts can be eliminated exactly. -/
theorem band (M S L : ℤ) :
    (∃ a, low S a ∧ S*(M-1)+a < L ∧ L ≤ S*M+a) ↔ |L-S*M| < S := by
  unfold low
  rw [mul_sub,mul_one,abs_lt]
  constructor
  · rintro ⟨a,h₁,h₂⟩; omega
  · intro h; exact ⟨max 0 (L-S*M),by omega⟩

/--
id: F1752
from: [I0268]
keywords: [coprime digits, integer recovery, stride, Bezout identity]

Use only the two authenticated digits. No integrality condition on a
prover-supplied preimage is needed. -/
theorem recover (t u q B m d y h r : ℤ) (ht : 0 < t) (hu : low t u)
    (hq : B ≤ t*(q+1)+u) (cop : ∃ a b, a*t+b*d=1) (hh : low B h)
    (e : t*(y-r)=(t*m+d)*(h-u)) :
    ∃ k, 0 ≤ k ∧ k ≤ q ∧ h=t*k+u ∧ r=y-(t*m+d)*k := by
  obtain ⟨a,b,bez⟩ := cop
  let k := a*(h-u)+b*(y-r-m*(h-u))
  have hk : t*k = h-u := by
    calc
      _ = (a*t+b*d)*(h-u) + b*(t*(y-r)-(t*m+d)*(h-u)) := by unfold k;ring
      _ = h-u := by rw [bez,e];ring
  have hi := mul_le_mul_iff_right₀ ht (b:=q+1) (c:=k)
  have lo := mul_le_mul_iff_right₀ ht (b:=k) (c:=-1)
  rw [mul_neg_one] at lo
  unfold low at hu hh
  refine ⟨k,by omega,by omega,by omega,?_⟩
  have he : y-r = (t*m+d)*k := by
    apply mul_left_cancel₀ ht.ne'
    rw [e,← hk]
    ring
  omega

/--
id: F1753
from: [I0268, F1752]
keywords: [affine lookup, shared radix, one witness, signed high digit]

The scaled high digit lookup and ordinary low lookup give exactly the
bounded start relation without assuming that a committed word is short. -/
theorem twoReads (t u q B m d y : ℤ) (ht : 0 < t) (hu : low t u)
    (hq : t*q+u < B ∧ B ≤ t*(q+1)+u) (cop : ∃ a b, a*t+b*d=1) :
    (∃ h r, low B h ∧ low B r ∧ t*(y-r)=(t*m+d)*(h-u)) ↔ enc B q (t*m+d) y := by
  constructor
  · rintro ⟨h,r,hh,hr,e⟩
    obtain ⟨k,hk,hk',_,rfl⟩ := recover _ _ _ _ _ _ _ _ _ ht hu hq.2 cop hh e
    exact ⟨k,hk,hk',hr⟩
  · rintro ⟨k,hk,hk',h⟩
    have := mul_le_mul_of_nonneg_left hk' ht.le
    have := mul_nonneg ht.le hk
    exact ⟨t*k+u,y-(t*m+d)*k,⟨by have := hu.1;omega,by omega⟩,h,by ring⟩

/--
id: F1754
from: [I0268]
keywords: [counterexample, coprimality, invalid lookup, interval overhang]

Dropping coprimality can admit the first forbidden input even with
correct endpoint inequalities. -/
theorem overhang :
    (2:ℤ)*1+0<4 ∧ (4:ℤ)≤2*(1+1)+0 ∧ (1:ℤ)*(6-1)+0 < 4+2*1 ∧ (4:ℤ)+2*1 ≤ 1*6+0 ∧
    low 4 3 ∧ (2:ℤ)*(1*6+0-3)=2*(3-0) ∧ ¬low 6 6 := by
  unfold low
  decide

/--
id: F1755
from: [I0268, F0648]
keywords: [nearest division, negative ties, parity, shared denominator]

Removing a row parity bit from the doubled slack halves the interval. -/
theorem half (n Z o p e : ℤ) (hz : 0 < Z) (hp : 2*p+e=Z) (he : low 2 e) :
    low Z (n+p-Z*o) ↔ o=(2*n+Z)/(2*Z) := by
  rw [← Quotient.rounding n Z o Z (by omega)]
  unfold Quotient.hi Quotient.lo low
  unfold low at he
  rw [mul_assoc 2 Z o]
  omega

/--
id: F1756
from: [I0268, F0058]
keywords: [shared row, parity, modular lifting, range proof]

The parity row and two half-denominator parts imply the integer equation. -/
theorem parity (Z j l e : ℤ) (hz : 0 < Z ∧ Z ≤ 2^22)
    (hj : low 33 j) (hl : low 65536 l) (he : low 2 e)
    (eq : ((2*(65536*j+l)+e : ℤ) : ZMod P) = (Z : ZMod P)) :
    2*(65536*j+l)+e=Z := by
  apply Parity.no_wrap (M:=2^24) _ _ (by decide) eq
  · unfold low at *;rw [abs_le];omega
  · rw [abs_le];omega

/--
id: F1757
from: [I0268, F0058]
keywords: [interval endpoints, modular lift, malicious row, shared scale]

The scale and upper cap are bounded using only the checked row fields.
The stride may exceed the digit width for a dishonest row. -/
theorem rowLift (Z t q d m a g b w : ℤ) (hz : 0 < Z ∧ Z ≤ 2^22)
    (ht : 1 ≤ t ∧ t ≤ 41) (hq : low 65536 q) (hd : 1 ≤ d ∧ d ≤ t)
    (hm : low 65536 m) (ha : low 65536 a) (hg : low 65536 g)
    (hb : low 2048 b) (hw : low 65536 w)
    (scale : ((t*(a+g+1) : ℤ) : ZMod P) = ((b+1 : ℤ) : ZMod P))
    (cap : (((a+g+1)*Z+a-65536-(t*m+d)*q : ℤ) : ZMod P) = (w : ZMod P)) :
    t*(a+g+1) ≤ 2048 ∧ 65536+(t*m+d)*q ≤ (a+g+1)*Z+a ∧
      1 ≤ t*m+d ∧ t*m+d ≤ 2^22 := by
  unfold low at *
  have hm' := mul_le_mul ht.2 hm.2.le hm.1 (by decide)
  have cm := mul_nonneg (show 0 ≤ t by omega) hm.1
  have sc : t*(a+g+1)=b+1 := by
    apply Parity.no_wrap (M:=2^24) _ _ (by decide) scale
    · have lo := mul_nonneg (by omega : 0 ≤ t) (by omega : 0 ≤ a+g+1)
      have hi := mul_le_mul ht.2 (show a+g+1 ≤ 2^17 by omega) (by omega) (by decide)
      rw [abs_le];omega
    · rw [abs_le];omega
  have ca : (a+g+1)*Z+a-65536-(t*m+d)*q=w := by
    apply Parity.no_wrap (M:=2^40) _ _ (by decide) cap
    · have lo := mul_nonneg (by omega : 0 ≤ a+g+1) hz.1.le
      have hi := mul_le_mul (by omega : a+g+1 ≤ 2^17) hz.2 hz.1.le (by decide)
      have lq := mul_nonneg (by omega : 0 ≤ t*m+d) hq.1
      have uq := mul_le_mul (by omega : t*m+d ≤ 2^22) hq.2.le hq.1 (by decide)
      rw [abs_le];omega
    · rw [abs_le];omega
  omega

/--
id: F1758
from: [I0268, F0058]
keywords: [field lift, cleared denominator, one signed plane, low remainder]

Clear the unknown preimage before applying the size bound. -/
theorem channelLift (S t a C h u r x : ℤ) (hs : 0 < S) (ht : 1 ≤ t ∧ t ≤ 41)
    (hst : t*S ≤ 2048) (ha : low S a) (hc : 1 ≤ C ∧ C ≤ 2^22)
    (hh : low 65536 h) (hu : low t u) (hr : low 65536 r) (hx : |x| ≤ 2^48)
    (e : ((t*(S*x+a-r) : ℤ) : ZMod P) = ((C*(h-u) : ℤ) : ZMod P)) :
    t*(S*x+a-r)=C*(h-u) := by
  unfold low at *
  have ht' : 0 ≤ t := by omega
  have top := mul_le_mul_of_nonneg_right ht.1 hs.le
  rw [one_mul] at top
  apply Parity.no_wrap (M:=2^60) _ _ (by decide) e
  · have m : |t*S*x| ≤ (2048:ℤ)*2^48 := by
      rw [abs_mul,abs_of_nonneg (mul_nonneg ht' hs.le)]
      exact mul_le_mul hst hx (abs_nonneg _) (by decide)
    have v : |t*(a-r)| ≤ (41:ℤ)*65536 := by
      rw [abs_mul,abs_of_nonneg ht']
      exact mul_le_mul ht.2 (by rw [abs_le];omega) (abs_nonneg _) (by decide)
    rw [show t*(S*x+a-r)=t*S*x+t*(a-r) by ring]
    exact (abs_add_le _ _).trans (by omega)
  · rw [abs_mul,abs_of_pos (by omega : 0 < C)]
    exact (mul_le_mul hc.2 (show |h-u| ≤ 65536 by rw [abs_le];omega)
      (abs_nonneg _) (by decide)).trans (by decide)

/--
id: F1759
from: [I0268, F1752, F1755, F1758]
keywords: [Akita, shared denominator, one witness, virtual low word, soundness]

Apply the cleared two-digit equation to a channel. The upper cap suffices
for soundness. A malicious row with holes cannot extend the interval. -/
theorem sound (n Z o p e S t q C a u h r : ℤ) (hz : 0 < Z ∧ Z ≤ 2^22)
    (hn : |n| ≤ 2^47) (ho : |o| ≤ 2^23) (hp : 2*p+e=Z) (he : low 2 e)
    (ht : 1 ≤ t ∧ t ≤ 41) (hu : low t u) (hq : 65536 ≤ t*(q+1)+u)
    (hc : 1 ≤ C ∧ C ≤ 2^22) (cop : ∃ i j, i*t+j*C=1)
    (ha : low S a) (hst : t*S ≤ 2048) (cap : 65536+C*q ≤ S*Z+a)
    (hh : low 65536 h) (hr : low 65536 r)
    (eq : ((t*(S*(n+p-Z*o)+a-r) : ℤ) : ZMod P) = ((C*(h-u) : ℤ) : ZMod P)) :
    o=(2*n+Z)/(2*Z) := by
  rw [← half n Z o p e hz.1 hp he]
  have vo : |Z*o| ≤ (2:ℤ)^22*2^23 := by
    rw [abs_mul,abs_of_pos hz.1]; exact mul_le_mul hz.2 ho (abs_nonneg _) (by decide)
  have hx : |n+p-Z*o| ≤ 2^48 := by
    rw [abs_le] at hn vo ⊢; unfold low at he; omega
  have hs : 0 < S := lt_of_le_of_lt ha.1 ha.2
  have er := channelLift S t a C h u r _ hs ht hst ha hc hh hu hr hx eq
  have got := recover t u q 65536 0 C (S*(n+p-Z*o)+a) h r (by omega) hu hq cop hh
    (by simpa only [mul_zero,zero_add] using er)
  rw [mul_zero,zero_add] at got
  obtain ⟨k,hk,top,_,ev⟩ := got
  have := mul_nonneg (by omega : 0 ≤ C) hk
  have := mul_le_mul_of_nonneg_left top (by omega : 0 ≤ C)
  have := mul_lt_mul_iff_right₀ hs (b:=n+p-Z*o) (c:=Z)
  have neg := mul_le_mul_iff_right₀ hs (b:=n+p-Z*o) (c:=-1)
  rw [mul_neg_one] at neg
  unfold low at *
  omega

/--
id: F1760
from: [I0268]
keywords: [coprime lookup, stride, Bezout identity]

The row table needs only the coprime residue of the stride. -/
theorem strideUnit (t m d : ℤ) (h : ∃ i j, i*t+j*d=1) :
    ∃ i j, i*t+j*(t*m+d)=1 := by
  obtain ⟨i,j,e⟩ := h
  exact ⟨i-j*m,j,by rw [← e];ring⟩

/--
id: F1761
from: [I0268, F0704]
keywords: [attention, row projection, signed high, transpose, bilinear bracket]

Project the doubled low expression and the high expression together.
Only the coefficient of one value sum changes per row. -/
theorem project {R J D : Type*} [CommRing R] [Fintype J] [Fintype D]
    (w : J → R) (v : J → D → R) (o k x : D → R) (S C t u a e A H : R)
    (unit : ∑ i, x i = 1) :
    (∑ i, x i * (A*S * Winner.lower w v o i + (H*t-2*A*C)*k i + (A*(2*a-S*e)+H*u))) =
      (∑ j, w j * (2*(A*S)*(Readback.dot x (v j) - Readback.dot x o) + A*S)) +
        (H*t-2*A*C)*Readback.dot x k + (A*(2*a-S*e)+H*u) := by
  have key := Winner.slacks w v o (A*S) 0 x unit
  simp only [zero_mul,add_zero,sub_zero] at key
  simp_rw [mul_add (x _),sum_add_distrib]
  rw [key,← sum_mul,← sum_mul,unit,one_mul,one_mul]
  congr 1
  congr 1
  unfold Readback.dot
  rw [mul_sum]
  exact sum_congr rfl fun _ _ => by ring

/--
id: F1762
from: [I0268]
keywords: [field cancellation, signed high, virtual low, denominator clearing]

The same field preimage must be used in both lookups. It may be unbounded
when eliminating it to invoke the integer lift. -/
theorem eliminate {R : Type*} [CommRing R] (t u k C h r y : R)
    (hi : h=t*k+u) (lo : r=y-C*k) : t*(y-r)=C*(h-u) := by
  rw [hi,lo]
  ring

end Akita.IntervalStride
