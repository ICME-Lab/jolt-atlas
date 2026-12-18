import Akita.RadixExchange

/-! I0701. Exchange unused bits of the second word with
the active octal prefix of the first. -/
namespace Akita.OctalAddress
open RadixExchange StripFrame StripGrid
open StripAddress (branch small high encodeHigh)
open SharedDivisor (low)

def L (m : ℕ) : ℤ := 2^(m%3)
def F (m : ℕ) : ℤ := 2^(2-m%3)
def C (m : ℕ) : ℤ := 2^(3*(m/3))
def A (m : ℕ) : ℤ := 2^(16-3*(m/3))
def k (m : ℕ) (u w : ℤ) := joinHigh (L m) (F m) (C m) (w%4) u
def digit (m : ℕ) (u w l : ℤ) : Digit :=
  ⟨joinLow (L m) (C m) (w%4) u,l+65536*high (w/8),w/4%2⟩

/--
id: F5041
from: [I0697, I0700, I0701, F4947, F5032, F5038, E04972, E04974]
keywords: [word budget, active prefix, spare bits, octal alphabet]

Every width through fourteen has the same two input alphabets.
The exchanged outputs have exactly the required ranges.
-/
theorem sizes (m : ℕ) (hi : m≤14) :
    0<L m ∧ 0<F m ∧ 0<C m ∧ L m*F m=4 ∧ C m*A m=65536 ∧
    L m*C m=2^m ∧ F m*A m=K m := by
  interval_cases m <;> decide

/--
id: F5042
from: [I0697, I0701, F4949, F5038, F5041, E04974]
keywords: [all strings, rectangular decoding, signed copy, full compensation]

Every ordinary address yields a valid digit and compensation.
The high code and the virtual low retain their original meaning.
-/
theorem read (m : ℕ) (u w l : ℤ) (lo : 2≤m) (hi : m≤14)
    (h : small u w l) : ok m (digit m u w l) ∧ low (K m) (k m u w) := by
  obtain ⟨hl,hf,hc,tb,ub,rb,kb⟩ := sizes m hi
  obtain ⟨hr,hk,_⟩ := transpose _ _ _ (A m) (w%4) u hl hf hc
    (by rw [tb]; unfold low; omega) (by rw [ub]; exact h.1)
  rw [rb] at hr
  rw [kb] at hk
  exact ⟨⟨hr,(StripAddress.read m u w l lo (by omega) h).1.2⟩,hk⟩

/--
id: F5043
from: [I0697, I0701, F4950, F4951, F5038, F5041, E04974]
keywords: [address synthesis, mixed digits, high code, independent low]

Conversely every bank digit, required endpoint copy and allowed
compensation have an encoding, including the extremes of the low word.
-/
theorem write (m : ℕ) (a b E e c : ℤ) (i : Digit) (p : Shape m a b) (hi : m≤14)
    (v : ok m i) (onCopy : live a E e) (need : extremal a e (val m a b i))
    (hc : low (K m) c) :
    ∃ u w l, small u w l ∧ digit m u w l=i ∧ branch a E (w/8)=e ∧ k m u w=c := by
  obtain ⟨g,⟨lg,ug⟩,eq,br⟩ := encodeHigh m a b E e i p v onCopy need
  obtain ⟨hl,hf,hC,tb,ub,rb,kb⟩ := sizes m hi
  obtain ⟨ht,hu,rq,kq⟩ := transpose _ _ _ (A m) i.r c hl hC hf
    (by rw [rb]; exact v.1) (by rw [kb]; exact hc)
  let t := joinLow (L m) (F m) i.r c
  let u := joinHigh (L m) (C m) (F m) i.r c
  let w := t+4*i.t+8*g
  rw [tb] at ht
  rw [ub] at hu
  change low 4 t at ht
  have h := v.2.2
  unfold low at h ht
  have gw : w/8=g := by unfold w; omega
  have tw : w%4=t := by unfold w; omega
  refine ⟨u,w,i.j%65536,⟨hu,by unfold w low; omega,by unfold low; omega⟩,
    ?_,by rw [gw,br],by unfold k; rw [tw]; exact kq⟩
  unfold digit
  rw [gw,eq,tw,show w/4%2=i.t by unfold w; omega,Int.emod_add_mul_ediv]
  exact congrArg (fun r => Digit.mk r i.j i.t) rq

end Akita.OctalAddress
