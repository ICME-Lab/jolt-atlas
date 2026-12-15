import Akita.WeightedRound
import Akita.SelectedKeys
import Akita.IntervalStride

/-! I0269. Independent client targets at a common Akita opening point.
Keep a product local to one side of the bank bit. -/
namespace Akita.AddressBanks
open Polynomial Finset
noncomputable section
variable {F I J H : Type*} [Field F]

def atBit (x a b : F) : F := (1-x)*a+x*b

/--
id: F1763
from: [I0269]
keywords: [Akita, address bit, bank interpolation, nonlinear endpoint]

Two checks on different banks can share one final coordinate for all
physical polynomials. Neither check needs to be linear. -/
theorem split (A B : (I → F) → F) (w : F → I → F) :
    (∑ b ∈ ({false,true} : Finset Bool),
      let t : F := if b then 1 else 0
      atBit t (A (w t)) (B (w t))) = A (w 0) + B (w 1) := by
  simp [atBit]

def line (p q : F[X]) : F[X] := (1-X)*p+X*q

/--
id: F1764
from: [I0269, F1763]
keywords: [bank address, common point, evaluation]

Specialization at the bank challenge uses the same field point on both sides. -/
theorem evalLine (p q : F[X]) (z : F) :
    (line p q).eval z = atBit z (p.eval z) (q.eval z) := by
  simp [line,atBit]

/--
id: F1765
from: [I0269]
keywords: [sumcheck, degree, address interpolation]

A selector on the last axis costs at most one additional degree. -/
theorem degreeLine {d : ℕ} (p q : F[X]) (hp : p.natDegree ≤ d) (hq : q.natDegree ≤ d) :
    (line p q).natDegree ≤ d+1 := by
  have lin : (1-X : F[X]).natDegree ≤ 1 := (natDegree_sub_le ..).trans (by simp)
  unfold line
  exact (natDegree_add_le ..).trans (max_le
    ((natDegree_mul_le ..).trans ((Nat.add_le_add lin hp).trans (by omega)))
    ((natDegree_mul_le ..).trans (by rw [natDegree_X];omega)))

/--
id: F1766
from: [I0269, F0732]
keywords: [quadratic sumcheck, Boolean selector, recipient]

The original difference and curvature messages work for a designated slot
even when its bit is zero or one. -/
theorem keep (p : F[X]) (hp : p.natDegree ≤ 2) (b : Bool) (y : F) :
    WeightedRound.update (if b then 1 else 0) (p.eval (if b then 1 else 0))
      (p.eval 1-p.eval 0) (p.coeff 2) y = p.eval y := by
  have a := WeightedRound.complete (if b then 1 else 0) y p hp
  cases b <;> simpa using a

/--
id: F1767
from: [I0269, F1765]
keywords: [address sumcheck, bank error, bad challenges]

For a false incoming ordinary sum the last bank check can agree with
a message of the stated degree at no more than d+1 challenges. -/
theorem bankBad {d : ℕ} (p q m : F[X]) (hp : p.natDegree ≤ d) (hq : q.natDegree ≤ d)
    (hm : m.natDegree ≤ d+1) (bad : m.eval 0 + m.eval 1 ≠ p.eval 0 + q.eval 1)
    (s : Finset F) (ok : ∀ r ∈ s, m.eval r = (line p q).eval r) : s.card ≤ d+1 := by
  by_contra! h
  have e := eq_of_natDegree_lt_card_of_eval_eq' m (line p q) s ok
    (lt_of_le_of_lt (max_le hm (degreeLine p q hp hq)) h)
  apply bad
  simp [e,line]

/--
id: F1768
from: [I0269]
keywords: [mixed difference, role alignment, bilinear obstruction]

A cross-bank product is not a sum of two independent bank functions.
The four Boolean corners already witness the obstruction. -/
theorem crossing (a b : F → F) : ¬∀ x y : F, x*y=a x+b y := by
  intro h
  have key : (1:F)=0 := by
    calc
      (1:F) = 1*1-1*0-0*1+0*0 := by ring
      _ = (0:F) := by rw [h 1 1,h 1 0,h 0 1,h 0 0];ring
  exact one_ne_zero key

/--
id: F1769
from: [I0269]
keywords: [broadcast, reference slice, linear check, copy constraint]

Subtract a public reference slice using one linear functional on all
columns. This works for arbitrarily weighted omitted coordinates. -/
theorem compareSlice [Fintype I] [DecidableEq I] (a w : I → F) (j : I)
    (unit : ∑ i, a i=1) :
    ∑ i, (a i - if i=j then 1 else 0)*w i = ∑ i, a i*(w i - w j) := by
  simp only [sub_mul,mul_sub,sum_sub_distrib,← sum_mul,unit,one_mul,ite_mul,zero_mul]
  simp

/--
id: F1770
from: [I0269, F1769]
keywords: [broadcast, copy check, Boolean cube]

All point tests vanish exactly for a constant extension. -/
theorem allSlices [Fintype I] [DecidableEq I] (w : I → F) (j : I) :
    (∀ a : I → F, ∑ i, a i=1 → ∑ i, (a i - if i=j then 1 else 0)*w i=0) ↔
      ∀ i, w i=w j := by
  constructor
  · intro h i
    let a : I → F := fun k => if k=i then 1 else 0
    have e : ∑ k, a k=1 := by simp [a]
    have h₁ := h a e
    rw [compareSlice a w j e] at h₁
    simpa [a,ite_mul,sub_eq_zero] using h₁
  · intro h a e
    rw [compareSlice a w j e]
    exact sum_eq_zero fun i _ => by rw [h i, sub_self,mul_zero]

/--
id: F1771
from: [I0269]
keywords: [copy consistency, degree separation, sumcheck soundness]

The ideal polynomial may have higher degree on a dishonest broadcast.
Charge the maximum of that bound and the wire bound. -/
theorem malformed (p m : F[X]) (hp : p.natDegree ≤ 10) (hm : m.natDegree ≤ 3)
    (bad : m.eval 0 + m.eval 1 ≠ p.eval 0 + p.eval 1)
    (s : Finset F) (ok : ∀ r ∈ s, m.eval r = p.eval r) : s.card ≤ 10 := by
  by_contra! h
  have e := eq_of_natDegree_lt_card_of_eval_eq' m p s ok
    (lt_of_le_of_lt (max_le (hm.trans (by decide)) hp) h)
  exact bad (by rw [e])

/--
id: F1772
from: [I0269]
keywords: [selector challenge, affine batching, false endpoint]

When one already announced bit projection is wrong, fixing all the
other coefficients leaves at most one successful coefficient for it. -/
theorem pivot (x y rest : F) (bad : x ≠ y) (a b : F)
    (ha : rest+a*(x-y)=0) (hb : rest+b*(x-y)=0) : a=b := by
  apply mul_right_cancel₀ (sub_ne_zero.mpr bad)
  exact add_left_cancel (ha.trans hb.symm)

/--
id: F1773
from: [I0269, F0058]
keywords: [translated limb, complementary range, integer lift, first maximum]

Both field digits must be authenticated separately before their sum
can impose a smaller upper limit. -/
theorem capped (x y c : ℤ) (hx : SharedDivisor.low 131072 x)
    (hy : SharedDivisor.low 131072 y) (hc : SharedDivisor.low 65536 c)
    (h : ((x+y : ℤ) : ZMod RoundTie.P) = (c : ZMod RoundTie.P)) :
    0 ≤ x ∧ x ≤ c := by
  unfold SharedDivisor.low at *
  have := Parity.no_wrap (M:=262144) (by rw [abs_le];omega) (by rw [abs_le];omega)
    (by decide) h
  omega

/--
id: F1774
from: [I0269]
keywords: [vocabulary gap, first maximum, 37 bits, signed source]

Three offset digits cover precisely the 37-bit gap interval. -/
theorem gap (x : ℤ) :
    (∃ a b c, SharedDivisor.low 65536 a ∧ SharedDivisor.low 65536 b ∧
      SharedDivisor.low 32 c ∧ x=a+65536*b+4294967296*c) ↔ SharedDivisor.low (2^37) x := by
  unfold SharedDivisor.low
  constructor
  · rintro ⟨a,b,c,u,v,w,rfl⟩; omega
  · intro h
    exact ⟨x%65536,(x/65536)%65536,x/4294967296,by omega⟩

/--
id: F1775
from: [I0269]
keywords: [address packing, role count, conditional arithmetic, message count]

The counts refer to the indicated two-bank construction before PCS bytes. -/
theorem counts :
    (282-2-10-5+12+1:ℕ)=278 ∧ 278*24=417*16 ∧ 3*256*1024+5120 ≤ 2^20 ∧
    (3*9+(9+1):ℕ)=37 ∧ 7+3*2+3=16 ∧ (294+14*2:ℕ)=322 := by decide
end
end Akita.AddressBanks
