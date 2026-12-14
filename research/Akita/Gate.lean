import Akita.Stopped
import Mathlib.Tactic.LinearCombination

/-! A finite alphabet for the Q4 SiLU table in the registered Qwen model.
The activation is specified here by the exact integer defect. Equality
to the 513 model constants is an external registration check. -/

namespace Akita.Gate
open RoundTie

def defect (x : ℤ) :=
  if x < 2 then 0 else if x < 4 then 1 else if x < 7 then 2 else
  if x < 11 then 3 else if x < 36 then 4 else if x < 46 then 3 else
  if x < 59 then 2 else if x < 82 then 1 else (0:ℤ)

def act (g : ℤ) := max g 0 - defect |g|

def lower (c : ℤ) :=
  if c = 0 then 0 else if c = 1 then 2 else if c = 2 then 4 else
  if c = 3 then 7 else if c = 4 then 11 else if c = 5 then 36 else
  if c = 6 then 46 else if c = 7 then 59 else if c = 8 then 82 else (4096:ℤ)

def span (c : ℤ) := if c < 8 then lower (c+1) - lower c - 1 else 0

def ok (s c a b : ℤ) :=
  (s = 0 ∨ s = 1) ∧ 0 ≤ c ∧ c ≤ 9 ∧ 0 ≤ a ∧ a < 64 ∧ 0 ≤ b ∧ b < 64 ∧
  (c < 8 → a+b = span c)

def mag (s c a b : ℤ) :=
  lower c + a + (if 8 ≤ c then 64*b else 0) + (if c = 9 then s else 0)

def decoded (s c a b : ℤ) := (1-2*s)*mag s c a b

def shortAct (s c a : ℤ) := (1-s)*(lower c%16 + a) - defect (lower c)

set_option maxHeartbeats 1200000 in
/--
id: F0217
from: [I0092, F0166]
keywords: [gate activation, integer constraints, complementary distances]

The eight inner intervals use two octal pairs as complementary distances.
The two outer intervals overlap, but every decoding stays inside the
signed interval, including the negative endpoint.
-/
theorem intervals (s c a b : ℤ) (h : ok s c a b) :
    0 ≤ mag s c a b ∧ mag s c a b ≤ 8191+s ∧
    defect (mag s c a b) = defect (lower c) := by
  obtain ⟨hs,l,u,ha,ha',hb,hb',sum⟩ := h
  interval_cases c <;> norm_num [span,mag,lower,defect] at sum ⊢ <;> split_ifs <;> omega

/--
id: F0218
from: [I0092, I0093, F0217]
keywords: [gate activation, integer constraints, cell projections]

Both projections of the same seven cells have their intended integer
meaning. Only the short activation is needed for the carry check.
-/
theorem exact (s c a b : ℤ) (h : ok s c a b) :
    -8192 ≤ decoded s c a b ∧ decoded s c a b < 8192 ∧
    act (decoded s c a b) = (1-s)*mag s c a b - defect (lower c) ∧
    16 ∣ act (decoded s c a b) - shortAct s c a := by
  obtain ⟨l,u,t⟩ := intervals s c a b h
  rcases h.1 with rfl|rfl
  · simp only [decoded,act,shortAct,mul_zero,sub_zero,one_mul,max_eq_left l,abs_of_nonneg l,t]
    refine ⟨by omega,by omega,True.intro,⟨lower c / 16 + (if 8 ≤ c then 4*b else 0),?_⟩⟩
    unfold mag
    have r := Int.emod_add_mul_ediv (lower c) 16
    split_ifs <;> omega
  · have e : decoded 1 c a b = -mag 1 c a b := by unfold decoded; ring
    rw [e]
    have nonpos : -mag 1 c a b ≤ 0 := by omega
    simp only [act,shortAct,max_eq_right nonpos,abs_neg,abs_of_nonneg l,t]
    omega

private theorem cover (s x : ℤ) (hs : s = 0 ∨ s = 1) (lo : 0 ≤ x) (hi : x ≤ 8191+s) :
    ∃ c a b, ok s c a b ∧ mag s c a b = x := by
  have small (c : ℤ) (hc : 0 ≤ c ∧ c < 8) (l : lower c ≤ x)
      (u : x < lower (c+1)) (n : lower (c+1) - lower c ≤ 64) :
      ∃ c a b, ok s c a b ∧ mag s c a b = x := by
    refine ⟨c,x-lower c,lower (c+1)-1-x,?_⟩
    simp only [ok,mag,span,if_pos hc.2,if_neg (show ¬ 8 ≤ c by omega),
      if_neg (show c ≠ 9 by omega)]
    omega
  by_cases e0 : x < 2
  · apply small 0 <;> norm_num [lower] <;> omega
  by_cases e1 : x < 4
  · apply small 1 <;> norm_num [lower] <;> omega
  by_cases e2 : x < 7
  · apply small 2 <;> norm_num [lower] <;> omega
  by_cases e3 : x < 11
  · apply small 3 <;> norm_num [lower] <;> omega
  by_cases e4 : x < 36
  · apply small 4 <;> norm_num [lower] <;> omega
  by_cases e5 : x < 46
  · apply small 5 <;> norm_num [lower] <;> omega
  by_cases e6 : x < 59
  · apply small 6 <;> norm_num [lower] <;> omega
  by_cases e7 : x < 82
  · apply small 7 <;> norm_num [lower] <;> omega
  by_cases e8 : x < 4096+s
  · exact ⟨8,(x-82)%64,(x-82)/64,by norm_num [ok,mag,lower]; omega⟩
  · exact ⟨9,(x-4096-s)%64,(x-4096-s)/64,by norm_num [ok,mag,lower]; omega⟩

/--
id: F0219
from: [I0092, F0217]
keywords: [gate activation, integer constraints, 14-bit coverage]

Coverage is over every signed 14-bit gate, without sampling.
-/
theorem coverage (g : ℤ) (h : -8192 ≤ g ∧ g < 8192) :
    ∃ s c a b, ok s c a b ∧ decoded s c a b = g := by
  by_cases pos : 0 ≤ g
  · obtain ⟨c,a,b,v,e⟩ := cover 0 g (Or.inl rfl) pos (by omega)
    exact ⟨0,c,a,b,v,by simp [decoded,e]⟩
  · obtain ⟨c,a,b,v,e⟩ := cover 1 (-g) (Or.inr rfl) (by omega) (by omega)
    exact ⟨1,c,a,b,v,by unfold decoded; rw [e]; ring⟩

/--
id: F0220
from: [I0092, F0166, F0219]
keywords: [gate activation, integer constraints, octal encoding]

A sign, a five-way key, a branch bit and four ordinary octal digits
suffice. All seven are stored after subtracting four.
-/
theorem cells (s c a b : ℤ) (h : ok s c a b) :
    0 ≤ c/2 ∧ c/2 < 5 ∧ 0 ≤ c%2 ∧ c%2 < 2 ∧
    2*(c/2)+c%2 = c ∧
    (∀ x ∈ [a,b], 0 ≤ x/8 ∧ x/8 < 8 ∧ 0 ≤ x%8 ∧ x%8 < 8 ∧ x%8+8*(x/8)=x) ∧
    (∀ x ∈ [s,c/2,c%2,a/8,a%8,b/8,b%8], box (x-4)) := by
  unfold ok at h
  simp only [List.mem_cons,List.not_mem_nil,or_false,box]
  refine ⟨by omega,by omega,by omega,by omega,by omega,?_,?_⟩ <;> intros <;> omega

/--
id: F0221
from: [I0093, F0058]
keywords: [gate activation, integer constraints, integer lift]

A field equality on a three-cell carry is an integer equality.
The other two cells store the centered low four bits.
-/
theorem lift (a u z t : ℤ) (ha : -4 ≤ a ∧ a ≤ 78) (hu : 0 ≤ u ∧ u < 64)
    (hz : -8 ≤ z ∧ z < 8) (ht : -64 ≤ t ∧ t < 448)
    (e : ((a*u : ℤ) : ZMod P) = ((16*t + z : ℤ) : ZMod P)) : a*u = 16*t+z := by
  apply Parity.no_wrap (M:=8192) _ _ (by decide) e
  · rw [abs_le]
    constructor <;> nlinarith
  · rw [abs_le]
    omega

/--
id: F0222
from: [I0093, F0218]
keywords: [gate activation, integer constraints, carry bound]

The low activation and carry bounds are sufficient for every legal
encoding and every signed 20-bit up value.
-/
theorem carryFits (s c a b u : ℤ) (h : ok s c a b) (hu : 0 ≤ u ∧ u < 64) :
    -4 ≤ shortAct s c a ∧ shortAct s c a ≤ 78 ∧
    -64 ≤ (shortAct s c a*u+8)/16 ∧ (shortAct s c a*u+8)/16 < 448 := by
  have small : -4 ≤ shortAct s c a ∧ shortAct s c a ≤ 78 := by
    obtain ⟨hs,_,_,_,_,_⟩ := h
    rcases hs with rfl|rfl <;> norm_num [shortAct,defect] <;> split_ifs <;> omega
  have prod : -252 ≤ shortAct s c a*u ∧ shortAct s c a*u ≤ 4914 := by
    constructor <;> nlinarith
  omega

/--
id: F0223
from: [I0093, F0221]
keywords: [gate activation, integer constraints, exact rounding]

Small congruences ensure that division means actual integer rounding.
This is the only use of the three-cell carry.
-/
theorem rounding (A a U u z t : ℤ) (ha : 16 ∣ A-a) (hu : 16 ∣ U-u)
    (hz : -8 ≤ z ∧ z < 8) (e : a*u = 16*t+z) :
    16*((A*U+8)/16)+z = A*U := by
  obtain ⟨p,hp⟩ := ha
  obtain ⟨q,hq⟩ := hu
  have eq : A*U = 16*(t+p*U+a*q)+z := by
    linear_combination e + U*hp + a*hq
  omega

/--
id: F0224
from: [I0093, F0218, F0223]
keywords: [gate activation, integer constraints, 20-bit operand]

The activation times any signed 20-bit operand automatically meets
the signed 30-bit bound after the Q4 division.
-/
theorem autoBound (g u : ℤ) (hg : -8192 ≤ g ∧ g < 8192)
    (hu : -524288 ≤ u ∧ u < 524288) :
    -(2:ℤ)^29 ≤ (act g*u+8)/16 ∧ (act g*u+8)/16 < 2^29 := by
  have b : -4 ≤ act g ∧ act g ≤ 8191 := by
    unfold act defect
    split_ifs <;> omega
  have mul : -(2:ℤ)^32 ≤ act g*u ∧ act g*u ≤ 2^32 := by
    constructor <;> nlinarith
  omega

/--
id: F0225
from: [I0087, I0093]
keywords: [gate activation, integer constraints, remainder counterexample]

A claimed remainder in range is not sufficient by itself. A field
solution can represent a noninteger quotient even at a zero product.
-/
theorem badRemainder :
    (16:ℚ)*(-1/16)+1=0 ∧ ¬ ∃ j : ℤ, 16*j+1=0 := by
  constructor
  · norm_num
  · omega

end Akita.Gate
