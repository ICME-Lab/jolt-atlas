import Akita.RadixLayout
import Akita.WindowWidth

/-! I0700. A universal 48-bit plan uses just four octal
returns from the first word. Its top nibble is implicit. -/
namespace Akita.RadixUpper
open StripBits RadixPrice RadixLayout
open RadiusCrossing (rn)

def chunks (m : ℕ) := List.replicate (m%3) 1 ++ List.replicate (m/3) 3
def volume (xs : List ℕ) := (xs.map fun j => (2:ℤ)^j-1).sum

/--
id: F5027
from: [I0697, I0700, F3498, F4937, F4938, E04963]
keywords: [even radix, centered step, amortized spread, integer nearest]

In any even radix the current displacement limits the
magnitude of the next one, independently of tie parity.
-/
theorem even (b t r : ℤ) (hb : 0<b) (hr : 0≤r) :
    2*r*|mid b t|+|mid b (2*r*t)|≤r*b := by
  have half := (centered b t 1 hb).2
  rw [mul_one] at half
  have dom : 2*r*|mid b t|≤r*b := by
    linarith only [mul_le_mul_of_nonneg_left half hr]
  have best (k : ℤ) : |mid b (2*r*t)|≤|2*r*t-b*k| :=
    sq_le_sq.mp (DiscreteRadius.best _ _ _ hb)
  rcases le_total 0 (mid b t) with p|n
  · rw [abs_of_nonneg p] at dom ⊢
    have a := best (2*r*rn t b+r)
    rw [show 2*r*t-b*(2*r*rn t b+r)=2*r*mid b t-r*b by unfold mid; ring,
      abs_of_nonpos (by omega : 2*r*mid b t-r*b≤0)] at a
    omega
  · rw [abs_of_nonpos n] at dom ⊢
    have a := best (2*r*rn t b-r)
    rw [show 2*r*t-b*(2*r*rn t b-r)=2*r*mid b t+r*b by unfold mid; ring,
      abs_of_nonneg (by linarith only [dom] : 0≤2*r*mid b t+r*b)] at a
    linarith only [a]

/--
id: F5028
from: [I0697, I0700, F4937, F4938, F4939, F5027, E04963, E04970]
keywords: [octal spread, binary prefix, fourteen residue bits, terminal stride]

Two initial bits followed by four octal digits leave two
full periods at the smallest compensation count. The last
stride may have any residue.
-/
theorem fourteen (b v s : ℤ) (hb : 0<b) :
    price b v 0 (chunks 14)+|mid b (v*s)|≤14*b := by
  have bit (i : ℕ) : 2*|step b v i|+|step b v (i+1)|≤b := by
    have h := adjacent b (v*2^i) hb
    rw [show 2*(v*2^i)=v*2^(i+1) by ring] at h
    exact h
  have oct (i : ℕ) : 8*|step b v i|+|step b v (i+3)|≤4*b := by
    have h := even b (v*2^i) 4 hb (by decide)
    rw [show 2*4*(v*2^i)=v*2^(i+3) by ring] at h
    exact h
  change 1*|step b v 0|+(1*|step b v 1|+(7*|step b v 2|+(7*|step b v 5|+
    (7*|step b v 8|+(7*|step b v 11|+0)))))+|mid b (v*s)|≤14*b
  have t : 2*|step b v 2|≤b := (centered b v (2^2) hb).2
  have c := (centered b v s hb).2
  linarith only [bit 0,bit 1,oct 2,oct 5,oct 8,oct 11,t,c,
    abs_nonneg (step b v 14),hb]

/--
id: F5029
from: [I0697, I0700, F4937, F5011, E04959, E04963]
keywords: [mixed alphabet, coarse bound, active digit maximum, independent costs]

The sum of the digit maxima alone gives a uniform coarse
bound, even when the active digits have different lengths.
-/
theorem coarse (b v : ℤ) (i : ℕ) (xs : List ℕ) (hb : 0<b) :
    2*price b v i xs≤volume xs*b := by
  induction xs generalizing i with
  | nil => simp [price,volume]
  | cons j xs ih =>
    have t : 2*|step b v i|≤b := (centered b v _ hb).2
    have h := mul_le_mul_of_nonneg_left t (sub_nonneg.mpr
      (show (1:ℤ) ≤ 2^j from one_le_pow₀ (by decide)))
    rw [show volume (j::xs)=2^j-1+volume xs by simp [volume],price,cost]
    linarith only [h,ih (i+j)]

/--
id: F5030
from: [I0699, I0700, F5020, E04959, E04963, E04970]
keywords: [fixed octal functions, shared partition, implicit nibble, binary prefix]

The same four three-bit blocks plus one implicit four-bit
block work throughout. Up to two bits of the second word
supply the initial binary digits.
-/
theorem layout (m : ℕ) (cap : m≤14) :
    (chunks m).sum=m ∧ uses 16 4 (chunks m) := by
  have w : (chunks m).sum=m := by interval_cases m <;> decide
  refine ⟨w,List.replicate (m/3) 3,4::List.replicate (4-m/3) 3,m%3,by omega,
    ?_,?_,List.perm_append_comm⟩
  · interval_cases m <;> decide
  · simp only [List.length_replicate,List.length_cons]
    omega

/--
id: F5031
from: [I0697, I0699, I0700, F4996, F5028, F5029, F5030, E04963, E04970]
keywords: [all denominators, octal grouping, compensation room, four returns]

The least layout fits every order-16383 denominator with
all signed endpoints charged. The terminal stride is arbitrary.
-/
theorem room (m : ℕ) (b v s : ℤ) (hb : 0<b)
    (lo : 2≤m) (hi : m≤14) (least : m=2 ∨ (2:ℤ)^m<2*b) :
    16385+price b v 0 (chunks m)+|mid b (v*s)|≤b*StripGrid.K m := by
  by_cases eq : m=14
  · subst m
    have := fourteen b v s hb
    norm_num [StripGrid.K] at least ⊢
    omega
  have coarse' := coarse b v 0 (chunks m) hb
  have lim : volume (chunks m)≤29 := by
    have : m≤13 := by omega
    interval_cases m <;> decide
  have h := mul_le_mul_of_nonneg_right lim hb.le
  have span := (centered b v s hb).2
  have big : (2:ℤ)^5≤StripGrid.K m :=
    pow_le_pow_right₀ (by decide) (show 5≤18-m by omega)
  have e := mul_le_mul_of_nonneg_left big hb.le
  norm_num at e
  rcases least with m2|bound
  · rw [m2] at coarse' h ⊢
    norm_num [StripGrid.K]
    omega
  have area : (2:ℤ)^m*StripGrid.K m=262144 := by
    unfold StripGrid.K
    rw [← pow_add,show m+(18-m)=18 by omega]
    decide
  have large := mul_lt_mul_of_pos_right bound (show 0<StripGrid.K m by unfold StripGrid.K; positivity)
  rw [area,mul_assoc] at large
  omega

/--
id: F5032
from: [I0697, I0699, I0700, F4996, F5022, F5030, F5031, E04963, E04970]
keywords: [four common digit returns, reduced representative, sharp layout, integer scaling]

Every reduced representative in the band with order-16383
denominator admits the fixed partition under the span test.
-/
theorem universal (a b v : ℤ) (hb : 0<b) (cap : b≤16383)
    (l : 720995226*b≤a) (h : a≤805224406*b) (unit : b ∣ 1+a*v) :
    ∃ m, StripGrid.Shape m a b ∧ uses 16 4 (chunks m) ∧ fits 16 a b v (chunks m) := by
  obtain ⟨m,f,top,least,_⟩ := WindowWidth.choose a b hb cap l h
  obtain ⟨w,ok⟩ := layout m top
  refine ⟨m,f,ok,?_⟩
  unfold fits
  rw [w]
  exact ⟨top,f.word,unit,room m b v _ hb f.first top least⟩

end Akita.RadixUpper
