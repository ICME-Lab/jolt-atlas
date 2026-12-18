import Akita.OctalAddress

/-! I0701. A signed bank accepts any bounded lift of its
first residue. Specialize this freedom to a mixed-radix price. -/
namespace Akita.OctalFrame
open StripFrame StripStep
open StripGrid (ok val Shape K Digit jump ends image)
open StripBits (mid)
open RadixUpper (chunks)
open SharedDivisor (low)

def line (m : ℕ) (a b v : ℤ) (d : ℤ → ℤ) (i : Digit) :=
  d i.r+mid b (v*jump m a b)*i.t
def lowEnd (m : ℕ) (a b v l : ℤ) := l+min (mid b (v*jump m a b)) 0
def highEnd (m : ℕ) (a b v u : ℤ) := u+max (mid b (v*jump m a b)) 0

/--
id: F5044
from: [I0697, I0701, F4936, F4937, F4943, F4944, F4945, E04975]
keywords: [arbitrary displacement, congruence lift, endpoint pinning, independent bank]

Only the interval and the congruence of the first lift matter.
All digits are fixed by a boundary, so no regularity or injectivity
hypothesis on the lift is required.
-/
theorem frame (m : ℕ) (a b v l u : ℤ) (p : Shape m a b) (d : ℤ → ℤ)
    (range : ∀ r, low (2^m) r → l≤d r ∧ d r≤u)
    (law : ∀ r, low (2^m) r → along b v r (d r)) :
    Frame (ok m) (val m a b) (line m a b v d) a b v
      (lowEnd m a b v l) (highEnd m a b v u) := by
  refine ⟨fun i h => (image m a b _ p).mp ⟨i,h,rfl⟩,fun r => (image m a b r p).mpr,?_,?_,?_⟩
  · intro i h
    obtain ⟨lo,hi⟩ := range i.r h.1
    have t : i.t=0 ∨ i.t=1 := by have := h.2.2; unfold low at this; omega
    unfold lowEnd highEnd line
    rcases t with t|t <;> rw [t] <;> simp only [mul_zero,mul_one] <;> omega
  · intro i h
    obtain ⟨r,hr⟩ := law i.r h.1
    obtain ⟨s,hs⟩ := (StripBits.centered b v (jump m a b) p.pos).1
    refine ⟨r+s*i.t-v*i.j,?_⟩
    unfold line val
    linear_combination hr+i.t*hs
  · intro i j h w eq hit
    apply congrArg (line m a b v d)
    rw [abs_eq_max_neg] at hit
    rcases (show val m a b j= -half a ∨ val m a b j=half a by omega) with l|r
    · exact ((ends m a b p i h).1 (eq.trans l)).trans ((ends m a b p j w).1 l).symm
    · exact ((ends m a b p i h).2 (eq.trans r)).trans ((ends m a b p j w).2 r).symm

def disp (m : ℕ) (a b v : ℤ) :=
  line m a b v (RadixFold.move b v 0 (chunks m))

structure Plan (a b E : ℤ) where
  m : ℕ
  v : ℤ
  z : ℤ → ℤ
  shape : Shape m a b
  hi : m≤14
  unit : b ∣ 1+a*v
  offset : ∀ e, live a E e → ∀ i, ok m i →
    run a b v 8192 (K m) E e (val m a b i) (z e+disp m a b v i)

/--
id: F5045
from: [I0697, I0699, I0700, I0701, F4922, F4936, F4996, F5030, F5031, F5033, F5034, F5044, E04975]
keywords: [octal plan, shared shifts, reduced representative, public parameters]

The four fixed octal digits admit a common row plan at every
reduced scale in the band. The author needs radius 8192 only.
-/
theorem existsPlan (a b E : ℤ) (hb : 0<b) (cap : b≤16383)
    (l : 720995226*b≤a) (h : a≤805224406*b)
    (cop : Int.gcd a b=1) : Nonempty (Plan a b E) := by
  obtain ⟨m,p,hi,least,_⟩ := WindowWidth.choose a b hb cap l h
  obtain ⟨v,hv⟩ := StripStep.inverse a b cop
  let L := RadixFold.floor b v 0 (chunks m)
  let U := L+RadixPrice.price b v 0 (chunks m)
  have f := frame m a b v L U p (RadixFold.move b v 0 (chunks m))
    (fun r _ => RadixFold.band _ _ _ _ _) (by
      intro r hr
      rw [← (RadixUpper.layout m hi).1] at hr
      simpa only [pow_zero,one_mul] using RadixFold.law b v 0 (chunks m) r hb hr)
  have cap' := RadixUpper.room m b v (jump m a b) hb p.first hi least
  obtain ⟨z,hz⟩ := shifts _ _ _ a b v 8192 (K m) E _ _ f (by omega) hb (by decide) (by
    unfold lowEnd highEnd U
    rw [abs_eq_max_neg] at cap'
    omega)
  exact ⟨⟨m,v,z,p,hi,hv,hz⟩⟩

end Akita.OctalFrame
