import Akita.RadixFeatures
import Akita.OctalPair
import Akita.WindowPair

/-! I0701. A joint linear read of direction and upper source.
Both addresses use functions on the same sixteen-bit alphabet. -/
namespace Akita.OctalAffine
open RadixFeatures OctalAddress OctalFrame OctalPair
open StripAddress (branch high)
open StripGrid (jump val)
open StripFrame (half)
open SharedDivisor (low)

def turn (w : ℤ) := w/4%2
def left (w : ℤ) : ℤ := if w/8=8190 then 1 else 0
def right (w : ℤ) : ℤ := if w/8=8191 then 1 else 0
def smallBits (w : ℤ) := digits 1 2 (w%4)
def bank (w : ℤ) :=
  8192*(w-smallBits w-4*turn w)-65536*(8190*left w+2*right w)
def correct (a E : ℤ) (f : ℤ → ℤ) (w : ℤ) :=
  f 0+(f (branch a E 8190)-f 0)*left w+(f (branch a E 8191)-f 0)*right w

/--
id: F5058
from: [I0697, I0699, I0701, F4948, F4999, F5054, E04978]
keywords: [high code, affine correction, fixed indicators, low bits]

The three bits and two indicators suffice for the entire second
word, including an arbitrary public function of its active branch.
-/
theorem highCode (a E w : ℤ) (f : ℤ → ℤ) :
    smallBits w=w%4 ∧ bank w=65536*high (w/8) ∧
    correct a E f w=f (branch a E (w/8)) := by
  have h : smallBits w=w%4 := by
    rw [smallBits,RadixFeatures.project]
    norm_num
  refine ⟨h,?_,(WindowPair.flags a E (w/8) f).symm⟩
  unfold bank left right high turn
  rw [h]
  split_ifs <;> omega

/--
id: F5059
from: [I0697, I0701, F5054, F5058, E04978]
keywords: [common dictionary, shared octal function, two addresses, first digit]

On the common alphabet the first octal digit already belongs to
the three-bit span. This concerns functions, not the number of reads.
-/
theorem shared (w : ℤ) : digitAt 3 0 w=smallBits w+4*turn w := by
  rw [(highCode 0 0 w id).1]
  norm_num [digitAt,turn]
  omega

variable {a b E : ℤ}
def delta (p : Plan a b E) (u w : ℤ) :=
  shift b p.v 0 1 (p.m%3) (w%4)+shift b p.v (p.m%3) 3 (p.m/3) u+
  StripBits.mid b (p.v*jump p.m a b)*turn w

/--
id: F5060
from: [I0700, I0701, F5044, F5045, F5057, E04978]
keywords: [mixed shift, binary steps, octal steps, terminal displacement]

Two prefix sums and one bit give the signed lift contribution.
-/
theorem displacement (p : Plan a b E) (u w : ℤ) :
    delta p u w=disp p.m a b p.v (digit p.m u w 0) := by
  unfold delta disp line digit turn
  rw [← (octal b p.v (w%4) u p.m).2.2]

def exchanged (m : ℕ) (u w α β : ℤ) :=
  C m*(β*smallBits w+(L m*α-β)*digits 1 (m%3) (w%4))+
  L m*(β*F m*u+(C m*α*L m-β*F m)*digits 3 (m/3) u)

/--
id: F5061
from: [I0514, I0701, F3460, F5040, F5057, F5058, E04978]
keywords: [cleared request, shared prefixes, fixed functions, transposed digits]

The same sums with ordinary place weights give a joint linear
request on the active residue and its compensation.
-/
theorem exchange (m : ℕ) (u w α β : ℤ) :
    exchanged m u w α β=L m*C m*(α*(digit m u w 0).r+β*k m u w) := by
  obtain ⟨r,s,_⟩ := octal 1 0 (w%4) u m
  unfold exchanged
  rw [(highCode 0 0 w id).1,← r,← s]
  exact (RadixExchange.weighted _ _ _ _ _ _ _).symm

def linear (p : Plan a b E) (α β u w : ℤ) :=
  let D := b*α+a*β
  L p.m*C p.m*(correct a E (fun e => D*p.z e+β*e) w+D*delta p u w+
    β*(b*bank w+jump p.m a b*turn w-half a))+
    exchanged p.m u w β (D*b)

/--
id: F5062
from: [I0310, I0529, I0657, I0697, I0701, F5046, F5047, F5057, F5058, F5060, F5061, E04976, E04978]
keywords: [affine reader, four octal digits, five fixed functions, unit low]

A single public linear form reconstructs any weighted pair.
The clearing factor is b times the active width in values.
The low source can still be added with coefficient one.
-/
theorem request (p : Plan a b E) (α β u w l : ℤ) (hu : low 65536 u) (hw : low 65536 w) :
    linear p α β u w+L p.m*C p.m*b*β*l=
      L p.m*C p.m*b*(α*dir p u w+β*(top p u w+l)) := by
  dsimp only [linear]
  rw [exchange,displacement,(highCode a E w (fun e => (b*α+a*β)*p.z e+β*e)).2.2,
    (highCode a E w id).2.1]
  have t := cleared p u w hu hw
  unfold dir val at t
  unfold dir turn
  simp only [digit] at t ⊢
  linear_combination -L p.m*C p.m*β*t

end Akita.OctalAffine
