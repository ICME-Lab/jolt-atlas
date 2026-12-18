import Akita.AffineProbes
import Akita.ProbeScale

/-! I0702. A dictionary must allow the two outputs for some
choice of public plan. Eliminate the choice using the residual. -/
namespace Akita.ProbeSlices
open AffineProbes ProbeScale OctalFrame OctalPair
open SharedDivisor (low)

variable {S K : Type} [Field K] [Fintype S] {T : S → ℤ → K}

def covers (T : S → ℤ → K) (u w : ℤ → ℤ) :=
  ∀ m a b, admissible m a b → ∃ p : Plan a b 0, p.m=m ∧
    reads 65536 T (fun x => top p (u x) (w x)) ∧
    reads 65536 T (fun x => dir p (u x) (w x))

def residual (m : ℕ) (a b u w : ℤ) :=
  StripGrid.val m a b (OctalAddress.digit m u w 0)+StripAddress.branch a 0 (w/8)

/--
id: F5069
from: [I0697, I0701, I0702, F5046, F5064, F5066, F5067, F5068, E04986]
keywords: [axis restriction, residual projection, choice of plan, affine cost]

The two outputs recover the same residual for every permitted
choice of inverse and signed offsets. The restriction may itself
be nonlinear as long as its outputs stay in range.
-/
theorem demand {u w : ℤ → ℤ} (fit : covers T u w)
    (bound : ∀ x, low 65536 x → low 65536 (u x) ∧ low 65536 (w x))
    (m : ℕ) (a b : ℤ) (ok : admissible m a b) :
    reads 65536 T (fun x => residual m a b (u x) (w x)) := by
  obtain ⟨p,eq,h,g⟩ := fit m a b ok
  obtain ⟨c,d,t,read⟩ := mix b (-a) h g
  refine ⟨c,d,t,fun x hx => ?_⟩
  obtain ⟨l,r⟩ := bound x hx
  have e : b*top p (u x) (w x)+ -a*dir p (u x) (w x)=residual m a b (u x) (w x) := by
    rw [cleared p _ _ l r,eq,residual]
    ring
  exact (congrArg (fun i : ℤ => (i : K)) e.symm).trans (read x hx)

abbrev N : ℤ := 760000000
def first (m : ℕ) (b : ℤ) (x : ℤ) := residual m (N*b+1) b x 0
def second (m : ℕ) (b v : ℤ) (x : ℤ) := residual m (N*b+v) b 0 x
def Z := second 2 1 1
def offset (x : ℤ) := 8192*id x+ -1*Z x
def mark (x : ℤ) := 1*Z x+ -1*second 2 1 2 x
def pair (x : ℤ) := 2*Z x+ -1*second 2 2 1 x
def single (x : ℤ) := 1*second 4 16 1 x+ -16*(1*second 2 2 1 x+ -1*Z x)
def turn (x : ℤ) := 1*second 2 1 3 x+ -1*Z x

/--
id: F5070
from: [I0701, I0702, F5066, F5068, F5069, O0371, E04984, E04986]
keywords: [first word, four octal prefixes, least width, residual slices]

Four exact denominators give the four necessary first-word reads.
-/
theorem firstRows (u : covers T id (fun _ => 0)) :
    reads 65536 T (first 12 4096) ∧ reads 65536 T (first 9 512) ∧
    reads 65536 T (first 6 64) ∧ reads 65536 T (first 3 8) := by
  have p := demand u (fun _ h => ⟨h,by unfold low; decide⟩)
  exact ⟨p 12 (N*4096+1) 4096 (by decide),p 9 (N*512+1) 512 (by decide),
    p 6 (N*64+1) 64 (by decide),p 3 (N*8+1) 8 (by decide)⟩

/--
id: F5071
from: [I0701, I0702, F5063, F5064, F5066, F5068, F5069, O0371, E04984, E04986]
keywords: [second word, turn bit, terminal copies, triangular combination]

Five integer combinations of the address and the other slices
are available without any additional functions.
-/
theorem secondRows (w : covers T (fun _ => 0) id) :
    reads 65536 T offset ∧ reads 65536 T mark ∧ reads 65536 T pair ∧
    reads 65536 T single ∧ reads 65536 T turn := by
  have p := demand w (fun _ h => ⟨by unfold low; decide,h⟩)
  have z : reads 65536 T Z := p 2 (N*1+1) 1 (by decide)
  have s : reads 65536 T (second 2 2 1) := p 2 (N*2+1) 2 (by decide)
  exact ⟨mix 8192 (-1) (address _ _) z,mix 1 (-1) z (p 2 (N*1+2) 1 (by decide)),
    mix 2 (-1) z s,mix 1 (-16) (p 4 (N*16+1) 16 (by decide)) (mix 1 (-1) s z),
    mix 1 (-1) (p 2 (N*1+3) 1 (by decide)) z⟩

end Akita.ProbeSlices
