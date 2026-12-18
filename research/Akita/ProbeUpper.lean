import Akita.ProbeForms
import Akita.ProbeSlices
import Akita.OctalAffine

/-! I0702. Interpret the integer reader as an affine circuit
at every supported choice of public parameters. -/
namespace Akita.ProbeUpper
open AffineProbes ProbeForms RadixFeatures OctalAffine
open OctalFrame (Plan)
open OctalPair (dir top)
open OctalAddress (L C)
open SharedDivisor (low)

variable {S K : Type} [Field K] [Fintype S] {T : S → ℤ → K}
variable {u w : ℤ → ℤ} {a b E : ℤ}

structure First (T : S → ℤ → K) (u : ℤ → ℤ) : Prop where
  addr : reads 65536 T u
  oct : ∀ i : ℕ, i < 4 → reads 65536 T (fun x => digitAt 3 i (u x))

structure Second (T : S → ℤ → K) (w : ℤ → ℤ) : Prop where
  addr : reads 65536 T w
  bits : ∀ i : ℕ, i < 2 → reads 65536 T (fun x => digitAt 1 i (w x%4))
  bit : reads 65536 T (fun x => turn (w x))
  lo : reads 65536 T (fun x => left (w x))
  hi : reads 65536 T (fun x => right (w x))

/--
id: F5082
from: [I0701, I0702, F5054, F5055, F5057, F5058, F5060, F5061, F5075, F5077, F5078, F5079, F5080, E04987]
keywords: [affine forms, two addresses, shared dictionary, arbitrary weighted read]

The four and five fixed functions with the addresses suffice
for the entire cleared formula, for any public linear request.
-/
theorem joint (p : Plan a b E) (α β : ℤ) (f : First T u) (g : Second T w) :
    reads 65536 T (fun x => linear p α β (u x) (w x)) := by
  have lo (n : ℕ) (h : n≤2) (z : ℕ → ℤ) :=
    weighted n z (fun i x => digitAt 1 i (w x%4))
      (fun i hi => g.bits i (by omega))
  have hi (z : ℕ → ℤ) :=
    weighted (p.m/3) z (fun i x => digitAt 3 i (u x))
      (fun i h => f.oct i (by have := p.hi; omega))
  have t : reads 65536 T (fun x => smallBits (w x)) :=
    lo 2 le_rfl (fun k => ((2:ℤ)^1)^k)
  have s : reads 65536 T (fun x => bank (w x)) :=
    minus (scale 8192 (minus (minus g.addr t) (scale 4 g.bit)))
      (scale 65536 (plus (scale 8190 g.lo) (scale 2 g.hi)))
  have z (q : ℤ → ℤ) : reads 65536 T (fun x => correct a E q (w x)) :=
    plus (plus (fixed _) (scale _ g.lo)) (scale _ g.hi)
  have d : reads 65536 T (fun x => delta p (u x) (w x)) :=
    plus (plus (lo (p.m%3) (by omega) (fun k => StripBits.step b p.v (0+1*k)))
      (hi (fun k => StripBits.step b p.v (p.m%3+3*k)))) (scale _ g.bit)
  have e (γ η : ℤ) : reads 65536 T (fun x => exchanged p.m (u x) (w x) γ η) :=
    plus (scale _ (plus (scale η t) (scale _ (lo (p.m%3) (by omega) (fun k => ((2:ℤ)^1)^k)))))
      (scale _ (plus (scale _ f.addr) (scale _ (hi (fun k => ((2:ℤ)^3)^k)))))
  let D := b*α+a*β
  exact plus (scale _ (plus (plus (z (fun r => D*p.z r+β*r)) (scale D d))
    (scale β (minus (plus (scale b s) (scale _ g.bit)) (fixed _))))) (e β (D*b))

/--
id: F5083
from: [I0701, I0702, F5041, F5062, F5081, F5082, E04987]
keywords: [uncleared values, plan independence, invertible denominator, affine outputs]

Both integer outputs are available in any field in which two
and the denominator are nonzero.
-/
theorem outputs (p : Plan a b E) (two : (2:K)≠0) (nb : (b:K)≠0)
    (f : First T u) (g : Second T w)
    (range : ∀ x, low 65536 x → low 65536 (u x) ∧ low 65536 (w x)) :
    reads 65536 T (fun x => top p (u x) (w x)) ∧
    reads 65536 T (fun x => dir p (u x) (w x)) := by
  have nz : ((L p.m*C p.m*b:ℤ):K)≠0 := by
    rw [(OctalAddress.sizes p.m p.hi).2.2.2.2.2.1,Int.cast_mul,Int.cast_pow,Int.cast_ofNat]
    exact mul_ne_zero (pow_ne_zero _ two) nb
  constructor
  · apply cancel _ nz (joint p 0 1 f g)
    intro x hx
    simpa using request p 0 1 (u x) (w x) 0 (range x hx).1 (range x hx).2
  · apply cancel _ nz (joint p 1 0 f g)
    intro x hx
    simpa using request p 1 0 (u x) (w x) 0 (range x hx).1 (range x hx).2

/--
id: F5084
from: [I0701, I0702, F5066, F5068, F5069, F5083, E04987]
keywords: [common affine dictionary, exact axes, same field, denominator divisor]

On the family used for the lower bound, nonvanishing of two
already implies nonvanishing of every denominator.
-/
theorem family (two : (2:K)≠0) (f : First T u) (g : Second T w)
    (range : ∀ x, low 65536 x → low 65536 (u x) ∧ low 65536 (w x)) :
    ProbeSlices.covers T u w := by
  intro m a b ok
  obtain ⟨p,h⟩ := ProbeScale.plan ok
  have nb : (b:K)≠0 := by
    obtain ⟨k,eq⟩ := ok.2.2.1
    have h : ((8192:ℤ):K)≠0 := by
      rw [show (8192:ℤ)=2^13 by decide,Int.cast_pow,Int.cast_ofNat]
      exact pow_ne_zero _ two
    rw [eq,Int.cast_mul] at h
    exact left_ne_zero_of_mul h
  exact ⟨p,h,outputs p two nb f g range⟩

end Akita.ProbeUpper
