import Akita.GateGaps
import Akita.LateResidues

/-! I0630. Occupied blocks may contain unused keys. The actual mixed
label and the rational probe are still functions of the exact key. -/
namespace Akita.GateCover
open GateGaps Finset LateResidues

/--
id: F4287
from: [I0630, F4247]
keywords: [signed gate, quotient, offset, dyadic block, dense core]

For every outside key its block and in-block displacement reconstruct
the original signed input before the registered nonlinear label is read.
-/
theorem route (c x w : ℤ) (hc : 0 < c) (hx : eligible c x) (hw : 0 < w) :
    let q := rank c x / w
    let i := rank c x % w
    0 ≤ q ∧ 0 ≤ i ∧ i < w ∧ w*q+i ≤ 2147483648-2*c ∧ value c (w*q+i) = x := by
  obtain ⟨a,b,f,_⟩ := ranked c x x hc hx hx
  have split : w*(rank c x/w)+rank c x%w = rank c x := by
    rw [Int.emod_def]
    ring
  dsimp
  rw [split]
  exact ⟨Int.ediv_nonneg a hw.le,Int.emod_nonneg _ hw.ne',Int.emod_lt_of_pos _ hw,b,f⟩

/--
id: F4288
from: [I0630, F4248]
keywords: [interval cover, signed rank, tail padding, gate alphabet]

Every additional slot produced by a clipped block names a legal key.
-/
theorem legal (c w q i : ℤ) (hc : 0 < c) (hw : 0 < w) (hq : 0 ≤ q)
    (hi : 0 ≤ i) (bound : w*q+i ≤ 2147483648-2*c) :
    eligible c (value c (w*q+i)) ∧ rank c (value c (w*q+i)) = w*q+i := by
  have h := restore c (-1) (w*q+i) hc (by decide)
    (add_nonneg (mul_nonneg hw.le hq) hi) (by simpa using bound)
  simpa using And.intro h.1 h.2.1

/--
id: F4289
from: [I0630, F4247, F4288]
keywords: [sorted blocks, injective address, disjoint gate labels]

The block-major enumeration is strictly increasing. The proof permits
gaps between two occupied blocks, including a change of sign.
-/
theorem ordered (c w p q i j : ℤ) (hc : 0 < c) (hw : 0 < w)
    (hp : 0 ≤ p) (hq : 0 ≤ q) (hi : 0 ≤ i ∧ i < w) (hj : 0 ≤ j)
    (before : p < q ∨ (p = q ∧ i < j))
    (ub : w*q+j ≤ 2147483648-2*c) :
    value c (w*p+i) < value c (w*q+j) := by
  have lt : w*p+i < w*q+j := by
    rcases before with h|⟨rfl,h⟩
    · have s := mul_le_mul_of_nonneg_left (show p+1 ≤ q by omega) hw.le
      linarith only [s,hi.2,hj]
    · omega
  obtain ⟨a,u⟩ := legal c w p i hc hw hp hi.1 (lt.le.trans ub)
  obtain ⟨b,v⟩ := legal c w q j hc hw hq hj ub
  apply (ranked c _ _ hc a b).2.2.2.mp
  rwa [u,v]

/--
id: F4290
from: [I0630]
keywords: [inclusive endpoint, aligned rank, final singleton, gate dictionary]

If the maximum rank is divisible by the width, only offset zero in
the last block can occur. Every earlier block is complete.
-/
theorem clipped (w q i t : ℤ) (hw : 0 < w) (hi : 0 ≤ i ∧ i < w) :
    w*q+i ≤ w*t ↔ q < t ∨ (q=t ∧ i=0) := by
  constructor
  · intro h
    have le : q ≤ t := le_of_mul_le_mul_left (by omega : w*q ≤ w*t) hw
    rcases lt_or_eq_of_le le with l|rfl
    · exact Or.inl l
    · exact Or.inr ⟨rfl,by omega⟩
  · rintro (l|⟨rfl,rfl⟩)
    · have s := mul_le_mul_of_nonneg_left (show q+1 ≤ t by omega) hw.le
      linarith only [s,hi.2]
    · simp

/--
id: F4291
from: [I0630, O0329]
keywords: [fallback, weighted lookup, table capacity, unit width]

Each old request can use singleton blocks without exceeding the
available address budget even when the old tail bound is attained.
-/
theorem fallback (c n : ℕ) (h : c ≤ 2^21) (t : n ≤ 2^21) :
    2^17 + 2*c + n ≤ 25*2^18 := by omega

variable {I F : Type*} [Field F] [DecidableEq F]

/--
id: F4292
from: [I0630, F0949]
keywords: [weighted superset, unused labels, late histogram, mixed pole]

Enlarging the alphabet preserves every true weighted evaluation. An
added key contributes zero no matter what its registered label is.
-/
theorem enlarge (s : Finset I) (u w : I → F) (f : F → F) (a b : Finset F)
    (cover : ∀ i ∈ s, u i ∈ a) (large : a ⊆ b) :
    (∑ x ∈ a, bins s u w x * f x) = ∑ x ∈ b, bins s u w x * f x := by
  rw [← regroup s u w a cover f,← regroup s u w b (fun i hi => large (cover i hi)) f]

/--
id: F4293
from: [I0630]
keywords: [lookup degree, occurrence count, independent pole, alphabet]

The maximum comparison degree remains below two to the thirtieth
for 84 Gate rows and the 448 causal triangles through length 1024.
-/
theorem degree (n d : ℕ) (ht : n ≤ 1024) (hd : d ≤ 25*2^18) :
    84*1024*n + 448*(n*(n+1)/2) + d < 2^30 := by
  have h : n * (n+1) ≤ 1024 * 1025 := Nat.mul_le_mul ht (by omega)
  omega

end Akita.GateCover
