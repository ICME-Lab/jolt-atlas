import Akita.TraceBias
import Akita.SparseLevels

/-! I0595. Coefficients for 4n logical entries. The second logical bit
chooses the half of the buffer. Two ordered draws restore dense order. -/
namespace Akita.TraceLayout
open LowProjection
noncomputable section
variable {n i j : ℕ} {F : Type*} [Field F]

def slot (n i : ℕ) := 2*(i/4) + i%2 + 2*n*(i/2%2)
def undo (n j : ℕ) := if j < 2*n then 4*(j/2)+j%2
  else 4*((j-2*n)/2)+2+j%2

/--
id: F3979
from: [I0595]
keywords: [bit permutation, quartet, coefficient layout, inverse address]

Both halves fit and the physical address recovers the logical index. -/
theorem address (hi : i < 4*n) : slot n i < 4*n ∧ undo n (slot n i) = i := by
  have h : i/2%2 = 0 ∨ i/2%2 = 1 := by omega
  rcases h with h|h <;> simp only [slot,undo,h,mul_zero,mul_one] <;> split <;> omega

/--
id: F3980
from: [I0595, F3979]
keywords: [CUDA, in-place fold, disjoint addresses, concurrent writes]

Each quartet owns four slots. No other quartet can read or write one
of them through a legal low offset. -/
theorem exclusive (hi : i < n) (hj : j < n) (d : i ≠ j) {a b : ℕ}
    (ha : a < 4) (hb : b < 4) : slot n (4*i+a) ≠ slot n (4*j+b) := by
  intro e
  have h := (address (n:=n) (i:=4*i+a) (by omega)).2
  rw [e,(address (n:=n) (i:=4*j+b) (by omega)).2] at h
  omega

/--
id: F3981
from: [I0595, F3979]
keywords: [sparse correction, coefficient, permutation, scatter]

Updating one logical coefficient before packing agrees pointwise
with the same update at its physical address after packing. -/
theorem scatter (h : i < 4*n) (hj : j < 4*n) (f : ℕ → F) (e : F) :
    (if slot n i = slot n j then f i + e else f i) =
      if i = j then f i + e else f i := by
  have iff : slot n i = slot n j ↔ i = j := by
    refine ⟨fun p => ?_,congrArg _⟩
    simpa only [(address h).2,(address hj).2] using congrArg (undo n) p
  simp only [iff]

/--
id: F3982
from: [I0595]
keywords: [half buffer, disjoint pairs, trace coefficient, dense prefix]

A thread reads two adjacent pairs across halves and can replace the
first pair with the dense output of the second fold. -/
theorem quartet (n i : ℕ) :
    slot n (4*i) = 2*i ∧ slot n (4*i+1) = 2*i+1 ∧
    slot n (4*i+2) = 2*i+2*n ∧ slot n (4*i+3) = 2*i+1+2*n := by
  have a : (4*i)/2%2 = 0 := by omega
  have b : (4*i+1)/2%2 = 0 := by omega
  have c : (4*i+2)/2%2 = 1 := by omega
  have d : (4*i+3)/2%2 = 1 := by omega
  simp only [slot,a,b,c,d,mul_zero,mul_one]
  omega

def line (r : F) (a b : F × F) := (mix r a.1 b.1, mix r a.2 b.2)
def wire (a b : F × F) := (a.1*a.2,(b.1-a.1)*(b.2-a.2))

-- The four newly written words encode two pairs. Delay s until the
-- second message has been absorbed. Return its two slots and the result.
def two (r s : F) (a b c d : F × F) :=
  let l := line r a b
  let u := line r c d
  (wire l u,line s l u)

/--
id: F3983
from: [I0595, F3982]
keywords: [two ordered folds, first challenge, coefficient layout, product sumcheck]

The next message and the compacted pair agree with a dense replay
for any draws. This is pointwise in the logical values, so it also
applies to biased padding and to the corrected coefficients. -/
theorem replay (r s : F) (a f g : ℕ → F)
    (packed : ∀ j, j < 4*n → g (slot n j) = f j) (hi : i < n) :
    two r s (a (4*i),g (2*i)) (a (4*i+1),g (2*i+1))
      (a (4*i+2),g (2*i+2*n)) (a (4*i+3),g (2*i+1+2*n)) =
    two r s (a (4*i),f (4*i)) (a (4*i+1),f (4*i+1))
      (a (4*i+2),f (4*i+2)) (a (4*i+3),f (4*i+3)) := by
  obtain ⟨a₀,a₁,a₂,a₃⟩ := quartet n i
  rw [← a₃, ← a₂, ← a₁, ← a₀, packed _ (by omega), packed _ (by omega),
    packed _ (by omega), packed _ (by omega)]

/--
id: F3984
from: [I0595, F0410]
keywords: [second sumcheck message, endpoint, curvature, adaptive challenge]

The two slots sent before s, together with the Boolean total, recover
the product of the dense output coordinates at s. -/
theorem consume (r s : F) (a b c d : F × F) :
    let l := line r a b
    let u := line r c d
    let t := two r s a b c d
    t.2.1*t.2.2 = t.1.1 + (l.1*l.2 + u.1*u.2 - 2*t.1.1)*s + t.1.2*s*(s-1) := by
  dsimp only [two,line,wire]
  rw [samples]
  ring

/--
id: F3985
from: [I0595]
keywords: [workspace, scratch, ping pong, product fold, allocation]

After the second fold the dense prefix and the next output buffer
fit in the original allocation. Later rounds only shrink. -/
theorem room {m : ℕ} (h : m ≤ n) :
    2*m ≤ 2*n ∧ 2*n + m ≤ 4*n ∧ 2*m + m ≤ 4*n := by omega

end
end Akita.TraceLayout
