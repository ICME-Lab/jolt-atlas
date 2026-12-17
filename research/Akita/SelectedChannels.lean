import Akita.FinalRead
import Akita.ProjectedBin
import Akita.QKVGuard

/-! I0617. One positive word test supplies the input interval of
the readout argument. The selected high words are lifted in two steps. -/
namespace Akita.SelectedChannels
open Finset RoundTie SharedDivisor
abbrev Z := ZMod P
def signed (x : ℤ) := -32768 ≤ x ∧ x < 32768

/--
id: F4192
from: [I0617, F4170, E04398]
keywords: [word check, signed digit, integer representative, range, coarse input]

Recover an actual signed integer representative of a field coordinate.
No shortness assumption on the committed polynomial enters the result.
-/
theorem decode (v : Z) (w : ℤ) (hw : low 65536 w)
    (h : v + 32768 = (w : Z)) : signed (w-32768) ∧ v = ((w-32768 : ℤ) : Z) := by
  constructor
  · unfold low at hw
    unfold signed
    omega
  · push_cast
    exact eq_sub_of_add_eq h

/--
id: F4193
from: [I0617, F4170, F4192]
keywords: [coarse direction, auxiliary norm, signed input, range membership]

Apply the signed range test before the measured norm, to every
coordinate at the given live time.
-/
theorem coarse (v : Fin 1024 → Z) (w : FoldedCover.Row) (n : ℤ)
    (hw : ∀ j, low 65536 (w j)) (h : ∀ j, v j + 32768 = (w j : Z))
    (hn : 0 ≤ n ∧ n ≤ 1024^2) (eqn : (n : Z) = ∑ j, v j ^ 2) :
    let c := fun j => w j - 32768
    (∀ j, v j = (c j : Z)) ∧ n = HeadCover.sq c ∧ ∀ j, |c j| ≤ 1024 := by
  have hc := fun j => decode _ _ (hw j) (h j)
  refine ⟨fun j => (hc j).2, FinalRead.short _ n ?_ hn ?_⟩
  · intro j
    have ht := (hc j).1
    unfold signed at ht
    rw [abs_le]
    omega
  · rw [eqn]
    unfold HeadCover.sq
    push_cast
    apply sum_congr rfl
    intro j _
    rw [(hc j).2]
    push_cast
    rfl

/--
id: F4194
from: [I0617, F3898, O0306, E04399]
keywords: [rounded QKV, integer lift, logical value, high digit, physical low]

Even the full signed high interval permits lifting the projection
before any energy or moment bound. Use the registered numerator cap.
-/
theorem rounded (a l h : ℤ) (ha : |a| ≤ 92183063184)
    (hl : signed l) (hh : signed h)
    (rem : ∃ k : ℤ, (0 ≤ k ∧ k < 65536) ∧
      (QKVGuard.key 1 a (l+65536*h) : Z) = (k : Z)) :
    l+65536*h = (a+32768)/65536 ∧ |h| ≤ 22 := by
  unfold signed at hl hh
  have small : |l+65536*h| ≤ 2^46 := by rw [abs_le]; omega
  have bound : |a| ≤ 2^44 := ha.trans (by decide)
  have y := (QKVGuard.quotient _ _ 1 (Or.inl rfl) bound small).mp (by simpa using rem)
  rw [abs_le] at ha
  exact ⟨y, by rw [abs_le]; omega⟩

/--
id: F4195
from: [I0617, F4159, F4194]
keywords: [head energy, projected interval, carry, signed lift, order of checks]

The short energy bound follows for every head after establishing
the rounded projection. No square of a free two-word input is lifted.
-/
theorem energy (a l h : HeadDirectory.Head) (ha : ∀ i, |a i| ≤ 92183063184)
    (hl : ∀ i, signed (l i)) (hh : ∀ i, signed (h i))
    (rem : ∀ i, ∃ k : ℤ, (0 ≤ k ∧ k < 65536) ∧
      (QKVGuard.key 1 (a i) (l i+65536*h i) : Z) = (k : Z)) :
    low (2^50) (HeadDirectory.sq fun i => l i+65536*h i) := by
  apply ProjectedBin.cap l h hl
  exact fun i => (rounded _ _ _ (ha i) (hl i) (hh i) (rem i)).2.trans (by decide)

/--
id: F4196
from: [I0617, E04397]
keywords: [bit packing, count, correction list, u32 header, full plane]

Each projection can contain 1024 live columns or as many as 2²⁰
edits. Preserve both inclusive upper endpoints in one u32.
-/
theorem header (m n : ℕ) (hm : m ≤ 1024) (hn : n ≤ 1024*1024) :
    let k := m*2^21+n
    k < 2^32 ∧ k / 2^21 = m ∧ k % 2^21 = n := by
  dsimp
  omega

section
variable {F I T S : Type*} [CommRing F] [Fintype S] [Fintype T]

/--
id: F4197
from: [I0617, E04399]
keywords: [physical word, low digit, rank, high coefficient, QKV transpose]

g is the combined coefficient and q is the part reading only l.
p is already scaled. h carries the additional range term d.
-/
theorem split (l p h g q d b : F) :
    (g-q)*(l+p+b*h) + q*l + d*h =
      g*(l+p)-q*p + (d+b*(g-q))*h := by ring

variable [DecidableEq I]
def route (f : S → I) (h : S → F) (i : I) := ∑ s, if f s = i then h s else 0

/--
id: F4198
from: [I0617, E04397]
keywords: [column selection, injection, scatter, slot, collision]

At an assigned channel the routed field value is the value in the
unique active slot. Padded slots are outside S.
-/
theorem chosen (f : S → I) (hf : Function.Injective f) (h : S → F) (s : S) :
    route f h (f s) = h s := by
  classical
  simp [route, hf.eq_iff]

/--
id: F4199
from: [I0617, E04397]
keywords: [sparse fallback, channel cover, zero extension, unmapped]

At an unassigned channel only the old public high correction applies.
-/
theorem other (f : S → I) (h : S → F) (i : I) (hi : ∀ s, f s ≠ i) :
    route f h i = 0 := by simp [route, hi]

/--
id: F4200
from: [I0617, E04399]
keywords: [trace reduction, transpose, routing, public channel map]

Moving a logical coefficient onto the physical slots is linear even
for a non-surjective map.
-/
theorem scatter [Fintype I] (f : S → I) (h : S → F) (g : I → F) :
    ∑ i, g i * route f h i = ∑ s, g (f s) * h s := by
  simp only [route, mul_sum]
  rw [sum_comm]
  simp [mul_ite]

omit [DecidableEq I] in
/--
id: F4201
from: [I0617, E04399]
keywords: [relocated channel, time contraction, packed terminal, slot basis]

The column mask belongs to the destination, while both time-varying
coefficients on the original projection are evaluated at the source.
-/
theorem read (f : S → I) (a : T → F) (slot : S → F)
    (g q : T → I → F) (d : T → S → F) (b : F) :
    (∑ t, ∑ s, a t * slot s * (d t s + b*(g t (f s)-q t (f s)))) =
      ∑ s, slot s * ((∑ t, a t * d t s) +
        b*((∑ t, a t * g t (f s)) - ∑ t, a t * q t (f s))) := by
  rw [sum_comm]
  apply sum_congr rfl
  intro s _
  rw [← sum_sub_distrib, mul_sum, ← sum_add_distrib, mul_sum]
  exact sum_congr rfl fun t _ => by ring

end
end Akita.SelectedChannels
