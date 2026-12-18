import Akita.StripStep
import Akita.NearTable

/-! I0697. Extreme digit copies can translate the direction
progression by any amount in the necessary class. -/
namespace Akita.StripEnds
open StripStep NearComparison NearTable

def fits (b K v H y z : ℤ) (p : ℤ → Prop) :=
  along b v y z ∧
  (∀ h, |h| ≤ H → p h → along b v y h → path b K z h) ∧
  (∀ h, path b K z h → |h| ≤ b*K ∧ p h)

/--
id: F4928
from: [I0696, I0697, F4903, F4923, F4924, F4925, E04923, E04928]
keywords: [signed endpoint, positive side, ascending progression, one-sided clipping]

Place the first direction at or above the desired cut.
A predicate may be unrestricted outside the honest box if
its required half-line still implies it.
-/
theorem above (b K v H y t : ℤ) (p : ℤ → Prop) (hb : 0 < b)
    (hk : 2*H+1 ≤ b*K) (cut : -H ≤ t ∧ t ≤ 1)
    (take : ∀ h, |h| ≤ H → p h → t ≤ h) (give : ∀ h, t ≤ h → p h) :
    ∃ z, fits b K v H y z p := by
  let z := anchor b (v*y) (t+b-1)
  obtain ⟨ok,l,u⟩ := atMost b (v*y) (t+b-1) hb
  have cap : t ≤ z ∧ z < t+b := by unfold z; omega
  refine ⟨z,ok,?_,?_⟩
  · intro h bd need rep
    have := take h bd need
    rw [abs_le] at bd
    exact onPath _ _ _ _ _ _ hb ok rep (by omega) (by omega)
  · intro h hit
    have := limits b K z h hb hit
    exact ⟨abs_le.mpr (by omega),give h (by omega)⟩

/--
id: F4929
from: [I0696, I0697, F4903, F4923, F4924, F4925, E04923, E04928]
keywords: [signed endpoint, negative side, last representative, one-sided clipping]

The last step can instead reach the class representative
just at or below the cut. The stride stays positive.
-/
theorem below (b K v H y t : ℤ) (p : ℤ → Prop) (hb : 0 < b)
    (hk : 2*H+1 ≤ b*K) (cut : -1 ≤ t ∧ t ≤ H)
    (take : ∀ h, |h| ≤ H → p h → h ≤ t) (give : ∀ h, h ≤ t → p h) :
    ∃ z, fits b K v H y z p := by
  let z := anchor b (v*y) t-b*(K-1)
  obtain ⟨ok,l,u⟩ := atMost b (v*y) t hb
  have cap : t < z+b*K ∧ z+b*K-b ≤ t := by unfold z; constructor <;> linarith
  have seed : along b v y z := by
    unfold along z
    rw [sub_right_comm]
    exact dvd_sub ok (dvd_mul_right _ _)
  refine ⟨z,seed,?_,?_⟩
  · intro h bd need rep
    have := take h bd need
    rw [abs_le] at bd
    exact onPath _ _ _ _ _ _ hb seed rep (by omega) (by omega)
  · intro h hit
    have := limits b K z h hb hit
    exact ⟨abs_le.mpr (by omega),give h (by omega)⟩

/--
id: F4930
from: [I0696, I0697, F4895, F4903, F4928, F4929, E04923, E04928]
keywords: [half-up rounding, tie direction, enabled endpoint, two extra codes]

Each enabled nonzero offset gets one translated progression.
The exact lower tie covers both signs when E vanishes.
-/
theorem endpoint (b K v H y a E e : ℤ) (hb : 0 < b) (hh : 0 ≤ H)
    (hk : 2*H+1 ≤ b*K) (ne : e ≠ 0) (enabled : ∃ h, mark a E h e) :
    ∃ z, fits b K v H y z (fun h => mark a E h e) := by
  obtain ⟨u,hit⟩ := enabled
  rw [mark,(bits E u).1,(bits E u).2] at hit
  rcases lt_trichotomy E 0 with n|z|p
  · by_cases m : e= -1
    · apply above _ _ _ _ _ 1 _ hb hk (by omega) <;>
        intro h <;> rw [mark,(bits E h).1,(bits E h).2] <;> omega
    · apply below _ _ _ _ _ (-1) _ hb hk (by omega) <;>
        intro h <;> rw [mark,(bits E h).1,(bits E h).2] <;> omega
  · apply above _ _ _ _ _ (-H) _ hb hk (by omega) <;>
      intro h <;> rw [mark,(bits E h).1,(bits E h).2]
    · intro bd; rw [abs_le] at bd; omega
    · omega
  · by_cases m : e= -1
    · apply below _ _ _ _ _ 0 _ hb hk (by omega) <;>
        intro h <;> rw [mark,(bits E h).1,(bits E h).2] <;> omega
    · apply above _ _ _ _ _ 0 _ hb hk (by omega) <;>
        intro h <;> rw [mark,(bits E h).1,(bits E h).2] <;> omega

/--
id: F4931
from: [I0696, I0697, F4894, F4895, F4930, E04923, E04928]
keywords: [endpoint copy, strict interior, high digit, exact nearest interval]

Only the copied extreme needs its signed endpoint condition.
Every other use of the copy is strictly interior.
-/
theorem copy (a E e h y : ℤ) (bd : |2*y| < a) (enable : ∃ k, mark a E k e)
    (edge : 2*(y+e)=e*a → mark a E h e) :
    edges a E h (y+e) := by
  obtain ⟨k,ok⟩ := enable
  by_cases ne : e=0
  · rw [ne,translated _ _ _ _ ((abs_nonneg _).trans_lt bd)]
    exact ⟨0,Or.inl rfl,by simpa using bd⟩
  have signs : e= -1 ∨ e=1 := by unfold mark at ok; omega
  have ev : a%2=0 := by unfold mark at ok; omega
  rw [translated _ _ _ _ ((abs_nonneg _).trans_lt bd)]
  by_cases tie : 2*(y+e)=e*a
  · exact ⟨e,edge tie,by rwa [add_sub_cancel_right]⟩
  refine ⟨0,Or.inl rfl,?_⟩
  rw [abs_lt] at bd ⊢
  rcases signs with rfl|rfl <;> norm_num at tie <;> omega

end Akita.StripEnds
