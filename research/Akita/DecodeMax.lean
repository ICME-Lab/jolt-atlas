import Akita.HeadThreshold

/-! Maxima outside the known prefix are used for planning only.
The verifier computes its own thresholds from the assignment. -/
namespace Akita.DecodeMax
open Causal HeadCover HeadThreshold

/--
id: F0569
from: [I0134, F0189]
keywords: [vocabulary projection, generation-time maxima, Q10 rounding]

The upper end of the Q10 bin also holds at a negative rounded score.
-/
theorem endpoint (y v : ℤ) :
    logit y ≤ v ↔ y ≤ 1024*v + 511 := by
  unfold logit
  omega

/--
id: F0570
from: [I0134, F0547, F0548]
keywords: [vocabulary projection, generation-time maxima, seen token IDs]

All previously observed IDs including the current winner are exceptions if the final token was also an input.
-/
theorem earlier (ids : ℕ → ℕ) (j : ℕ) (hj : j < 1001)
    (last : ∃ k < 1024, ids k = ids 1024)
    (id : ℕ) (known : ∃ k ≤ 24+j, ids k = id) :
    ∃ k < 1024, ids k = id := by
  obtain ⟨k,hk,rfl⟩ := known
  by_cases h : k < 1024
  · exact ⟨_,h,rfl⟩
  · rw [show k = 1024 by omega]
    exact last

/--
id: F0571
from: [I0134, F0569, F0570]
keywords: [vocabulary projection, generation-time maxima, bucket upper bound]

Each recorded group maximum bounds every final unlisted candidate, without knowing future exceptions.
-/
theorem maxOutside {I : Type*} (history finalSet : I → Prop) (y : I → ℤ)
    (group : I → ℕ) (maxima : ℕ → ℤ)
    (subset : ∀ i, history i → finalSet i)
    (actual : ∀ i, ¬ history i → logit (y i) ≤ maxima (group i)) :
    ∀ i, ¬ finalSet i → y i ≤ 1024 * maxima (group i) + 511 := by
  intro i hi
  exact (endpoint _ _).mp (actual i (fun h => hi (subset i h)))

/--
id: F0572
from: [I0134, F0557, F0571]
keywords: [vocabulary projection, generation-time maxima, raw score]

A certified budget at a rounded upper endpoint implies the raw candidate bound.
-/
theorem overestimate (p h t z raw hint : ℤ) (hh : 0 < h) (hz : 0 ≤ z)
    (upper : raw ≤ hint) (sign : 0 ≤ p*t - h*hint)
    (budget : z ≤ (p*t - h*hint)^2) :
    raw ≤ rawLimit p h t z := by
  exact upper.trans ((exactThreshold _ _ _ _ _ hh hz).mpr ⟨sign,budget⟩)

/--
id: F0573
from: [I0134, F0557]
keywords: [vocabulary projection, generation-time maxima, untrusted hint]

A false low hint could pass screening, so only the recomputed root check enters verification.
-/
theorem weakHint :
    ∃ raw hint : ℤ, hint ≤ rawLimit 1 1 0 0 ∧ rawLimit 1 1 0 0 < raw := by
  exact ⟨1,0, by decide⟩

/--
id: F0574
from: [I0134, F0504]
keywords: [vocabulary projection, generation-time maxima, assignment size]

The optional maxima and the public assignment have different sizes and distinct consumers.
-/
theorem size :
    1001 * 10 * (4:ℕ) = 40040 ∧
    1001 * 151936 * (4:ℕ) = 608351744 ∧
    151936 / 8 = (18992:ℕ) ∧ 297*512 - 151936 = (128:ℕ) ∧
    1001 * 2 = (2002:ℕ) := by decide

end Akita.DecodeMax
