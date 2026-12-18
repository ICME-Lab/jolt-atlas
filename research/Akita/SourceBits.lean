import Akita.SourceVolume

/-! I0719. Minimum logical address sizes at fixed divisor. -/
namespace Akita.SourceBits
open Finset SourceVolume
variable {A : Type} [Fintype A]

/--
id: F5451
from: [I0713, I0715, I0719, F5448, F5450, E05163]
keywords: [single coordinate, fixed decoder, 44 bits, exact interval volume]

At and above 2^29 no fixed 43-bit decoder covers a single source
at all admissible rows, including for full retention.
-/
theorem single (e : Unit ↪ Fin 1024) (i : Fin 1024) (spare : ∀ j, e j≠i)
    (d : ℤ) (hd : 2^29≤d) (cap : 8192*d≤2^62) (s : Finset (Fin 1024))
    (decode : A → Unit → ℤ) (ok : covers e d s decode) :
    2^43<Fintype.card A := by
  let m := (8192*d).toNat
  have eq : (m : ℤ)=8192*d := by unfold m; omega
  have g := cube e i spare d (by omega) cap s decode ok m (by simp [eq])
  rw [Fintype.card_unit,pow_one] at g
  omega

/--
id: F5452
from: [I0713, I0715, I0719, F5450, E05160, E05163]
keywords: [joint decoding, four coordinates, ten words impossible, 16-bit addresses]

Even an arbitrary fixed joint decoder needs more than ten ordinary
words on four sites throughout both high bands.
-/
theorem four (e : Fin 4 ↪ Fin 1024) (i : Fin 1024) (spare : ∀ j, e j≠i)
    (d : ℤ) (hd : 2^27≤d) (cap : 8192*d≤2^62) (s : Finset (Fin 1024))
    (decode : A → Fin 4 → ℤ) (ok : covers e d s decode) :
    65536^10<Fintype.card A := by
  let m := (4096*d).toNat
  have eq : (m : ℤ)=4096*d := by unfold m; omega
  have fit : (Fintype.card (Fin 4) : ℤ)*(m : ℤ)^2≤(8192*d)^2 := by
    rw [Fintype.card_fin,eq]
    norm_num
    exact le_of_eq (by ring)
  have g := cube e i spare d (by omega) cap s decode ok m fit
  rw [Fintype.card_fin] at g
  have a : 2^40<2*m+1 := by omega
  rw [show (65536:ℕ)^10=(2^40)^4 by decide]
  exact (Nat.pow_lt_pow_left a (by decide : 4≠0)).trans_le g

end Akita.SourceBits
