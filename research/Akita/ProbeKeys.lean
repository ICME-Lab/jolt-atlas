import Akita.ProbeIntegral
import Akita.ProbeUpper

/-! I0702. Quotients give a single family with unit pivots for
both word roles, even where their coefficients overlap. -/
namespace Akita.ProbeKeys
open AffineProbes ProbeForms ProbeUpper ProbeIntegral OctalAffine
open RadixFeatures (digitAt)
open SharedDivisor (low)

def U : Fin 4 → ℤ → ℤ := ![fun x => x/8, fun x => x/64, fun x => x/512, fun x => x/4096]
def W : Fin 5 → ℤ → ℤ := ![fun x => x/2, fun x => x/4, fun x => x/8, left, right]
def UW : Fin 8 → ℤ → ℤ :=
  ![fun x => x/2, fun x => x/4, fun x => x/8, fun x => x/64,
    fun x => x/512, fun x => x/4096, left, right]

variable {S K : Type} [Field K] [Fintype S] {T : S → ℤ → K}

/--
id: F5088
from: [I0701, I0702, F5034, F5063, F5077, F5079, F5082, E04989]
keywords: [octal quotients, integer differences, address powers, first word]

Four nested quotients suffice for the four octal digits.
-/
theorem octal (a : reads 65536 T (fun x => x/8)) (b : reads 65536 T (fun x => x/64))
    (c : reads 65536 T (fun x => x/512)) (d : reads 65536 T (fun x => x/4096)) :
    First T id := by
  refine ⟨address _ _,fun i hi => ?_⟩
  have h (j : ℕ) : (fun x => digitAt 3 j (id x)) =
      (fun x : ℤ => x/8^j-8*(x/8^(j+1))) := by
    funext x
    norm_num [digitAt,pow_succ]
    rw [← Int.ediv_ediv_of_nonneg (by positivity)]
    omega
  rw [h]
  interval_cases i
  · simpa using minus (address _ _) (scale 8 a)
  · exact minus a (scale 8 b)
  · exact minus b (scale 8 c)
  · exact minus c (scale 8 d)

/--
id: F5089
from: [I0701, I0702, F5059, F5063, F5077, F5079, F5082, E04989]
keywords: [binary quotients, address, bank flags, second word]

Three nested quotients and two tail indicators suffice for
the second word. The largest quotient is shared with the first.
-/
theorem binary (a : reads 65536 T (fun x => x/2)) (b : reads 65536 T (fun x => x/4))
    (c : reads 65536 T (fun x => x/8)) (l : reads 65536 T left)
    (r : reads 65536 T right) : Second T id := by
  refine ⟨address _ _,fun i hi => ?_,?_,l,r⟩
  · interval_cases i
    · rw [show (fun x => digitAt 1 0 (id x%4))=(fun x : ℤ => id x-2*(x/2)) by
        funext x; norm_num [digitAt]; omega]
      exact minus (address _ _) (scale 2 a)
    · rw [show (fun x => digitAt 1 1 (id x%4))=(fun x : ℤ => x/2-2*(x/4)) by
        funext x; norm_num [digitAt]; omega]
      exact minus a (scale 2 b)
  · rw [show (fun x => turn (id x))=(fun x : ℤ => x/4-2*(x/8)) by
      funext x; simp only [turn,id]; omega]
    exact minus b (scale 2 c)

/--
id: F5090
from: [I0702, F5076, F5088, F5089, E04989]
keywords: [integer dictionary, quotient basis, shared entries, two roles]

The four and five separate columns have eight distinct entries.
-/
theorem roles (K : Type) [Field K] :
    First (table K U) id ∧ Second (table K W) id ∧
    First (table K UW) id ∧ Second (table K UW) id := by
  refine ⟨octal ?_ ?_ ?_ ?_, binary ?_ ?_ ?_ ?_ ?_, octal ?_ ?_ ?_ ?_, binary ?_ ?_ ?_ ?_ ?_⟩
  · exact entry 0 (fun _ => rfl)
  · exact entry 1 (fun _ => rfl)
  · exact entry 2 (fun _ => rfl)
  · exact entry 3 (fun _ => rfl)
  · exact entry 0 (fun _ => rfl)
  · exact entry 1 (fun _ => rfl)
  · exact entry 2 (fun _ => rfl)
  · exact entry 3 (fun _ => rfl)
  · exact entry 4 (fun _ => rfl)
  · exact entry 2 (fun _ => rfl)
  · exact entry 3 (fun _ => rfl)
  · exact entry 4 (fun _ => rfl)
  · exact entry 5 (fun _ => rfl)
  · exact entry 0 (fun _ => rfl)
  · exact entry 1 (fun _ => rfl)
  · exact entry 2 (fun _ => rfl)
  · exact entry 6 (fun _ => rfl)
  · exact entry 7 (fun _ => rfl)

/--
id: F5091
from: [I0280, I0702, F1907, F5085, F5086, E02305, E04989]
keywords: [unit pivots, exact interpolation, quotient basis, tail samples]

Only the two largest samples use the exceptional banks.
-/
theorem samples :
    Samples 65536 U ![8,64,512,4096] ∧
    Samples 65536 W ![2,4,8,65520,65528] ∧
    Samples 65536 UW ![2,4,8,64,512,4096,65520,65528] := by
  refine ⟨⟨?_,?_,?_,?_,?_⟩,⟨?_,?_,?_,?_,?_⟩,⟨?_,?_,?_,?_,?_⟩⟩ <;>
    (try unfold low) <;> decide

end Akita.ProbeKeys
