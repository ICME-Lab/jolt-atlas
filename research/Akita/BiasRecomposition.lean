import Akita.BiasWindow

/-! I0679. Select static shifts on a digit axis whose known
recomposition is zero, irrespective of the public product input. -/
namespace Akita.BiasRecomposition
open Finset BiasWindow
variable {I : Type*} [Fintype I]

def read {n : ℕ} (B : ℤ) (v : Fin n → ℤ) := ∑ i, B^i.val * v i

/--
id: F4673
from: [I0679, F2733, E04783]
keywords: [geometric sum, radix coverage, consecutive places]

The width of a full translated digit window is the radix power minus one.
-/
theorem width (B : ℤ) (n : ℕ) : (B-1)*MassAxes.span B n = B^n-1 := by
  induction n with
  | zero => simp [MassAxes.span]
  | succ n ih =>
    rw [MassAxes.span,pow_succ]
    linear_combination B * ih

/--
id: F4674
from: [I0679, F2733, F2734, F4673, E04783]
keywords: [translated digits, arbitrary residue, output correction, recomposition modulus]

Any n consecutive even-radix digit windows, independently translated
by place, represent every requested output residue if the radix power
covers the modulus.
-/
theorem translate {n : ℕ} (c p t : ℤ) (L : Fin n → ℤ)
    (hc : 1 ≤ c) (hp : 0 < p) (room : p ≤ (2*c)^n) :
    ∃ b : Fin n → ℤ, (∀ i, L i ≤ b i ∧ b i < L i + 2*c) ∧
      p ∣ read (2*c) b - t := by
  let w (i : Fin n) := L i+c
  let m := -c*MassAxes.span (2*c) n
  let r := t-read (2*c) w-m
  have a := Int.emod_nonneg r hp.ne'
  have h := Int.emod_lt_of_pos r hp
  have upper : m+r%p ≤ (c-1)*MassAxes.span (2*c) n := by
    have eq := width (2*c) n
    unfold m
    linarith
  obtain ⟨u,box,repr⟩ := MassAxes.cover c hc n (m+r%p) (le_add_of_nonneg_right a) upper
  refine ⟨fun i => w i+u i,fun i => ?_,?_⟩
  · have k := box i
    dsimp only [w]
    omega
  · have eq : read (2*c) (fun i => w i+u i) = read (2*c) w+(m+r%p) := by
      unfold read
      simp only [mul_add,sum_add_distrib,repr]
    rw [eq]
    refine ⟨-(r/p),?_⟩
    have div := Int.emod_add_mul_ediv r p
    have rem : r = t - read (2*c) w - m := rfl
    linarith

/--
id: F4675
from: [I0679, F4668, F4674, E04783]
keywords: [bias windows, simultaneous range, input digit multipliers, known correction]

If each output coefficient has a full radix of safe biases, one
static table realizes any desired residue under recomposition.
-/
theorem schedule {n : ℕ} (c p t L U : ℤ) (w : Fin n → I → ℤ)
    (hc : 1 ≤ c) (hp : 0 < p) (room : p ≤ (2*c)^n)
    (budget : ∀ h, span c (w h) + (2*c-1) ≤ U-L) :
    ∃ b : Fin n → ℤ, (∀ h, fits c L U (w h) (b h)) ∧
      p ∣ read (2*c) b - t := by
  obtain ⟨b,safe,eq⟩ := translate c p t (fun h => start c L (w h)) hc hp room
  refine ⟨b,fun i => (interval _ _ _ _ _ hc).mpr ⟨(safe i).1,?_⟩,eq⟩
  have v := (safe i).2
  have h := budget i
  omega

/--
id: F4676
from: [I0679, F2156, F4675, E04783]
keywords: [field recovery, unshifted output, additive cancellation, digit axis]

A bias vanishing in the recomposition field may be dropped in
every read using those place weights, even on a different input.
-/
theorem cancel {n : ℕ} (B p : ℤ) (b x : Fin n → ℤ) (zero : p ∣ read B b) :
    read B (x+b) % p = read B x % p := by
  have a : read B (x+b) = read B x + read B b := by
    simp [read,mul_add,sum_add_distrib]
  rw [a,Int.add_emod,Int.emod_eq_zero_of_dvd zero,add_zero,Int.emod_emod]

/--
id: F4677
from: [I0679, F2727, F4668, F4675, F4676, E04783]
keywords: [radix 24, signed symmetric 16-bit, static image, 2848 units, model action]

For the sixteen-place product, absolute mass 2848 on every
coefficient is sufficient even without the word −32768.
-/
theorem radix24 (w : Fin 16 → I → ℤ) (budget : ∀ h, ∑ i, |w h i| ≤ 2848) :
    ∃ b : Fin 16 → ℤ, (∀ h, fits 12 (-32767) 32767 (w h) (b h)) ∧
      ∀ x, read 24 (x+b) % (2^64-59) = read 24 x % (2^64-59) := by
  obtain ⟨b,safe,eq⟩ := schedule 12 (2^64-59) 0 (-32767) 32767 w
    (by decide) (by decide) (by decide) (fun i => by
      have h := budget i
      unfold span
      omega)
  rw [sub_zero] at eq
  exact ⟨b,safe,fun x => cancel _ _ b x eq⟩

end Akita.BiasRecomposition
