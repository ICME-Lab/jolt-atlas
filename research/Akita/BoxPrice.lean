import Akita.MidpointBox
import Akita.LongerInterval

/-! I0704. An exact price for the scalar residual with ordinary
words and a fixed family of extra functions. -/
namespace Akita.BoxPrice
open Finset MidpointBox
open SharedDivisor (low)

variable {I : Type*} [Fintype I] {P : ℕ} {n : ℕ} {B d : ℤ} {f : (I → ℤ) → ℤ}

def full (B d : ℤ) (f : (I → ℤ) → ℤ) :=
  ∀ y, (∃ x, inside B x ∧ f x=y) ↔ low d y

def read (B : ℤ) (T : Fin n → ℤ → ZMod P) (f : (I → ℤ) → ℤ) :=
  ∃ b : ZMod P, ∃ a : I → ZMod P, ∃ c : I → Fin n → ZMod P, ∀ x, inside B x →
    (f x : ZMod P)=b+∑ i, (a i*x i+∑ j, c i j*T j (x i))

def covers (B d : ℤ) (T : Fin n → ℤ → ZMod P) :=
  ∃ f : (Fin 2 → ℤ) → ℤ, full B d f ∧ read B T f

/--
id: F5118
from: [I0514, I0659, I0704, F3463, F5114, F5117, E05003, E05006]
keywords: [free field coefficients, modular affine map, fixed words, diameter]

No additional field functions means midpoint preservation,
including when the coefficients are arbitrary residues.
-/
theorem free (T : Fin 0 → ℤ → ZMod P) (h : read B T f) : law P B f := by
  obtain ⟨b,a,c,e⟩ := h
  intro x y z hx hy hz mid
  rw [Int.cast_mul,Int.cast_ofNat,Int.cast_add,e x hx,e y hy,e z hz]
  simp only [Finset.univ_eq_empty,Finset.sum_empty,add_zero]
  have eq : 2*(∑ i, a i*y i)=(∑ i, a i*x i)+∑ i, a i*z i := by
    rw [mul_sum,← sum_add_distrib]
    refine sum_congr rfl (fun i _ => ?_)
    have v := congrArg (fun t : ℤ => (t:ZMod P)) (mid i)
    push_cast at v
    linear_combination a i*v
  rw [mul_add,eq]
  ring

/--
id: F5119
from: [I0514, I0704, F3463, F5117, F5118, E05006]
keywords: [full independent words, endpoint image, arbitrary dimension, modular lower bound]

The free criterion is necessary even if there are more than
two independent words. Every input tuple must be valid.
-/
theorem necessary (hb : 1<B) (hd : 0<d) (room : 2*(d-1)<P)
    (T : Fin 0 → ℤ → ZMod P) (ok : full B d f) (h : read B T f) : B-1 ∣ d-1 := by
  exact span hb ⟨fun x hx => (ok _).mp ⟨x,hx,rfl⟩,room,free T h⟩
    ((ok _).mpr ⟨le_rfl,hd⟩) ((ok _).mpr ⟨by omega,by omega⟩)

/--
id: F5120
from: [I0514, I0704, F3464, F5119, E05006]
keywords: [variable residual, rectangular alphabet, scaled width, free decoder obstruction]

The earlier family of variable multiples of B is still excluded
when both the coefficients and evaluation are in a residue ring.
-/
theorem multiples {k : ℤ} (hk : 1<k ∧ k<B) (room : 2*(B*k-1)<P)
    (T : Fin 0 → ℤ → ZMod P) (ok : full B (B*k) f) : ¬read B T f := by
  intro h
  have kb : 0<k := by omega
  have bb : 0<B := by omega
  exact PackedFeedback.obstruction B k hk (necessary (by omega) (by positivity) room T ok h)

/--
id: F5121
from: [I0268, I0514, I0548, I0704, F3687, F5119, E05006]
keywords: [two independent addresses, exact stride, free criterion, residual size]

With two words, from a single word up to capacity, divisibility
is sufficient by choosing one nonnegative stride.
-/
theorem criterion (hb : 1<B) (hd : B≤d) (cap : d≤B*B) (room : 2*(d-1)<P)
    (T : Fin 0 → ℤ → ZMod P) : covers B d T ↔ B-1 ∣ d-1 := by
  constructor
  · rintro ⟨f,ok,h⟩
    exact necessary hb (by omega) room T ok h
  · rintro ⟨v,e⟩
    let c := v-1
    have width : B+(B-1)*c=d := by unfold c; linarith only [e]
    have h : 0≤c ∧ c≤B := by
      constructor
      · apply nonneg_of_mul_nonneg_right _ (show 0<B-1 by omega)
        linarith only [hd,width]
      · apply le_of_mul_le_mul_left _ (show 0<B-1 by omega)
        linarith only [cap,width]
    refine ⟨fun x => c*x 0+x 1,fun y => ?_,?_⟩
    · have eq := RectangularStride.bank B B c y (by omega) h
      rw [width] at eq
      rw [← eq]
      constructor
      · rintro ⟨x,l,rfl⟩
        exact ⟨x 0,l 0,by simpa using l 1⟩
      · rintro ⟨i,a,b⟩
        refine ⟨![i,y-c*i],?_,?_⟩
        · intro j
          fin_cases j
          · exact a
          · exact b
        · change c*i+(y-c*i)=y
          ring
    · refine ⟨0,![c,1],fun _ _ => 0,fun x _ => ?_⟩
      simp [Fin.sum_univ_two]

end Akita.BoxPrice
