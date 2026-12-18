import Akita.SourceSection

/-! I0719. Count only sources on rows that satisfy the comparisons. -/
namespace Akita.SourceVolume
open Finset SourceSection ScoreFill RatioDirection RatioBracket
open CeilingEnergy (Row)
open RetainRow (allow)
variable {I J A : Type} [Fintype I] [Fintype J]

/--
id: F5446
from: [I0684, I0719, F4760, F5125, F5445, E05162]
keywords: [axis, public bound, ceiling, implicit source]

The current comparison bounds every source even on the completed row.
-/
theorem axis (x : I → ℤ) (R d : ℤ) (hr : 0<R) (hd : 0<d)
    (t : hold x R d) (i : I) : |x i|≤R*d := by
  have q := RatioBox.axis x R d 1 hr (fun z _ => ceiling _ _ _ _ hd t.1 t.2.1 z) i
  rwa [one_mul] at q

/--
id: F5447
from: [I0719, F5436, F5445, E05159, E05160]
keywords: [projected ball, squared input budget, sufficient cube, arbitrary embedding]

The Euclidean ball of radius Rd lies in the exact projection.
-/
theorem ball (e : J ↪ I) (i : I) (spare : ∀ j, e j≠i)
    (u : J → ℤ) (R d : ℤ) (hr : 2≤R) (hd : 1<d)
    (inside : (∑ j, u j^2)≤(R*d)^2) :
    ∃ x : I → ℤ, x ∘ e=u ∧ hold x R d := by
  have pd : 0<d := by omega
  apply complete e i spare u R d hr hd
  apply le_of_mul_le_mul_left _ pd
  unfold bill
  rw [mul_sum]
  exact (sum_le_sum fun j _ => (sandwich d (u j) pd).2).trans (inside.trans_eq (by ring))

/--
id: F5448
from: [I0719, F5446, F5447, E05158, E05162]
keywords: [exact scalar projection, saturated axis, one spare site, attainable input]

The projection onto one coordinate is the entire closed interval.
-/
theorem scalar (i k : I) (ne : i≠k) (z R d : ℤ) (hr : 2≤R) (hd : 1<d) :
    (∃ x : I → ℤ, x i=z ∧ hold x R d) ↔ |z|≤R*d := by
  constructor
  · rintro ⟨x,rfl,h⟩
    exact axis x _ _ (by omega) (by omega) h i
  · intro bound
    let e : Unit ↪ I := ⟨fun _ => i,fun _ _ _ => Subsingleton.elim _ _⟩
    have h := pow_le_pow_left₀ (abs_nonneg _) bound 2
    rw [sq_abs] at h
    obtain ⟨x,he,t⟩ := ball e k (fun _ => ne) (fun _ => z) R d hr hd (by simpa using h)
    exact ⟨x,congrFun he (),t⟩

def covers (e : J ↪ Fin 1024) (d : ℤ) (s : Finset (Fin 1024)) (decode : A → J → ℤ) :=
  ∀ x : Row, (∀ i, |x i|≤2^62) → allow x (code x d 1) d s → ∃ a, decode a=x ∘ e

/--
id: F5449
from: [I0712, I0719, F5302, F5442, F5445, F5446, E05162]
keywords: [exact projection, retained set, public bound, proper subarray]

At every allowed scale the reachable partial inputs are exactly
the ones passing the partial bill, for any required retentions.
-/
theorem projection (e : J ↪ Fin 1024) (i : Fin 1024) (spare : ∀ j, e j≠i)
    (u : J → ℤ) (d : ℤ) (hd : 1<d) (cap : 8192*d≤2^62) (s : Finset (Fin 1024)) :
    (∃ x : Row, x ∘ e=u ∧ (∀ j, |x j|≤2^62) ∧ allow x (code x d 1) d s) ↔
    bill u d≤d*8192^2 := by
  constructor
  · rintro ⟨x,rfl,_,t⟩
    obtain ⟨k,hk,_⟩ := (RetainRow.criterion _ _ _ hd _).mp t
    exact necessary e x _ k _ _ (by omega) hk
  · intro pay
    obtain ⟨x,h,t⟩ := complete e i spare u 8192 d (by decide) hd pay
    exact ⟨x,h,fun j => (axis _ _ _ (by decide) (by omega) t j).trans cap,
      (RetainRow.criterion _ _ _ hd _).mpr ⟨_,t,fun _ _ => rfl⟩⟩

/--
id: F5450
from: [I0712, I0719, F5302, F5446, F5447, F5449, E05160, E05162]
keywords: [decoder cardinality, cube injection, fixed divisor, forced address count]

Every independent tuple in the inscribed cube requires a distinct
address, regardless of how the decoder acts outside its valid image.
-/
theorem cube [Fintype A] (e : J ↪ Fin 1024) (i : Fin 1024) (spare : ∀ j, e j≠i)
    (d : ℤ) (hd : 1<d) (cap : 8192*d≤2^62) (s : Finset (Fin 1024))
    (decode : A → J → ℤ) (ok : covers e d s decode) (m : ℕ)
    (budget : (Fintype.card J : ℤ)*(m : ℤ)^2≤(8192*d)^2) :
    (2*m+1)^Fintype.card J≤Fintype.card A := by
  let T := J → Fin (2*m+1)
  let u : T → J → ℤ := fun t j => (t j).val-(m : ℤ)
  have hits (t : T) : ∃ a, decode a=u t := by
    have small (j : J) : (u t j)^2≤(m : ℤ)^2 := by
      rw [← sq_abs]
      apply pow_le_pow_left₀ (abs_nonneg _)
      rw [abs_le]
      have := (t j).isLt
      unfold u
      omega
    have inside : (∑ j, u t j^2)≤(8192*d)^2 := by
      have h := sum_le_sum (s:=univ) (fun j _ => small j)
      simp only [sum_const,card_univ,nsmul_eq_mul] at h
      exact h.trans budget
    obtain ⟨x,h,tst⟩ := ball e i spare (u t) 8192 d (by decide) hd inside
    rw [← h]
    exact ok x (fun j => (axis _ _ _ (by decide) (by omega) tst j).trans cap)
      ((RetainRow.criterion _ _ _ hd _).mpr ⟨_,tst,fun _ _ => rfl⟩)
  choose a ha using hits
  have inj : Function.Injective a := by
    intro t v eq
    have e := (ha t).symm.trans ((congrArg decode eq).trans (ha v))
    funext j
    apply Fin.ext
    have t := congrFun e j
    unfold u at t
    omega
  classical
  simpa only [T,Fintype.card_fun,Fintype.card_fin] using Fintype.card_le_of_injective a inj

end Akita.SourceVolume
