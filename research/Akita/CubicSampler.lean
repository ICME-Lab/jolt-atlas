import Akita.CubicProbe
import Mathlib.FieldTheory.Finite.GaloisField

/-! I0541. Certify the sampling population and instantiate the abstract
comparison without assuming a polynomial irreducibility test. -/
namespace Akita.CubicSampler
open Finset CubicProbe LateResidues
open Suffix (Q bound)
noncomputable section
variable {H F L I : Type*} [Field H] [Field F] [Field L]

abbrev Draw (H : Type*) [Field H] := {x : H // x ∉ (⊥ : Subfield H)}

def coeffA (x y z : H) := -(x+y+z)
def coeffB (x y z : H) := x*y + y*z + z*x
def coeffC (x y z : H) := -(x*y*z)

/--
id: F3635
from: [I0541, E03804]
keywords: [Frobenius, cubic polynomial, cyclic permutation, fixed coefficients]

All three coefficients are fixed under the cycle on the roots.
-/
theorem fixed (σ : H →+* H) (x y z : H) (a : σ x = y) (b : σ y = z) (c : σ z = x) :
    σ (coeffA x y z) = coeffA x y z ∧ σ (coeffB x y z) = coeffB x y z ∧
      σ (coeffC x y z) = coeffC x y z := by
  simp only [coeffA,coeffB,coeffC,map_add,map_mul,map_neg,a,b,c]
  constructor
  · ring
  constructor <;> ring

/--
id: F3636
from: [I0541, E03804]
keywords: [Frobenius cycle, disjoint roots, quadratic extension, cubic extension]

A two-step fixed point cannot be a member of a proper three-cycle.
-/
theorem disjointRoots (σ : L →+* L) (x y z w : L)
    (a : σ x = y) (b : σ y = z) (c : σ z = x) (ne : y ≠ x) (d : σ (σ w) = w) :
    x ≠ w ∧ y ≠ w ∧ z ≠ w := by
  refine ⟨?_,?_,?_⟩
  · rintro rfl
    rw [a,b] at d
    exact ne (a.symm.trans ((congrArg σ d.symm).trans c))
  · rintro rfl
    rw [b,c] at d
    exact ne d.symm
  · rintro rfl
    rw [c,a] at d
    exact ne (d.trans (b.symm.trans ((congrArg σ d).trans c)))

/--
id: F3637
from: [I0541]
keywords: [cubic polynomial, factorization, field embedding, elementary symmetric polynomials]

Any lift of the symmetric coefficients to the same ambient field
gives the factored cubic on every argument.
-/
theorem factors (ψ : H →+* L) (x y z : H) (t : L) :
    den (ψ (coeffA x y z)) (ψ (coeffB x y z)) (ψ (coeffC x y z)) t =
      (t-ψ x)*(t-ψ y)*(t-ψ z) := by
  simp only [coeffA,coeffB,coeffC,den,map_add,map_neg,map_mul]
  ring

variable (p : ℕ) [hp : Fact p.Prime]

/--
id: F3638
from: [I0541, E03804]
keywords: [sampling space, prime subfield, rejection sampling, cubic extension]

Excluding the prime subfield from a field of size p³ leaves p³−p draws.
-/
theorem count [CharP H p] [Fintype H] [Fintype (Draw H)] (n : Q H = p^3) :
    Q (Draw H) = p^3-p := by
  letI := Subfield.fintypeBot H p
  have hb : Fintype.card {x : H // x ∈ (⊥ : Subfield H)} = p :=
    (Fintype.card_eq_nat_card (α := (⊥ : Subfield H))).trans (Subfield.card_bot H p)
  unfold Q at n ⊢
  unfold Draw
  rw [Fintype.card_subtype_compl (fun x : H => x ∈ (⊥ : Subfield H)),hb,n]

/--
id: F3639
from: [I0541, E03804]
keywords: [prime coefficient, extension field, integer lift, Frobenius]

Fixed coefficients map to the same prime-field scalar through both embeddings.
-/
theorem descend [CharP H p] (φ : F →+* L) (ψ : H →+* L) (x : H)
    (h : frobenius H p x = x) :
    ∃ y : F, y ∈ (⊥ : Subfield F) ∧ φ y = ψ x := by
  have hx := (Subfield.mem_bot_iff_pow_eq_self H p).mpr (show x^p=x from h)
  obtain ⟨a,ha⟩ := (mem_bot_iff_intCast p H).mp hx
  refine ⟨a,intCast_mem _ _,?_⟩
  rw [← ha,map_intCast,map_intCast]

/--
id: F3640
from: [I0541, F3635, F3636, F3637, F3639]
keywords: [cubic probe, safe denominator, prime coefficients, sampling, Frobenius]

For each draw there exist three base coefficients with a root at
its image, and with no root anywhere in the comparison field.
-/
theorem sample [CharP H p] [CharP L p] [Fintype H] [Fintype F]
    (φ : F →+* L) (ψ : H →+* L) (hH : Q H=p^3) (hF : Q F=p^2) (u : Draw H) :
    ∃ A B C : F, A ∈ (⊥ : Subfield F) ∧ B ∈ (⊥ : Subfield F) ∧ C ∈ (⊥ : Subfield F) ∧
      den (φ A) (φ B) (φ C) (ψ u) = 0 ∧
      (∀ t : F, ψ u ≠ φ t) ∧ (∀ t : F, den A B C t ≠ 0) := by
  let x := u.val
  let y := frobenius H p x
  let z := frobenius H p y
  have h : frobenius H p z = x := by
    change ((x^p)^p)^p = x
    rw [← pow_mul,← pow_mul,show p*(p*p) = p^3 by ring,← hH]
    exact FiniteField.pow_card x
  have ne : y ≠ x := fun e => u.property ((Subfield.mem_bot_iff_pow_eq_self H p).mpr e)
  obtain ⟨aa,bb,cc⟩ := fixed (frobenius H p) x y z rfl rfl h
  obtain ⟨A,ha,ea⟩ := descend p φ ψ _ aa
  obtain ⟨B,hb,eb⟩ := descend p φ ψ _ bb
  obtain ⟨C,hc,ec⟩ := descend p φ ψ _ cc
  have off (t : F) : ψ x ≠ φ t ∧ ψ y ≠ φ t ∧ ψ z ≠ φ t := by
    apply disjointRoots (frobenius L p)
    · rw [frobenius_def,← map_pow]; rfl
    · rw [frobenius_def,← map_pow]; rfl
    · rw [frobenius_def,← map_pow]; exact congrArg ψ h
    · exact ψ.injective.ne ne
    change ((φ t)^p)^p=φ t
    rw [← pow_mul,← sq,← map_pow,← hF,FiniteField.pow_card]
  refine ⟨A,B,C,ha,hb,hc,?_,fun t => (off t).1,?_⟩
  · rw [ea,eb,ec,factors ψ x y z (ψ x),sub_self,zero_mul,zero_mul]
  intro t e
  have e' : den (φ A) (φ B) (φ C) (φ t) = 0 := by
    simpa only [den,map_add,map_mul,map_pow,map_zero] using congrArg φ e
  rw [ea,eb,ec,factors] at e'
  obtain ⟨d,f,g⟩ := off t
  exact mul_ne_zero (mul_ne_zero (sub_ne_zero.mpr d.symm) (sub_ne_zero.mpr f.symm))
    (sub_ne_zero.mpr g.symm) e'

/--
id: F3641
from: [I0541, E03804]
keywords: [field embedding, common extension, cubic extension, quadratic extension]

The comparison field and a cubic field both embed in degree six.
-/
theorem embeddings [CharP F p] [Fintype F] (hF : Q F = p^2) :
    Nonempty (F →+* GaloisField p 6) ∧ Nonempty (GaloisField p 3 →+* GaloisField p 6) := by
  letI : Algebra (ZMod p) F := ZMod.algebra _ _
  have two : Module.finrank (ZMod p) F = 2 := by
    apply Nat.pow_right_injective hp.out.one_lt
    exact (FiniteField.pow_finrank_eq_card p F).trans hF
  have a : Module.finrank (ZMod p) F ∣ Module.finrank (ZMod p) (GaloisField p 6) := by
    rw [two,GaloisField.finrank p (by decide : 6 ≠ 0)]; decide
  have b : Module.finrank (ZMod p) (GaloisField p 3) ∣
      Module.finrank (ZMod p) (GaloisField p 6) := by
    rw [GaloisField.finrank p (by decide : 3 ≠ 0),GaloisField.finrank p (by decide : 6 ≠ 0)]
    decide
  obtain ⟨φ⟩ := FiniteField.nonempty_algHom_of_finrank_dvd a
  obtain ⟨ψ⟩ := FiniteField.nonempty_algHom_of_finrank_dvd b
  exact ⟨⟨φ.toRingHom⟩,⟨ψ.toRingHom⟩⟩

/--
id: F3642
from: [I0541, F3633, F3638, F3640, F3641]
keywords: [cubic sampler, one rational comparison, weighted histogram, prime coefficients, quadratic field]

A family independent of every request and table exists for each
quadratic comparison field. It has base coefficients, never hits a pole
and attains the stated bound for every fixed false weighted histogram.
-/
theorem family [CharP F p] [Fintype F] [DecidableEq F] (hF : Q F=p^2)
    [Fintype (Draw (GaloisField p 3))] :
    let J := Draw (GaloisField p 3)
    Q J = p^3-p ∧
    ∃ A B C : J → F,
      (∀ j, A j ∈ (⊥ : Subfield F) ∧ B j ∈ (⊥ : Subfield F) ∧ C j ∈ (⊥ : Subfield F)) ∧
      (∀ j x, den (A j) (B j) (C j) x ≠ 0) ∧
      ∀ (s : Finset I) (u w : I → F) (D : Finset F) (c : F → F),
      (∃ x ∈ poles s u D, bins s u w x - pad D c x ≠ 0) →
      ∀ T : Finset (J × (Bool → F)),
      (∀ t ∈ T, let e := probe (A t.1) (B t.1) (C t.1) (t.2 true) (t.2 false)
        (∑ i ∈ s, w i * e (u i)) = ∑ j ∈ D, c j * e j) →
      bound ((p^3-p)*p^2) ((s.card+D.card-1)*p^2+(p^3-p)) T := by
  classical
  letI := Fintype.ofFinite (GaloisField p 3)
  have hH : Q (GaloisField p 3) = p^3 := by
    rw [Q,Fintype.card_eq_nat_card,GaloisField.card p 3 (by decide)]
  have hJ := count p hH
  obtain ⟨⟨φ⟩,⟨ψ⟩⟩ := embeddings p hF
  choose A B C good using sample p φ ψ hH hF
  refine ⟨hJ,A,B,C,fun j => ⟨(good j).1,(good j).2.1,(good j).2.2.1⟩,
    fun j => (good j).2.2.2.2.2,?_⟩
  intro s u w D c wrong T ok
  have h := late φ s u w D c wrong A B C (fun j => ψ j.val)
    (ψ.injective.comp Subtype.val_injective) (fun j => (good j).2.2.2.1)
    (fun j => (good j).2.2.2.2.1) (fun j => (good j).2.2.2.2.2) T ok
  rw [hF,hJ] at h
  exact h

end
end Akita.CubicSampler
