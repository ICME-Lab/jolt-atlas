import Akita.PairedKeys
import Mathlib.FieldTheory.Finite.Basic

/-! I0343. A cubic cannot compress an exact interval under the
stated size conditions in a quadratic extension. -/
namespace Akita.CubicKeys
noncomputable section
variable {F : Type*} [Field F] {C p : ℕ}

def inside (C : ℕ) (x : F) := ∃ i : ℕ, i ≤ C ∧ x=i
def cubic (a b x : F) := x^3+a*x^2+b*x
def closed (C : ℕ) (a b : F) :=
  ∀ i : ℕ, i≤C → ∀ y : F, cubic a b y = cubic a b i → inside C y
def delta (a b x : F) := (a+x)^2-4*(x^2+a*x+b)

/--
id: F2395
from: [I0343, F2382, E02600]
keywords: [cubic fiber, residual quadratic, preimage]

Remove one known root. The second factor describes the two
remaining roots including multiplicity.
-/
theorem split (a b x y : F) :
    cubic a b y = cubic a b x ↔ y=x ∨ y^2+(a+x)*y+(x^2+a*x+b)=0 := by
  have k : cubic a b y-cubic a b x=(y-x)*(y^2+(a+x)*y+(x^2+a*x+b)) := by
    unfold cubic
    ring
  rw [← sub_eq_zero,k,mul_eq_zero,sub_eq_zero]

/--
id: F2396
from: [I0343, F2395, E02600]
keywords: [collision, Vieta, fixed field, interval closure, repeated root]

A collision forces the third root to be in the interval. Every
endomorphism fixes the two normalized coefficients as a result.
-/
theorem fixed (a b : F) (good : closed C a b) (i j : ℕ) (hi : i≤C)
    (ne : (j:F)≠i) (hit : cubic a b j = cubic a b i) (φ : F →+* F) :
    φ a=a ∧ φ b=b := by
  have e := ((split a b i j).mp hit).resolve_left ne
  obtain ⟨k,_,hk⟩ := good i hi (-a-i-j) ((split _ _ _ _).mpr (.inr (by linear_combination e)))
  have ha : a= -(k:F)-i-j := by linear_combination -hk
  have hb : b= -((j:F)^2+(a+i)*j+(i^2:F)+a*i) := by linear_combination e
  have fa : φ a=a := by rw [ha]; simp
  exact ⟨fa,by rw [hb]; simp [fa]⟩

/--
id: F2397
from: [I0343, F2395, E02600]
keywords: [discriminant, square, interval root, exact lift]

When a discriminant is square in the field, closure forces it
to be a square of a small ordinary integer in the field.
-/
theorem bounded (two : (2:F)≠0) (a b : F) (good : closed C a b)
    (i : ℕ) (hi : i≤C) (sq : IsSquare (delta a b i)) :
    ∃ d : ℕ, d≤C ∧ (d:F)^2 = delta a b i := by
  obtain ⟨r,hr⟩ := (isSquare_iff_exists_sq _).mp sq
  have rr := hr
  unfold delta at rr
  obtain ⟨j,hj,ej⟩ := good i hi ((r-a-i)/2) ((split _ _ _ _).mpr (.inr (by
    field_simp
    linear_combination -rr)))
  obtain ⟨k,hk,ek⟩ := good i hi ((-r-a-i)/2) ((split _ _ _ _).mpr (.inr (by
    field_simp
    linear_combination -rr)))
  have sub : (j:F)-k=r := by rw [← ej,← ek]; field_simp; ring
  rcases le_total k j with l|l
  · exact ⟨j-k,by omega,by rw [Nat.cast_sub l,sub,hr]⟩
  · refine ⟨k-j,by omega,?_⟩
    rw [Nat.cast_sub l,← neg_sub (j:F),sub,neg_sq,hr]

/--
id: F2398
from: [I0343, E02600]
keywords: [integer squares, second difference, modulo five, obstruction]

Five squares cannot have constant second difference minus six.
-/
theorem five (a b c d e : ℕ) (u : a^2+c^2+6=2*b^2)
    (v : b^2+d^2+6=2*c^2) (w : c^2+e^2+6=2*d^2) : False := by
  have impossible : ∀ x y z t r : Fin 5,
      (x.val^2+z.val^2+6)%5=(2*y.val^2)%5 →
      (y.val^2+t.val^2+6)%5=(2*z.val^2)%5 →
      (z.val^2+r.val^2+6)%5=(2*t.val^2)%5 → False := by decide +kernel
  have sub (x y z : ℕ) (h : x^2+z^2+6=2*y^2) :
      ((x%5)^2+(z%5)^2+6)%5=(2*(y%5)^2)%5 := by
    have f (n : ℕ) := (Nat.mod_modEq n 5).pow 2
    have l := ((f x).add (f z)).add (Nat.ModEq.refl 6)
    rw [h] at l
    exact l.trans ((f y).mul_left 2).symm
  let q (x : ℕ) : Fin 5 := ⟨x%5,Nat.mod_lt x (by decide)⟩
  exact impossible (q a) (q b) (q c) (q d) (q e) (sub _ _ _ u) (sub _ _ _ v) (sub _ _ _ w)

variable [CharP F p]

/--
id: F2399
from: [I0343, F2397, E02600]
keywords: [integer lift, cubic discriminant, second difference, no wraparound]

Three bounded discriminants at consecutive inputs give an
integer equality whenever twice the squared width plus six fits.
-/
theorem lift (a b : F) (limit : 2*C^2+6<p) (i x y z : ℕ)
    (hx : x≤C) (hy : y≤C) (hz : z≤C)
    (u : (x:F)^2=delta a b (i:F)) (v : (y:F)^2=delta a b ((i+1:ℕ):F))
    (w : (z:F)^2=delta a b ((i+2:ℕ):F)) :
    x^2+z^2+6=2*y^2 := by
  have eq : ((x^2+z^2+6:ℕ):F)=((2*y^2:ℕ):F) := by
    rw [Nat.cast_add,Nat.cast_add,Nat.cast_pow,Nat.cast_pow,Nat.cast_mul,Nat.cast_pow,u,v,w]
    push_cast
    unfold delta
    ring
  have ux := Nat.pow_le_pow_left hx 2
  have uy := Nat.pow_le_pow_left hy 2
  have uz := Nat.pow_le_pow_left hz 2
  exact ((CharP.natCast_eq_natCast F p).mp eq).eq_of_lt_of_lt (by omega) (by omega)

variable [Fintype F]

/--
id: F2400
from: [I0343, I0034, E02600]
keywords: [quadratic extension, prime subfield, square class, Frobenius]

Every element fixed by the p-th power map is a square in the
field of size p squared for odd p.
-/
theorem square (odd : p≠2) (size : Fintype.card F=p^2) (x : F) (fix : x^p=x) :
    IsSquare x := by
  by_cases h : x=0
  · exact ⟨0,by simp [h]⟩
  have prime := CharP.char_is_prime F p
  have nz : ringChar F≠2 := by rw [ringChar.eq F p]; exact odd
  have pow : x^(p-1)=1 := by
    apply mul_right_cancel₀ h
    rw [← pow_succ,Nat.sub_add_cancel prime.pos,fix,one_mul]
  obtain ⟨k,hk⟩ := prime.odd_of_ne_two odd
  have half : p^2/2=(p-1)*(k+1) := by
    rw [hk,Nat.add_sub_cancel]
    apply Nat.div_eq_of_lt_le <;> nlinarith
  rw [FiniteField.isSquare_iff nz h,size,half,pow_mul,pow,one_pow]

/--
id: F2401
from: [I0343, F2396, F2397, F2398, F2399, F2400, E02600]
keywords: [cubic obstruction, injectivity, finite field, interval closure, quadratic extension]

An interval of at least five values with the stated lift has
no cubic collisions if all field preimages must stay inside.
The coefficients need not be in the prime field.
-/
theorem noCollision (a b : F) (size : Fintype.card F=p^2)
    (wide : 4≤C) (limit : 2*C^2+6<p) (good : closed C a b)
    (i j : ℕ) (hi : i≤C) (hj : j≤C) (hit : cubic a b j=cubic a b i) : j=i := by
  have small : C<p := by nlinarith
  by_contra h
  have ne : (j:F)≠i := fun e => h (((CharP.natCast_eq_natCast F p).mp e).eq_of_lt_of_lt
    (hj.trans_lt small) (hi.trans_lt small))
  letI : Fact p.Prime := ⟨CharP.char_is_prime F p⟩
  obtain ⟨fa,fb⟩ := fixed a b good i j hi ne hit (frobenius F p)
  have two : (2:F)≠0 := by
    norm_cast
    exact (CharP.cast_eq_zero_iff F p 2).not.mpr (Nat.not_dvd_of_pos_of_lt (by decide) (by omega))
  have all (n : ℕ) (l : n≤4) : ∃ d : ℕ, d≤C ∧ (d:F)^2 = delta a b n := by
    apply bounded two a b good n (l.trans wide)
    apply square (by omega) size
    rw [← frobenius_def]
    have f4 : frobenius F p (4:F) = 4 := by simpa using map_natCast (frobenius F p) 4
    simp [delta,fa,fb,f4]
  obtain ⟨d₀,h₀,e₀⟩ := all 0 (by decide)
  obtain ⟨d₁,h₁,e₁⟩ := all 1 (by decide)
  obtain ⟨d₂,h₂,e₂⟩ := all 2 (by decide)
  obtain ⟨d₃,h₃,e₃⟩ := all 3 (by decide)
  obtain ⟨d₄,h₄,e₄⟩ := all 4 (by decide)
  exact five d₀ d₁ d₂ d₃ d₄
    (lift a b limit 0 _ _ _ h₀ h₁ h₂ e₀ e₁ e₂)
    (lift a b limit 1 _ _ _ h₁ h₂ h₃ e₁ e₂ e₃)
    (lift a b limit 2 _ _ _ h₂ h₃ h₄ e₂ e₃ e₄)

/--
id: F2402
from: [I0343, F2401, E02600]
keywords: [cubic key, arbitrary leading coefficient, exact dictionary, lower bound]

The affine normalization removes the leading coefficient and
constant. No accepted dictionary can have fewer than C+1 entries.
-/
theorem dictionary [DecidableEq F] (a b c d : F) (nz : a≠0) (D : Finset F)
    (size : Fintype.card F=p^2) (wide : 4≤C) (limit : 2*C^2+6<p)
    (ok : ∀ x : F, a*x^3+b*x^2+c*x+d ∈ D ↔ inside C x) : C+1≤D.card := by
  let P (x : F) := a*x^3+b*x^2+c*x+d
  have scale (x : F) : P x=a*cubic (b/a) (c/a) x+d := by
    unfold P cubic
    field_simp
  have good : closed C (b/a) (c/a) := by
    intro i hi y hy
    apply (ok y).mp
    change P y ∈ D
    rw [scale,hy,← scale]
    exact (ok i).mpr ⟨i,hi,rfl⟩
  let f (i : ℕ) := P i
  have sub : (Finset.range (C+1)).image f ⊆ D := by
    intro x hx
    obtain ⟨i,hi,rfl⟩ := Finset.mem_image.mp hx
    exact (ok i).mpr ⟨i,by have := Finset.mem_range.mp hi; omega,rfl⟩
  have inj : Set.InjOn f ↑(Finset.range (C+1)) := by
    intro i hi j hj e
    simp only [Finset.mem_coe,Finset.mem_range] at hi hj
    change P i=P j at e
    rw [scale,scale,add_left_inj] at e
    exact noCollision _ _ size wide limit good j i (by omega) (by omega) (mul_left_cancel₀ nz e)
  have h := Finset.card_le_card sub
  rwa [Finset.card_image_iff.mpr inj,Finset.card_range] at h

end
end Akita.CubicKeys
