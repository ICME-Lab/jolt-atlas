import Akita.LatticeReturns
import Mathlib.FieldTheory.SplittingField.Construction
import Mathlib.FieldTheory.Separable

/-! I0316. Select a component from a fixed nonzero ring discrepancy
before any of the signed steps are sampled. -/
namespace Akita.VisibleComponent
open Polynomial OrbitProjection LatticeReturns Finset Function
noncomputable section
variable {F K I J A : Type} [Field F] [Field K]

def modulus (F : Type) [Field F] (s : ℕ) : F[X] := X^s + 1

/--
id: F2245
from: [I0316, I0051, F0049, E02509]
keywords: [separable polynomial, odd characteristic, negacyclic modulus, prime64]

All the required powers of two are nonzero in the coefficient field.
The modulus is separable over that field regardless of extension degree.
-/
theorem distinct (F : Type) [Field F] [CharP F prime] (k : ℕ) :
    (modulus F (2^k)).Separable := by
  have h : ¬ prime ∣ 2^k := fun dvd =>
    (by decide : ¬ prime ∣ 2) (Carrier.prime64.dvd_of_dvd_pow dvd)
  simpa [modulus] using separable_X_pow_sub_C' prime (2^k) (-1:F) h (neg_ne_zero.mpr one_ne_zero)

/--
id: F2246
from: [I0316, F2245, E02509]
keywords: [splitting field, root set, discrepancy, separating evaluation]

For every nonzero representative of smaller degree, some root of
the modulus sees it. This is an existence assertion for the analysis.
-/
theorem visible [CharP F prime] [Algebra F K] (k : ℕ)
    (sp : ((modulus F (2^k)).map (algebraMap F K)).Splits)
    (w : F[X]) (ne : w ≠ 0) (small : w.natDegree < 2^k) :
    ∃ z : K, aeval z (modulus F (2^k)) = 0 ∧ aeval z w ≠ 0 := by
  classical
  have deg : (modulus F (2^k)).natDegree = 2^k := by
    simpa only [map_one,modulus] using natDegree_X_pow_add_C (r := (1:F)) (n := 2^k)
  have size : ((modulus F (2^k)).rootSet K).ncard = 2^k := by
    rw [Set.ncard_eq_toFinset_card',Set.toFinset_card,card_rootSet_eq_natDegree
      (distinct F k) sp,deg]
  by_contra h
  have incl : (modulus F (2^k)).rootSet K ⊆ w.rootSet K := by
    intro z hz
    exact (mem_rootSet_of_ne ne).mpr (by
      by_contra nz
      exact h ⟨z,(mem_rootSet.mp hz).2,nz⟩)
  exact small.not_ge (size.symm.le.trans
    ((Set.ncard_le_ncard incl).trans (w.ncard_rootSet_le K)))

/--
id: F2247
from: [I0316, F2246, E02509]
keywords: [fixed error, signed projection, field component, normal representative]

Choose one visible error position as well as its root. Its image
makes the component vector nonzero.
-/
theorem witness [CharP F prime] [Algebra F K] (k : ℕ)
    (sp : ((modulus F (2^k)).map (algebraMap F K)).Splits)
    (w : I → F[X]) (ne : w ≠ 0) (small : ∀ i, (w i).natDegree < 2^k) :
    ∃ z : K, aeval z (modulus F (2^k)) = 0 ∧ (fun i => aeval z (w i)) ≠ 0 := by
  obtain ⟨i,hi⟩ := Function.ne_iff.mp ne
  obtain ⟨z,hz,h⟩ := visible k sp (w i) hi (small i)
  exact ⟨z,hz,fun he => h (congrFun he i)⟩

def liftBase (F : Type) [Field F] [CharP F prime] : (ZMod prime)[X] →+* F[X] :=
  mapRingHom (ZMod.castHom (dvd_refl prime) F)

def arrow [CharP F prime] [Algebra F K] (z : K) : (ZMod prime)[X] →+* K :=
  ((aeval z : F[X] →ₐ[F] K).toRingHom).comp (liftBase F)

/--
id: F2248
from: [I0316, F2247, F2243]
keywords: [ring homomorphism, base field lift, coefficient field, component]

Map the prime-field monomials through the very same evaluation used
on the discrepancy. This supplies the relation for the walk theorem.
-/
theorem root [CharP F prime] [Algebra F K] (s : ℕ) (z : K)
    (hz : aeval z (modulus F s) = 0) :
    arrow (F := F) z (X^s + 1) = 0 := by
  change aeval z (liftBase F (X^s+1)) = 0
  have h : liftBase F X = X := Polynomial.map_X _
  rwa [map_add,map_one,map_pow,h]

def code [Fintype I] {R : Type} [CommRing R] (e : J → I → ℤ) (w : I → R) (j : J) :=
  ∑ i, (e j i:R) * w i

/--
id: F2249
from: [I0316, F2192, E02509]
keywords: [integer encoder, polynomial evaluation, scalar extension, code]

Any fixed integer code has the same coefficients after evaluation.
-/
theorem evaluates [Fintype I] [Algebra F K] (z : K) (e : J → I → ℤ)
    (w : I → F[X]) (j : J) :
    aeval z (code e w j) = code e (fun i => aeval z (w i)) j := by
  simp [code]

abbrev Tape (J : Type) (k : ℕ) := J → Slot (2^(k+1)) × Bool

def draw [Fintype I] [Fintype J] [CharP F prime] (k : ℕ) (e : J → I → ℤ)
    (w : I → F[X]) (x : Tape J k) : F[X] :=
  ∑ j, code e w j * liftBase F (embed prime _ (step id (x j)))

/--
id: F2250
from: [I0316, F2248, F2249, F2244]
keywords: [divisibility, projected equation, splitting field, signed shift]

A vanishing negacyclic response forces the tested scalar equation
at the root, even if the individual summands wrap around.
-/
theorem force [Fintype I] [Fintype J] [CharP F prime] [Algebra F K] (k : ℕ)
    (z : K) (hz : aeval z (modulus F (2^(k+2))) = 0)
    (e : J → I → ℤ) (w : I → F[X]) (x : Tape J k)
    (h : modulus F (2^(k+2)) ∣ draw k e w x) :
    (∑ j, code e (fun i => aeval z (w i)) j *
      label (arrow (F := F) z) (2^(k+1)) (x j)) = 0 := by
  have eq : aeval z (draw k e w x) = 0 := by
    obtain ⟨g,hg⟩ := h
    rw [hg,map_mul,hz,zero_mul]
  simp only [draw,map_sum,map_mul,evaluates] at eq
  exact eq

variable [Fintype I] [Fintype J] [DecidableEq J]

def Distance (e : J → I → ℤ) (n : ℕ) :=
  ∀ (L : Type) [Field L] [CharP L prime] [DecidableEq L],
    ∀ u : I → L, u ≠ 0 → n ≤ #{j | code e u j ≠ 0}

/--
id: F2251
from: [I0316, F2247, F2248, F2250, F2243]
keywords: [ring projection, coded selector, minimum distance, arbitrary field extension]

The root is fixed using the discrepancy. Only one field test is
charged, regardless of the number of irreducible factors.
-/
theorem miss [Finite F] [CharP F prime] (k : ℕ)
    (e : J → I → ℤ) (w : I → F[X]) (ne : w ≠ 0)
    (short : ∀ i, (w i).natDegree < 2^(k+2))
    {n B : ℕ} (small : 2*n^2 < prime) (even : Even n) (pos : 0 < n)
    (dist : Distance e n) (bound : LatticeReturns.count (k+2) n * B ≤ (2^(k+3))^n)
    (ok : Finset (Tape J k))
    (forces : ∀ x ∈ ok, modulus F (2^(k+2)) ∣ draw k e w x) :
    ok.card * B ≤ Fintype.card (Tape J k) := by
  classical
  let p := modulus F (2^(k+2))
  let L := p.SplittingField
  letI : Finite L := Module.finite_of_finite F
  letI : Fintype L := Fintype.ofFinite _
  letI : CharP L prime := charP_of_injective_ringHom (algebraMap F L).injective prime
  obtain ⟨z,hz,h⟩ := witness (k+2) (SplittingField.splits p) w ne short
  exact test k (arrow (F := F) z) (root _ z hz) small even pos _
    (dist L _ h) bound ok fun x hx => force k z hz e w x (forces x hx)

/--
id: F2252
from: [I0316, F2251, F2193]
keywords: [false reading, arbitrary decoder, normal form, collision probability]

A different result under any fixed decoder supplies the nonzero
difference. Bound degrees for both sides before comparing them.
-/
theorem wrong [Finite F] [CharP F prime] (k : ℕ)
    (e : J → I → ℤ) (y u : I → F[X]) (dec : (I → F[X]) → A) (ne : dec y ≠ dec u)
    (hy : ∀ i, (y i).natDegree < 2^(k+2)) (hu : ∀ i, (u i).natDegree < 2^(k+2))
    {n B : ℕ} (small : 2*n^2 < prime) (even : Even n) (pos : 0 < n)
    (dist : Distance e n) (bound : LatticeReturns.count (k+2) n * B ≤ (2^(k+3))^n)
    (ok : Finset (Tape J k))
    (forces : ∀ x ∈ ok, modulus F (2^(k+2)) ∣ draw k e y x - draw k e u x) :
    ok.card * B ≤ Fintype.card (Tape J k) := by
  have diff : y-u ≠ 0 := sub_ne_zero.mpr fun eq => ne (congrArg dec eq)
  have hd (i) : ((y-u) i).natDegree < 2^(k+2) :=
    (natDegree_sub_le (y i) (u i)).trans_lt (max_lt (hy i) (hu i))
  apply miss k e (y-u) diff hd small even pos dist bound ok
  intro x h
  have eq : draw k e (y-u) x = draw k e y x - draw k e u x := by
    simp [draw,code,mul_sub,sub_mul,sum_sub_distrib]
  rw [eq]
  exact forces x h

end
end Akita.VisibleComponent
