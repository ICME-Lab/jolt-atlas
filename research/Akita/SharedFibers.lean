import Akita.CommonColumns
import Akita.RotatedMasks
import Mathlib.LinearAlgebra.Matrix.Rank

/-! I0312. Share one draw per position in a family of linear tests.
Separate what the fixed readings determine, how many readings are
needed and how many states the response oracle distinguishes. -/
namespace Akita.SharedFibers
open Function Finset Module
noncomputable section
variable {I J K A D C R : Type*} [CommRing R] [Fintype I] [Fintype J]

def read (u : K → J → R) : (J → R) →ₗ[R] (K → R) where
  toFun w k := ∑ j, u k j * w j
  map_add' w z := by ext k; simp [mul_add, sum_add_distrib]
  map_smul' a w := by
    ext k
    simp only [Pi.smul_apply, RingHom.id_apply, smul_eq_mul, mul_sum]
    exact sum_congr rfl fun j _ => by ring

def table (u : K → J → R) (w : I → J → R) := read u ∘ w

def goal (x w : I → J → R) := ∑ i, read x (w i) i

/--
id: F2192
from: [I0312, F0005, E02488]
keywords: [shared selector, projected source, ring linear read, Fold]

One draw per position gives the same combination of all precomputed
reads even when a selector is reused across all groups and channels.
-/
theorem commute (u : K → J → R) (c : I → R) (w : I → J → R) :
    read u (Fold.response c w) = Fold.response c (table u w) :=
  Fold.map_response (read u) c w

/--
id: F2193
from: [I0312, F2192, F0010, E02488]
keywords: [false target, unit differences, shared selector, collision count]

If the actual reads and an alleged table yield different results
under any fixed decoder, all channels together can still pass the
complete projected equality on at most one alphabet reciprocal.
-/
theorem wrong [DecidableEq I] [Fintype C] (u : K → J → R) (w : I → J → R)
    (y : I → K → R) (dec : (I → K → R) → D) (ne : dec y ≠ dec (table u w))
    (a : C → R) (units : ∀ i j, i ≠ j → IsUnit (a i - a j))
    (good : Finset (I → C))
    (ok : ∀ t ∈ good, Fold.response (a ∘ t) y = read u (Fold.response (a ∘ t) w)) :
    good.card * Fintype.card C ≤ Fintype.card (I → C) := by
  exact Fold.collision_count a units (show y ≠ table u w from fun h => ne (congrArg dec h))
    good fun t ht => (ok t ht).trans (commute u _ w)

/--
id: F2194
from: [I0312, E02490]
keywords: [singleton input, crossed readings, arbitrary decoder, row mask]

If the common readings recover the diagonal sum, their kernel also
forgets no entry in the full matrix of cross readings.
-/
theorem crossed (x : I → J → R) (u : K → J → R)
    (enough : FactorsThrough (goal x) (table u)) :
    FactorsThrough (read x) (read u) := by
  classical
  intro v w eq
  funext i
  let single (z : J → R) (r : I) := if r = i then z else 0
  have h : table u (single v) = table u (single w) := by
    funext r
    by_cases e : r = i <;> simp [table,single,e,eq]
  have e (z : J → R) : goal x (single z) = read x z i := by
    unfold goal
    rw [sum_eq_single i]
    · simp [single]
    · intro r _ hri
      simp [single,hri]
    · simp
  rw [← e v, ← e w]
  exact enough h

/--
id: F2195
from: [I0312, F2194, F0009, E02490]
keywords: [response oracle, state lower bound, off diagonal, exact recovery]

A state that supplies every admitted folded read also determines
every cross reading, even if both decoders are unrestricted.
-/
theorem forced (x : I → J → R) (u : K → J → R)
    (enough : FactorsThrough (goal x) (table u)) (keep : (I → J → R) → A)
    (allowed : (I → R) → Prop)
    (forks : ∀ i, ∃ c d, allowed c ∧ allowed d ∧
      (∀ j, j ≠ i → c j = d j) ∧ IsUnit (c i - d i))
    (supply : ∀ c, allowed c → FactorsThrough (Fold.response c ∘ table u) keep) :
    FactorsThrough (table x) keep := by
  have reads := (Fold.before_draw_iff keep (table u) allowed forks).mp supply
  intro v w eq
  exact funext fun i => crossed x u enough (congrFun (reads eq) i)

/--
id: F2196
from: [I0312, F2194]
keywords: [shared rows, arbitrary decoder, crossed readings, diagonal sum]

Conversely, if the read on a single group vector suffices for all
rows of the mask, it suffices for the original query.
-/
theorem criterion (x : I → J → R) (u : K → J → R) :
    FactorsThrough (goal x) (table u) ↔ FactorsThrough (read x) (read u) := by
  refine ⟨crossed x u, ?_⟩
  intro h v w eq
  exact sum_congr rfl fun i _ => congrFun (h (congrFun eq i)) i

/--
id: F2197
from: [I0312, F2196, F2180]
keywords: [ring factorization, common rows, signed projection, shared mask]

A ring factorization is sufficient and gives an explicit linear decoder.
-/
theorem sufficient [Fintype K] (x : I → J → R) (a : I → K → R) (u : K → J → R)
    (fac : ∀ i j, x i j = ∑ k, a i k * u k j) (w : I → J → R) :
    goal x w = ∑ i, ∑ k, a i k * table u w i k := by
  refine sum_congr rfl fun i _ => ?_
  change (∑ j, x i j * w i j) = ∑ k, a i k * ∑ j, u k j * w i j
  simp only [fac, mul_sum, sum_mul, mul_assoc]
  rw [sum_comm]

section FieldRead
variable {F : Type*} [Field F]

omit [Fintype I] in
/--
id: F2198
from: [I0312, F2182]
keywords: [padded basis, row rank, factorization]

Every channel budget at least the row rank admits a factorization.
-/
theorem pad (x : I → J → F) (n : ℕ)
    (h : finrank F (CommonColumns.rowSpace x) ≤ n) :
    ∃ a : I → Fin n → F, ∃ u : Fin n → J → F, ∀ i j, x i j = ∑ k, a i k * u k j := by
  obtain ⟨a,u,e⟩ := CommonColumns.attain x
  obtain ⟨m,rfl⟩ := Nat.exists_eq_add_of_le h
  refine ⟨fun i => Fin.append (a i) (0 : Fin m → F), Fin.append u (0 : Fin m → J → F), ?_⟩
  intro i j
  rw [Fin.sum_univ_add]
  simp [Fin.append_left, Fin.append_right, e]

/--
id: F2199
from: [I0312, F2181, E02490]
keywords: [matrix rank, reading range, state count]

The range of all crossed masks on one field vector has exactly
the field cardinality raised to the row rank.
-/
theorem images [Fintype F] (x : I → J → F)
    [Fintype ↥(LinearMap.range (read x))] :
    Fintype.card (LinearMap.range (read x)) =
      Fintype.card F ^ finrank F (CommonColumns.rowSpace x) := by
  rw [Module.card_eq_pow_finrank (K := F)]
  have e : read x = (Matrix.of x).mulVecLin := by
    ext v i
    rfl
  rw [e]
  exact congrArg (fun n => Fintype.card F ^ n) (Matrix.rank_eq_finrank_span_row (Matrix.of x))

end FieldRead

section Components
variable {L : Type*} {F : L → Type*} [∀ s, Field (F s)]

def part (x : I → J → ∀ s, F s) (s : L) (i : I) (j : J) := x i j s

omit [Fintype I] in
/--
id: F2200
from: [I0312, F2198, F2181, E02489]
keywords: [CRT, common row factorization, component ranks, product of fields]

One ring channel can carry one independent row in every factor.
The smallest common width is the maximum of the component ranks.
-/
theorem width (x : I → J → ∀ s, F s) (n : ℕ) :
    (∃ a : I → Fin n → ∀ s, F s, ∃ u : Fin n → J → ∀ s, F s,
      ∀ i j, x i j = ∑ k, a i k * u k j) ↔
    ∀ s, finrank (F s) (CommonColumns.rowSpace (part x s)) ≤ n := by
  constructor
  · rintro ⟨a,u,h⟩ s
    have e : ∀ i j, part x s i j = ∑ k, a i k s * u k j s := by
      intro i j
      simpa only [part,sum_apply,Pi.mul_apply] using congrFun (h i j) s
    simpa using CommonColumns.lower (part x s) (part a s) (part u s) e
  · intro h
    choose a u e using fun s => pad (part x s) n (h s)
    refine ⟨fun i k s => a s i k, fun k j s => u s k j, ?_⟩
    intro i j
    funext s
    simpa only [part,sum_apply,Pi.mul_apply] using e s i j

/--
id: F2201
from: [I0312, E02489]
keywords: [component reading, ring dot product, product of fields]

Each field sees just its own mask rows and sources.
-/
theorem separate (x : K → J → ∀ s, F s) (w : J → ∀ s, F s) (i : K) (s : L) :
    read x w i s = read (part x s) (fun j => w j s) i := by
  simp [read,sum_apply,part]

/--
id: F2202
from: [I0312, F2194, F2201]
keywords: [product of fields, component restriction, nonlinear decoder]

With the other source components set to zero, the same argument
forces every component of the alleged common readings to suffice.
-/
theorem component (x : I → J → ∀ s, F s) (u : K → J → ∀ s, F s)
    (enough : FactorsThrough (goal x) (table u)) (s : L) :
    FactorsThrough (read (part x s)) (read (part u s)) := by
  classical
  intro v w eq
  let put (z : J → F s) (j : J) : ∀ l, F l := Pi.single s (z j)
  have row (z : J → F s) : (fun j => put z j s) = z := by funext j; simp [put]
  have h : read u (put v) = read u (put w) := by
    funext k l
    rw [separate, separate]
    by_cases e : l = s
    · subst l
      rw [row, row]
      exact congrFun eq k
    · have zero (z : J → F s) : (fun j => put z j l) = 0 := by
        funext j
        simp [put,e]
      rw [zero,zero]
  funext i
  have hx := congrFun (congrFun (crossed x u enough h) i) s
  rwa [separate, separate, row, row] at hx

variable [∀ s, Fintype (F s)]

/--
id: F2203
from: [I0312, F2199, F2202, E02490]
keywords: [nonlinear decoder, number of ring channels, component rank, shared projection]

The component rank bound still applies to every exact decoder of
the same ring readings on unrestricted finite inputs.
-/
theorem minimum [Fintype K] (x : I → J → ∀ s, F s) (u : K → J → ∀ s, F s)
    (enough : FactorsThrough (goal x) (table u)) (s : L) :
    finrank (F s) (CommonColumns.rowSpace (part x s)) ≤ Fintype.card K := by
  classical
  let f := read (part x s)
  let g := read (part u s)
  have onto := f.surjective_rangeRestrict
  have inj : Injective (g ∘ surjInv onto) := by
    intro v w e
    apply Subtype.ext
    have eq := component x u enough s e
    exact (congrArg Subtype.val (surjInv_eq onto v)).symm.trans
      (eq.trans (congrArg Subtype.val (surjInv_eq onto w)))
  have bound := Fintype.card_le_of_injective _ inj
  rw [Fintype.card_fun, images] at bound
  exact (Nat.pow_le_pow_iff_right (Fintype.one_lt_card)).mp bound

variable [Fintype L] [DecidableEq L] [DecidableEq I]

/--
id: F2204
from: [I0312, F2199, F2201, E02490]
keywords: [state cardinality, component images, rank sum, exact recovery]

An unrestricted table realizes every tuple of component read images,
independently at each folded position. This gives a matching state
count for supplying every cross reading.
-/
theorem states (x : I → J → ∀ s, F s) (keep : (I → J → ∀ s, F s) → A) [Fintype A]
    (supply : FactorsThrough (table x) keep) :
    (∏ s, Fintype.card (F s) ^ finrank (F s) (CommonColumns.rowSpace (part x s))) ^
      Fintype.card I ≤ Fintype.card A := by
  classical
  let f (s : L) := read (part x s)
  let Y (s : L) := ↥(LinearMap.range (f s))
  let back (y : I → ∀ s, Y s) (i : I) (j : J) (s : L) :=
    surjInv (f s).surjective_rangeRestrict (y i s) j
  have val (y : I → ∀ s, Y s) (i r : I) (s : L) :
      table x (back y) i r s = (y i s).val r := by
    change read x (back y i) r s = _
    rw [separate]
    exact congrFun (congrArg Subtype.val
      (surjInv_eq (f s).surjective_rangeRestrict (y i s))) r
  have inj : Injective (keep ∘ back) := by
    intro y z h
    have e := supply h
    funext i s
    apply Subtype.ext
    funext r
    rw [← val, ← val, e]
  have bound := Fintype.card_le_of_injective _ inj
  rw [Fintype.card_fun, Fintype.card_pi] at bound
  simpa only [Y, f, images] using bound

/--
id: F2205
from: [I0312, F2204, F2201, F2199]
keywords: [state count, attainable storage, range restriction, CRT]

Encoding each image by its element of the appropriate range suffices
with exactly the preceding number of possible labels.
-/
theorem store (x : I → J → ∀ s, F s) :
    let B := I → ∀ s, ↥(LinearMap.range (read (part x s)))
    (∃ keep : (I → J → ∀ s, F s) → B, FactorsThrough (table x) keep) ∧ Nat.card B =
        (∏ s, Fintype.card (F s) ^ finrank (F s) (CommonColumns.rowSpace (part x s))) ^
          Fintype.card I := by
  classical
  let f (s : L) := read (part x s)
  intro B
  let keep (w : I → J → ∀ s, F s) : B :=
    fun i s => (f s).rangeRestrict (fun j => w i j s)
  refine ⟨⟨keep, ?_⟩, ?_⟩
  · intro v w eq
    funext i r s
    change read x (v i) r s = read x (w i) r s
    rw [separate,separate]
    exact congrFun (congrArg Subtype.val (congrFun (congrFun eq i) s)) r
  · unfold B
    rw [Nat.card_eq_fintype_card,Fintype.card_fun,Fintype.card_pi]
    simp only [images]

end Components

/--
id: F2206
from: [I0312, F2194, E02491]
keywords: [constant coefficient, separating family, nonlinear decoder, scalar goal]

If scaled readings of the requested scalar distinguish ring elements,
being able to decode just that scalar already determines the ring answer.
-/
theorem scalar (x : I → J → R) (u : K → J → R) (out : R → D)
    (sep : ∀ a b, (∀ r, out (r*a) = out (r*b)) → a = b)
    (ok : FactorsThrough (out ∘ goal x) (table u)) :
    FactorsThrough (goal x) (table u) := by
  intro v w eq
  apply sep
  intro r
  have scale (z : I → J → R) : goal x (r • z) = r * goal x z := by
    simp only [goal,Pi.smul_apply,map_smul,smul_eq_mul,mul_sum]
  rw [← scale,← scale]
  apply ok
  funext i
  change read u (r • v i) = read u (r • w i)
  rw [map_smul, map_smul]
  exact congrArg (r • ·) (congrFun eq i)

/--
id: F2207
from: [I0312, F2206, F2091]
keywords: [negacyclic, power basis, coefficient isolation, scalar goal]

The constant coefficient is separating under shifts in the
negacyclic power basis.
-/
theorem negacyclic {n : ℕ} [NeZero n] {F : Type*} [Field F] [Algebra F R]
    (b : Basis (Fin n) F R) (u : R)
    (power : ∀ i, b i = u^i.val) (rel : u^n = -1)
    (v w : R) (h : ∀ r, b.coord 0 (r*v) = b.coord 0 (r*w)) : v = w := by
  apply b.repr.injective
  ext i
  have e := h (u^(n-i.val))
  rwa [RotatedMasks.coordinate b u power rel, RotatedMasks.coordinate b u power rel,
    neg_inj] at e

end
end Akita.SharedFibers
