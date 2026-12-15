import Akita.AdaptiveOrbits
import Mathlib.Data.Fintype.EquivFin

/-! I0299. A bounded-energy alphabet for the application projection.
The two estimates condition on opposite coordinates of one product. -/
namespace Akita.SelectorEnergy
open Finset Function
variable {a n k m : ℕ}

abbrev Digit (a : ℕ) := Fin (2*a+1)
def cost (x : Digit a) := (Int.natAbs (x.val-a : ℤ))^2
def mass (v : Fin n → Digit a) := ∑ i, cost (v i)
def ball (n a k : ℕ) := univ.filter fun v : Fin n → Digit a => mass v ≤ k

/--
id: F2095
from: [I0299, E02421]
keywords: [theta series, empty vector, lattice point count]

The zero-dimensional closed ball has one point.
-/
theorem empty (a k : ℕ) : (ball 0 a k).card = 1 := by
  simp [ball,mass]

/--
id: F2096
from: [I0299, E02421, E02424]
keywords: [integer lattice points, energy, theta polynomial, squared norm]

An exact count for every radius, dimension and coordinate cap.
-/
theorem step (n a k : ℕ) :
    (ball (n+1) a k).card =
      ∑ x : Digit a, if cost x ≤ k then (ball n a (k-cost x)).card else 0 := by
  let e : Digit a × (Fin n → Digit a) ≃ (Fin (n+1) → Digit a) :=
    Fin.consEquiv (fun _ => Digit a)
  have cnt (l t : ℕ) : (ball l a t).card =
      ∑ v : Fin l → Digit a, if mass v ≤ t then 1 else 0 := by simp [ball]
  rw [cnt, ← Equiv.sum_comp e, Fintype.sum_prod_type]
  refine sum_congr rfl (fun x _ => ?_)
  have eq (v : Fin n → Digit a) : mass (e (x,v)) = cost x + mass v := by
    simp [mass,Fin.sum_univ_succ,e,Fin.consEquiv]
  by_cases hx : cost x ≤ k
  · rw [if_pos hx,cnt]
    refine sum_congr rfl (fun v _ => ?_)
    simp only [eq,show cost x+mass v ≤ k ↔ mass v ≤ k-cost x by omega]
  · rw [if_neg hx]
    exact sum_eq_zero fun v _ => if_neg (by rw [eq]; omega)

/--
id: F2097
from: [I0299]
keywords: [selector alphabet, capacity, fixed entropy, codebook]

The count is a sharp threshold for an injective selector index
under the per-vector and per-coordinate restrictions.
-/
theorem capacity (n a k L : ℕ) :
    Nonempty (Fin L ↪ ↥(ball n a k)) ↔ L ≤ (ball n a k).card := by
  rw [Embedding.nonempty_iff_card_le,Fintype.card_fin,Fintype.card_coe]

abbrev Tags (m : ℕ) := Fin m → Bool × Bool
def flip (s : Tags m) (v : OrbitProjection.Pair m) : OrbitProjection.Pair m :=
  fun i => (if (s i).1 then (v i).1 else -(v i).1,
            if (s i).2 then (v i).2 else -(v i).2)

def cap (b : ℤ) (v : OrbitProjection.Pair m) :=
  ∀ i, |(v i).1| ≤ b ∧ |(v i).2| ≤ b

/--
id: F2098
from: [I0299, E02425]
keywords: [independent signs, sign symmetry, signed permutation]

Even an alphabet not closed under coordinate sign changes remains
injectively indexed once the signs are fixed.
-/
theorem involution (s : Tags m) : Involutive (flip s) := by
  intro v
  funext i
  cases h : s i with
  | mk a b => cases a <;> cases b <;> simp [flip,h]

/--
id: F2099
from: [I0299, E02425]
keywords: [coefficient cap, energy invariance, independent signs]

Changing signs preserves the coordinate magnitudes and hence their energy.
-/
theorem magnitudes (s : Tags m) (v : OrbitProjection.Pair m) (i : Fin m) :
    |(flip s v i).1| = |(v i).1| ∧ |(flip s v i).2| = |(v i).2| := by
  simp only [flip]
  split <;> split <;> simp

/--
id: F2100
from: [I0299, F2071, F2098, F2099]
keywords: [negacyclic challenge, coefficient bound, short selector, unit differences]

The two independently sampled indices may be conditioned in either
order. For fixed signs the unit test applies to every pair of indices.
-/
theorem eligible {p : ℕ} [Fact p.Prime] (hp : ∃ b, p = 5 + 8*b)
    (d : ℕ) (hn : ¬p ∣ 2^(d+3)) (r : ZMod p) (hr : r^2 = -1)
    {S : Type*} [CommRing S] (f : Polynomial (ZMod p) →+* S)
    (rel : f (Polynomial.X^(2^(d+2)) + 1) = 0)
    {v w : OrbitProjection.Pair (2^(d+1))} {b : ℤ}
    (room : 8*b^2 < (p:ℤ)) (hv : cap b v) (hw : cap b w) (ne : v ≠ w)
    (s : Tags (2^(d+1))) :
    IsUnit (f (OrbitProjection.encode p (flip s v)) - f (OrbitProjection.encode p (flip s w))) := by
  refine OrbitProjection.difference hp d hn r hr f rel ?_ ((involution s).injective.ne ne)
  intro i
  have small (x y : ℤ) (hx : |x| ≤ b) (hy : |y| ≤ b) : (x-y)^2 ≤ (2*b)^2 := by
    rw [← sq_abs]
    apply pow_le_pow_left₀ (abs_nonneg _)
    exact (abs_sub x y).trans (by linarith)
  have u := small _ _ ((magnitudes s v i).1.le.trans (hv i).1)
    ((magnitudes s w i).1.le.trans (hw i).1)
  have t := small _ _ ((magnitudes s v i).2.le.trans (hv i).2)
    ((magnitudes s w i).2.le.trans (hw i).2)
  linarith

/--
id: F2101
from: [I0299, F0007, F0010, E02425]
keywords: [row-dependent challenge, conditioning, collision count, projection]

Different signed alphabets at the rows are allowed. In particular
freeze all the sign choices and count over just the independent indices.
-/
theorem collision {R I C X : Type*} [Ring R] [Fintype I] [DecidableEq I]
    [Fintype C] [AddCommGroup X] [Module R X] (g : I → C → R)
    (units : ∀ i u v, u ≠ v → IsUnit (g i u - g i v))
    {x y : I → X} (ne : x ≠ y) (good : Finset (I → C))
    (eq : ∀ t ∈ good, Fold.response (fun i => g i (t i)) x =
      Fold.response (fun i => g i (t i)) y) :
    good.card * Fintype.card C ≤ Fintype.card (I → C) := by
  obtain ⟨i, hi⟩ := Function.ne_iff.mp ne
  let pack : (↥good × C) → I → C := fun p => update p.1.val i p.2
  have inj : Injective pack := by
    rintro ⟨⟨t, ht⟩, u⟩ ⟨⟨s, hs⟩, v⟩ h
    change update t i u = update s i v at h
    have off (j) (hj : j ≠ i) : t j = s j := by
      simpa [update_of_ne hj] using congrFun h j
    have atSlot : t i = s i := by
      by_contra hn
      exact hi (Fold.fork_eq (c := fun j => g j (t j)) (d := fun j => g j (s j))
        (fun j hj => congrArg (g j) (off j hj)) (units i _ _ hn) (eq t ht) (eq s hs))
    have ts : t = s := funext fun j => if hj : j = i then hj ▸ atSlot else off j hj
    exact Prod.ext (Subtype.ext ts) (by simpa using congrFun h i)
  simpa only [Fintype.card_prod, Fintype.card_coe] using Fintype.card_le_of_injective pack inj

/--
id: F2102
from: [I0299, F2101]
keywords: [multiple projections, independent choices, common partials, challenge repetition]

All repetitions test the same fixed quantities. A Cartesian
upper bound also allows a final test coupling the repetitions.
-/
theorem repeat_bound {A J : Type*} [Fintype A] [Fintype J] [DecidableEq J]
    (B : J → Finset A) (L : ℕ) (one : ∀ j, (B j).card * L ≤ Fintype.card A)
    (bad : Finset (J → A)) (pass : ∀ x ∈ bad, ∀ j, x j ∈ B j) :
    bad.card * L ^ Fintype.card J ≤ Fintype.card (J → A) := by
  classical
  let send : ↥bad → ((j : J) → ↥(B j)) :=
    fun x j => ⟨x.val j,pass x.val x.property j⟩
  have inj : Injective send := by
    intro x y h
    exact Subtype.ext (funext fun j => congrArg Subtype.val (congrFun h j))
  have p := Fintype.card_le_of_injective send inj
  simp only [Fintype.card_coe,Fintype.card_pi] at p
  rw [Fintype.card_fun]
  refine (Nat.mul_le_mul_right _ p).trans ?_
  rw [← card_univ (α := J), ← prod_const, ← prod_const, ← prod_mul_distrib]
  exact prod_le_prod' (fun j _ => one j)

/--
id: F2103
from: [I0299, F2085, F2101, F2102, E02425]
keywords: [two conditional counts, selector index, sign cube, energy bound]

A bound at fixed signs and a bound at fixed indices can be added.
Neither bound needs to survive conditioning on the other good event.
-/
theorem opposite {A B : Type*} [Fintype A] [Fintype B] [DecidableEq A] [DecidableEq B]
    (miss : B → Finset A) (wide : A → Finset B)
    (u v : ℕ) (one : ∀ b, (miss b).card*u ≤ Fintype.card A)
    (two : ∀ a, (wide a).card*v ≤ Fintype.card B)
    (bad : Finset (A × B)) (why : ∀ x ∈ bad, x.1 ∈ miss x.2 ∨ x.2 ∈ wide x.1) :
    bad.card * u * v ≤ Fintype.card A * Fintype.card B * (u+v) := by
  let x := univ.biUnion (fun b => (miss b) ×ˢ {b})
  let y := univ.biUnion (fun a => ({a} : Finset A) ×ˢ wide a)
  have sub : bad ⊆ x ∪ y := by
    rintro ⟨a,b⟩ h
    rcases why _ h with h'|h'
    · exact mem_union_left _ (mem_biUnion.mpr ⟨b,mem_univ _,mem_product.mpr
        ⟨h', mem_singleton_self _⟩⟩)
    · exact mem_union_right _ (mem_biUnion.mpr ⟨a,mem_univ _,mem_product.mpr
        ⟨mem_singleton_self _,h'⟩⟩)
  have left : x.card*u ≤ Fintype.card B * Fintype.card A := by
    refine (Nat.mul_le_mul_right _ card_biUnion_le).trans ?_
    rw [sum_mul]
    simpa [card_product] using (sum_le_sum (s:=univ) (fun b _ => one b))
  have right : y.card*v ≤ Fintype.card A * Fintype.card B := by
    refine (Nat.mul_le_mul_right _ card_biUnion_le).trans ?_
    rw [sum_mul]
    simpa [card_product] using (sum_le_sum (s:=univ) (fun a _ => two a))
  calc
    _ ≤ (x.card+y.card)*u*v := Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _
      ((card_le_card sub).trans (card_union_le _ _)))
    _ = x.card*u*v + y.card*v*u := by ring
    _ ≤ Fintype.card B * Fintype.card A * v + Fintype.card A * Fintype.card B * u :=
      Nat.add_le_add (Nat.mul_le_mul_right _ left) (Nat.mul_le_mul_right _ right)
    _ = _ := by ring

end Akita.SelectorEnergy
