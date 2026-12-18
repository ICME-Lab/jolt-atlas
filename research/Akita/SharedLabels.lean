import Akita.LabelScatter
import Akita.MultipleRoots
import Akita.ShiftWork

/-! I0755. A fixed erroneous group witnesses failure even when all
groups share one pair of challenges. Keep the comparisons separate. -/
namespace Akita.SharedLabels
open Finset Suffix ShiftWork LabelScatter RowCheck
variable {B I J F : Type*} [Field F]

/--
id: F5603
from: [I0755, F5598]
keywords: [shared slope, common pole, grouped comparison, local degree]

A single fixed false group suffices. The common comparison has to
check that group as well, with both bag sizes bounded before the draw.
-/
theorem maximum [Fintype F] [DecidableEq F] (e : B × B → F) (h : B → F)
    (he : Function.Injective e) (hh : Function.Injective h)
    (s : J → Finset I) (g a b : J → I → B) (d : J → Multiset B) (u v : B → B)
    (m : ℕ) (size : ∀ j, max (s j).card (d j).card ≤ m)
    (bad : ∃ j, ¬ good (s j) (g j) (a j) (b j) (d j) u v)
    (ok : Finset (DummyProduct.Draw F))
    (test : ∀ z ∈ ok, ∀ j, DummyProduct.test (actual e h (s j) (g j) (a j) (b j)) z =
                      DummyProduct.test (expected e h (d j) u v) z) :
    bound (Q F) m ok := by
  obtain ⟨j,hj⟩ := bad
  have one := LabelScatter.risk e h he hh (s j) (g j) (a j) (b j) (d j)
    u v hj ok (fun z hz => test z hz j)
  exact one.trans (Nat.mul_le_mul_right _ (size j))

/--
id: F5604
from: [I0755, F5603, F1333]
keywords: [23-bit work predicate, grouped labels, ideal query, local term]

The predicate must be sampled independently with the same pair of
coordinates. This prices one comparison event per ideal query.
-/
theorem guarded [Fintype F] (q : Q F = order) {m : ℕ} (cap : m < 2^31)
    (s : Finset (DummyProduct.Draw F)) (small : bound (Q F) m s) :
    bound (2^120) 1 (allowed s 23) := by
  refine protect s small (Fintype.card_pos (α := F)) ?_
  rw [q]
  unfold priced order
  omega

/--
id: F5605
from: [I0755, F5555, F5604]
keywords: [rounding boundary, field size, degree cap, equality case]

The degree cap cannot be rounded up to a power of two at the
same guard width using this bound.
-/
theorem price :
    priced order (2^31-1) 120 23 ∧ ¬ priced order (2^31) 120 23 ∧
    ¬ priced order (2^31-1) 120 22 ∧ priced order (2^31) 120 24 := by
  unfold priced order
  decide

/--
id: F5606
from: [I0755]
keywords: [address recovery, tile number, pooled rectangle, quotient]

One common tile and two local offsets recover both addresses.
The original dictionary boundaries restrict the common tile.
-/
theorem recover {a b g w : ℕ} (pos : 0<w) (ha : a<g*w)
    (same : a/w=b/w) :
    ∃ c<g, ∃ i<w, ∃ j<w, a=c*w+i ∧ b=c*w+j := by
  refine ⟨a/w,(Nat.div_lt_iff_lt_mul pos).mpr ha, a%w,Nat.mod_lt _ pos,
    b%w,Nat.mod_lt _ pos,?_,?_⟩
  · rw [mul_comm, Nat.div_add_mod]
  · rw [same,mul_comm, Nat.div_add_mod]

/--
id: F5607
from: [I0755, F0976, F5606]
keywords: [shared tile, discrepancy polynomial, address dictionary, multilinear test]

Two dictionary reads of the high tile number at one fresh point
detect a mismatch of fixed addresses under an injective encoding.
-/
theorem tile [DecidableEq F] {n g w : ℕ} (a b : Row n → ℕ)
    (e : ℕ → F) (he : Set.InjOn e (Set.Iio g)) (pos : 0<w)
    (ha : ∀ i, a i < g*w) (hb : ∀ i, b i < g*w)
    (j : Row n) (bad : a j/w ≠ b j/w) (S : Finset F) :
    #{r ∈ Fintype.piFinset (fun _ : Fin n => S) |
      (∑ i, e (a i/w)*eqWeight r i) = ∑ i, e (b i/w)*eqWeight r i} /
    (#S^n : ℚ≥0) ≤ (n : ℚ≥0) / #S := by
  have ne : e (a j/w) - e (b j/w) ≠ 0 := sub_ne_zero.mpr fun h =>
    bad (he ((Nat.div_lt_iff_lt_mul pos).mpr (ha j))
      ((Nat.div_lt_iff_lt_mul pos).mpr (hb j)) h)
  have t := MultipleRoots.rootRisk (fun i => e (a i/w) - e (b i/w)) j ne S
  simpa only [sub_mul,sum_sub_distrib,sub_eq_zero] using t

/--
id: F5608
from: [I0755]
keywords: [causal mask, strict rectangle, bottom triangles, diagonal]

At width 2w the two inclusive diagonal triangles and one strict
rectangle are disjoint. A second split acts only on a triangle.
-/
theorem split {t k w : ℕ} (ht : t<2*w) (hk : k<2*w) :
    k ≤ t ↔ (t<w ∧ k≤t) ∨ (w≤t ∧ t-w<w ∧ k<w) ∨
      (w≤t ∧ w≤k ∧ t-w<w ∧ k-w<w ∧ k-w≤t-w) := by omega

/--
id: F5609
from: [I0755, F5608, F5604]
keywords: [head grouping, count storage, shared product, nonempty remainder]

After splitting eight times the products fit the strict degree
bound in both examples with at most 31 count bits per key. This
includes counts for allowed keys with multiplicity zero.
-/
theorem exampleSizes :
    64*8192*(8192-32)/2 < (2^31:ℕ) ∧
    16*16384*(16384-64)/2 < (2^31:ℕ) ∧
    1152=64*18 ∧ 1152=16*72 ∧
    2*18*31*2^17 = (279*2^19:ℕ) ∧
    2*72*31*2^17 = (558*2^20:ℕ) := by decide

end Akita.SharedLabels
