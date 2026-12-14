import Akita.Schedule

/-! Coordinate extraction conditional on exact branch equations with
common targets. Branch responses need not come from any fixed source.
This treats a single non-terminal step, before Fiat-Shamir or recursion. -/

namespace Akita.Fold
open Function Fintype

variable {K C : Type*} [Fintype K] [DecidableEq K] [Fintype C]

def Neighbor (k : K) (t s : K → C) : Prop :=
  (∀ j, j ≠ k → t j = s j) ∧ t k ≠ s k

/--
id: F0034
from: [I0048, F0010, F0026]
keywords: [fork extraction, weak source, isolated centers]

At most |K|/|C| of the full product consists of accepted centers
that lack an accepted neighbor along some coordinate. No assumption on
the reason for refusing a branch is needed.
-/
theorem isolated_count (ok lonely : Finset (K → C))
    (fail : ∀ t ∈ lonely, t ∈ ok ∧ ∃ k, ∀ s ∈ ok, ¬Neighbor k t s) :
    lonely.card * card C ≤ card K * card (K → C) := by
  classical
  choose pos hpos using fun t : ↥lonely => (fail t t.property).2
  let pack : (↥lonely × C) → K × (K → C) :=
    fun p => (pos p.1, update p.1.val (pos p.1) p.2)
  have inj : Injective pack := by
    rintro ⟨t,u⟩ ⟨s,v⟩ h
    have ep : pos t = pos s := congrArg Prod.fst h
    have e : update t.val (pos t) u = update s.val (pos s) v := congrArg Prod.snd h
    rw [← ep] at e
    have off (j) (hj : j ≠ pos t) : t.val j = s.val j := by
      simpa [update_of_ne hj] using congrFun e j
    have atPos : t.val (pos t) = s.val (pos t) := by
      by_contra ne
      exact hpos t s (fail s s.property).1 ⟨off, ne⟩
    have ts : t.val = s.val := funext fun j => if hj : j = pos t then hj ▸ atPos else off j hj
    exact Prod.ext (Subtype.ext ts) (by simpa using congrFun e (pos t))
  simpa only [card_prod, card_coe] using card_le_of_injective pack inj

/--
id: F0035
from: [I0048, F0034]
keywords: [fork extraction, weak source, common center]

Sufficient density gives one common center and one neighbor per
slot. All separately tested groups can use these same branches.
-/
theorem center_exists (ok : Finset (K → C))
    (many : card K * card (K → C) < ok.card * card C) :
    ∃ t ∈ ok, ∃ next : K → K → C, ∀ k, next k ∈ ok ∧ Neighbor k t (next k) := by
  classical
  by_contra no
  apply many.not_ge
  apply isolated_count ok ok
  intro t ht
  refine ⟨ht, ?_⟩
  by_contra! good
  choose next hn using good
  exact no ⟨t, ht, next, hn⟩

variable {R X Y I : Type*} [Ring R] [Fintype I] [AddCommGroup X] [Module R X]
  [AddCommGroup Y] [Module R Y]

omit [Fintype K] [Fintype C] [DecidableEq K] in
/--
id: F0036
from: [I0048, F0008, F0026, F0035]
keywords: [fork extraction, weak source, block recovery]

Extract a weak source for an arbitrary exact branch response. The
short objects are the response differences, not their quotients by units.
The same neighbor can be used by all groups touching its slot.
-/
theorem extract_blocks (a : C → R) (units : ∀ u v, u ≠ v → IsUnit (a u - a v))
    (t : K → C) (next : K → K → C) (near : ∀ k, Neighbor k t (next k))
    (slot : I → K) (inj : Injective slot) (z : (K → C) → X)
    (H : X →ₗ[R] Y) (e : I → Y)
    (hc : H (z t) = response (a ∘ t ∘ slot) e)
    (hd : ∀ k, H (z (next k)) = response (a ∘ next k ∘ slot) e) :
    ∃ x : I → X, ∀ i, H (x i) = e i ∧
      z t - z (next (slot i)) = (a (t (slot i)) - a (next (slot i) (slot i))) • x i := by
  let δ (k : K) := a (t k) - a (next k k)
  have unit (k) : IsUnit (δ k) := units _ _ (near k).2
  let x (i : I) := (↑(unit (slot i)).unit⁻¹ : R) • (z t - z (next (slot i)))
  have witness (i) : z t - z (next (slot i)) = δ (slot i) • x i := by
    unfold x
    rw [smul_smul, (unit _).mul_val_inv, one_smul]
  refine ⟨x, fun i => ⟨?_, witness i⟩⟩
  exact fork_relation H (c := a ∘ t ∘ slot) (d := a ∘ next (slot i) ∘ slot)
    (i := i) (fun j hj => congrArg a ((near _).1 _ (inj.ne hj)))
    (unit _) (witness i) hc (hd _)

/--
id: F0037
from: [I0043, I0048, F0020, F0035, F0036]
keywords: [fork extraction, weak source, paired inner images]

Recover both original inner images and the cross-group affine
relation block by block from a dense set of exact accepting branches.
The branch functions z and w may behave arbitrarily outside that set.
-/
theorem extract_pair {V W T : Type*} [AddCommGroup V] [Module R V]
    [AddCommGroup W] [Module R W] [AddCommGroup T] [Module R T]
    (a : C → R) (units : ∀ u v, u ≠ v → IsUnit (a u - a v))
    (ok : Finset (K → C)) (many : card K * card (K → C) < ok.card * card C)
    (slot : I → K) (inj : Injective slot) (z : (K → C) → X) (w : (K → C) → Y)
    (A : X →ₗ[R] V) (B : Y →ₗ[R] W) (F : X →ₗ[R] T) (G : Y →ₗ[R] T)
    (u : I → V) (v : I → W) (k : I → T)
    (test : ∀ t ∈ ok, A (z t) = response (a ∘ t ∘ slot) u ∧
      B (w t) = response (a ∘ t ∘ slot) v ∧ G (w t) - F (z t) = response (a ∘ t ∘ slot) k) :
    ∃ x : I → X, ∃ y : I → Y, ∃ t ∈ ok, ∀ i,
      A (x i) = u i ∧ B (y i) = v i ∧ G (y i) - F (x i) = k i ∧
      ∃ s ∈ ok, Neighbor (slot i) t s ∧
        z t - z s = (a (t (slot i)) - a (s (slot i))) • x i ∧
        w t - w s = (a (t (slot i)) - a (s (slot i))) • y i := by
  obtain ⟨t, ht, next, hn⟩ := center_exists ok many
  have near (j) := (hn j).2
  obtain ⟨x, hx⟩ := extract_blocks a units t next near slot inj z A u
    (test t ht).1 (fun j => (test _ (hn j).1).1)
  obtain ⟨y, hy⟩ := extract_blocks a units t next near slot inj w B v
    (test t ht).2.1 (fun j => (test _ (hn j).1).2.1)
  refine ⟨x, y, t, ht, fun i => ⟨(hx i).1, (hy i).1, ?_,
    next (slot i), (hn _).1, near _, (hx i).2, (hy i).2⟩⟩
  exact paired_fork F G k (c := a ∘ t ∘ slot) (d := a ∘ next (slot i) ∘ slot) (i := i)
    (fun j hj => congrArg a ((near _).1 _ (inj.ne hj))) (units _ _ (near _).2)
    (hx i).2 (hy i).2 (test t ht).2.2 (test _ (hn _).1).2.2

/--
id: F0038
from: [I0009, I0048, F0036, F0037]
keywords: [fork extraction, weak source, kernel collision]

Two distinct weak sources with the same inner image yield a nonzero
kernel vector by clearing both denominators. The size bound uses only
subadditivity for differences and the given operator bounds.
-/
theorem weak_collision {S P Q : Type*} [CommRing S] [AddCommGroup P] [Module S P]
    [AddCommGroup Q] [Module S Q] (H : P →ₗ[S] Q) {x y : P} (ne : x ≠ y) (he : H x = H y)
    {d e : S} (hd : IsUnit d) (he' : IsUnit e)
    (size : P → ℕ) (sub : ∀ u v, size (u - v) ≤ size u + size v)
    {D E B C : ℕ} (sd : ∀ u, size (d • u) ≤ D * size u)
    (se : ∀ u, size (e • u) ≤ E * size u) (bx : size (d • x) ≤ B) (by' : size (e • y) ≤ C) :
    ∃ v : P, H v = 0 ∧ v ≠ 0 ∧ size v ≤ E * B + D * C := by
  refine ⟨e • d • x - d • e • y, ?_, ?_, ?_⟩
  · rw [map_sub, map_smul, map_smul, map_smul, map_smul, he, smul_comm e d, sub_self]
  · rw [smul_comm d e]
    exact fun h => ne (hd.smul_left_cancel.mp (he'.smul_left_cancel.mp (sub_eq_zero.mp h)))
  · exact (sub _ _).trans (Nat.add_le_add ((se _).trans (Nat.mul_le_mul_left _ bx))
      ((sd _).trans (Nat.mul_le_mul_left _ by')))

end Akita.Fold
