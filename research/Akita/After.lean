import Akita.Fold

/-! Post-draw state of one group. H represents all retained block-linear
information, e.g. recomposed partials and inner images. Results quantified
over all block tuples do not require that all these tuples are short. -/

namespace Akita.Fold
open Function LinearMap

variable {R I X Y Z : Type*} [Ring R] [Fintype I]
  [AddCommGroup X] [Module R X] [AddCommGroup Y] [Module R Y] [AddCommGroup Z]

def retained (H : X →ₗ[R] Y) (c : I → R) (x : I → X) : (I → Y) × X :=
  (H ∘ x, response c x)

def readSum (L : I → X →+ Z) (x : I → X) : Z := ∑ i, L i (x i)

private lemma only_response [DecidableEq I] (c : I → R) (i : I) (v : X) :
    response c (Pi.single i v) = c i • v := by
  unfold response
  rw [Fintype.sum_eq_single i, Pi.single_eq_same]
  intro j hj
  rw [Pi.single_eq_of_ne hj, smul_zero]

private lemma only_read [DecidableEq I] (L : I → X →+ Z) (i : I) (v : X) :
    readSum L (Pi.single i v) = L i v := by
  unfold readSum
  rw [Fintype.sum_eq_single i, Pi.single_eq_same]
  intro j hj
  rw [Pi.single_eq_of_ne hj, map_zero]

omit [Fintype I] in
private lemma only_zero [DecidableEq I] {H : X →ₗ[R] Y} {v : X} (hv : H v = 0) (i : I) :
    H ∘ (Pi.single i v : I → X) = 0 := by
  funext j
  by_cases h : j = i <;> simp [h, hv]

/--
id: F0012
from: [I0039, F0001, F0005]
keywords: [post-challenge recovery, linear read, invisible directions]

The block reads need only agree on invisible directions after normalizing
by the pivot challenge. They can be arbitrary additive maps, including
coordinate projections which need not commute with the challenge action.
-/
theorem after_sum_iff (H : X →ₗ[R] Y) (c : I → R) (p : I) (u : R) (hu : c p * u = 1)
    (L : I → X →+ Z) :
    FactorsThrough (readSum L) (retained H c) ↔
      ∀ i v, H v = 0 → L i v = L p (u • (c i • v)) := by
  classical
  constructor
  · intro h i v hv
    have hw : H (u • (c i • v)) = 0 := by simp [hv]
    have e := @h (Pi.single i v) (Pi.single p (u • (c i • v))) (by
      unfold retained
      rw [only_zero hv, only_zero hw, only_response, only_response, smul_smul, hu, one_smul])
    rwa [only_read, only_read] at e
  · intro h x y he
    have hx : H ∘ x = H ∘ y := congrArg Prod.fst he
    have hz : response c x = response c y := congrArg Prod.snd he
    apply sub_eq_zero.mp
    calc
      readSum L x - readSum L y = ∑ i, L i (x i - y i) := by
        simp only [readSum, map_sub, Finset.sum_sub_distrib]
      _ = L p (u • (response c x - response c y)) := by
        unfold response
        rw [← Finset.sum_sub_distrib, Finset.smul_sum, map_sum]
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [← smul_sub]
        exact h i _ (by rw [map_sub, sub_eq_zero]; exact congrFun hx i)
      _ = 0 := by rw [hz, sub_self, smul_zero, map_zero]

/--
id: F0013
from: [I0039, F0012]
keywords: [post-challenge recovery, linear read, nonpivot block]

Reading a single nonpivot block gets no extra power from the response.
The compensating change to the pivot is legal here because the source domain
is the full product of modules. The read itself can be nonlinear.
-/
theorem after_one_iff {T : Type*} (H : X →ₗ[R] Y) (c : I → R) {i p : I}
    (diff : i ≠ p) (hp : IsUnit (c p)) (L : X → T) :
    FactorsThrough (fun x : I → X => L (x i)) (retained H c) ↔ FactorsThrough L H := by
  classical
  constructor
  · intro h v w hv
    let d := (↑hp.unit⁻¹ : R) • (c i • (v - w))
    have hd : H d = 0 := by simp [d, map_sub, hv]
    have fix : c p • d = c i • (v - w) := by
      unfold d
      rw [smul_smul, hp.mul_val_inv, one_smul]
    have eq := @h (Pi.single i v) (Pi.single i w + Pi.single p d) (by
      apply Prod.ext
      · change H ∘ _ = H ∘ _
        funext j
        simp only [comp_apply, Pi.add_apply, map_add]
        have hz : H ((Pi.single p d : I → X) j) = 0 := congrFun (only_zero hd p) j
        rw [hz, add_zero]
        by_cases hj : j = i <;> simp [Pi.single_apply, hj, hv]
      · change response c _ = response c _
        have add (a b : I → X) : response c (a + b) = response c a + response c b := by
          simp [response, smul_add, Finset.sum_add_distrib]
        rw [add, only_response, only_response, only_response, fix, smul_sub, add_sub_cancel])
    simpa [Pi.single_eq_of_ne diff] using eq
  · intro h x y he
    exact h (congrFun (show H ∘ x = H ∘ y from congrArg Prod.fst he) i)

private lemma finish_pivot {p : I} {c : I → R} (hp : IsUnit (c p)) {x y : I → X}
    (hz : response c x = response c y) (off : ∀ i, i ≠ p → x i = y i) : x = y := by
  have e : response c x - response c y = c p • x p - c p • y p := by
    unfold response
    rw [← Finset.sum_sub_distrib, Fintype.sum_eq_single p]
    intro j hj
    rw [off j hj, sub_self]
  have ep := hp.smul_left_cancel.mp (sub_eq_zero.mp (e.symm.trans (sub_eq_zero.mpr hz)))
  funext i
  by_cases h : i = p
  · exact h ▸ ep
  · exact off i h

/--
id: F0014
from: [I0039, F0003, F0005, F0013]
keywords: [post-challenge recovery, linear read, extra state capacity]

A new common linear read at every block after one response needs exactly
one alphabet L(ker H) per nonpivot block. Arbitrary encoders and decoders
are allowed. The unit pivot supplies the last missing value.
-/
theorem after_all_extra_iff [Module R Z] (H : X →ₗ[R] Y) (c : I → R)
    (p : I) (hp : IsUnit (c p)) (L : X →ₗ[R] Z) (A : Type*) :
    (∃ extra : (I → X) → A, FactorsThrough (fun x => L ∘ x)
      (fun x => (retained H c x, extra x))) ↔
    Nonempty (({i // i ≠ p} → range (L.domRestrict (ker H))) ↪ A) := by
  classical
  let M := L.domRestrict (ker H)
  constructor
  · rintro ⟨extra, h⟩
    have hpre : ∀ y : range M, ∃ v : ker H, L v.val = y.val := fun y => y.property
    choose pre hl using hpre
    let J := {i // i ≠ p}
    let raw (a : J → range M) (i : I) : X :=
      if hi : i ≠ p then (pre (a ⟨i, hi⟩)).val else 0
    let fix (a : J → range M) := (↑hp.unit⁻¹ : R) • response c (raw a)
    let src (a : J → range M) : I → X := raw a - Pi.single p (fix a)
    have zero (a : J → range M) : retained H c (src a) = (0, 0) := by
      have hr : H ∘ raw a = 0 := by
        funext i
        change H (raw a i) = 0
        unfold raw
        split
        · exact mem_ker.mp (pre _).property
        · exact map_zero _
      have hf : H (fix a) = 0 := by
        unfold fix
        rw [map_smul, map_response, hr]
        simp [response]
      have sub (v w : I → X) : response c (v - w) = response c v - response c w := by
        simp [response, smul_sub, Finset.sum_sub_distrib]
      unfold retained src
      rw [sub, only_response]
      apply Prod.ext
      · funext i
        exact (map_sub H _ _).trans (by
          change (H ∘ raw a) i - (H ∘ Pi.single p (fix a)) i = (0 : Y)
          rw [hr, only_zero hf]
          exact sub_self _)
      · change response c (raw a) - c p • fix a = 0
        unfold fix
        rw [smul_smul, hp.mul_val_inv, one_smul, sub_self]
    refine ⟨⟨fun a => extra (src a), ?_⟩⟩
    intro a b he
    have hab := @h (src a) (src b) (Prod.ext ((zero a).trans (zero b).symm) he)
    funext i
    apply Subtype.ext
    rw [← hl (a i), ← hl (b i)]
    simpa [src, raw, Pi.single_eq_of_ne i.property, i.property] using congrFun hab i.val
  · rintro ⟨enc⟩
    obtain ⟨store, hs⟩ := (extra_state_iff H L (range M)).mpr ⟨Embedding.refl _⟩
    refine ⟨fun x => enc (fun i => store (x i.val)), ?_⟩
    intro x y he
    have hx : H ∘ x = H ∘ y := congrArg (fun t => t.1.1) he
    have hz : response c x = response c y := congrArg (fun t => t.1.2) he
    have ha : (fun i : {i // i ≠ p} => store (x i.val)) = (fun i => store (y i.val)) :=
      enc.injective (congrArg Prod.snd he)
    apply finish_pivot hp
    · rw [← map_response, ← map_response, hz]
    · intro i hi
      exact hs (Prod.ext (congrFun hx i) (congrFun ha ⟨i, hi⟩))

end Akita.Fold
