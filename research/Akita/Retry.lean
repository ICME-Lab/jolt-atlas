import Akita.Fold

/-! Uniform lists of full challenge tuples. Selection may inspect every
entry, but access to the original source has to go through retained state. -/

namespace Akita.Fold
open Function Fintype
variable {R X I J C : Type*} [Ring R] [AddCommGroup X] [Module R X]
  [Fintype I] [DecidableEq I] [Fintype J] [DecidableEq J] [Fintype C]

/--
id: F0043
from: [I0040, F0010]
keywords: [retry, response recovery, adaptive selection]

A selector can adapt to the list. Remembering its chosen index in
the counting injection costs a factor equal to the number of attempts.
-/
theorem retry_count (a : C → R) (units : ∀ u v, u ≠ v → IsUnit (a u - a v))
    {x y : I → X} (ne : x ≠ y) (pick : (J → I → C) → J)
    (good : Finset (J → I → C)) (eq : ∀ t ∈ good,
      response (a ∘ t (pick t)) x = response (a ∘ t (pick t)) y) :
    good.card * card C ≤ card J * card (J → I → C) := by
  obtain ⟨i,hi⟩ := Function.ne_iff.mp ne
  let pack : (↥good × C) → J × (J → I → C) := fun p =>
    let j := pick p.1.val
    (j, update p.1.val j (update (p.1.val j) i p.2))
  have inj : Injective pack := by
    rintro ⟨⟨t,ht⟩,u⟩ ⟨⟨s,hs⟩,v⟩ h
    have ej : pick t = pick s := congrArg Prod.fst h
    have e : update t (pick t) (update (t (pick t)) i u) =
        update s (pick s) (update (s (pick s)) i v) := congrArg Prod.snd h
    rw [← ej] at e
    have inner : update (t (pick t)) i u = update (s (pick t)) i v := by
      simpa only [update_self] using congrFun e (pick t)
    have off (k) (hk : k ≠ i) : t (pick t) k = s (pick t) k := by
      simpa [update_of_ne hk] using congrFun inner k
    have same : t (pick t) i = s (pick t) i := by
      by_contra diff
      have es := eq s hs
      rw [← ej] at es
      exact hi (fork_eq (c := a ∘ t (pick t)) (d := a ∘ s (pick t))
        (fun k hk => congrArg a (off k hk)) (units _ _ diff) (eq t ht) es)
    have ts : t = s := by
      funext j
      by_cases hj : j = pick t
      · subst j
        exact funext fun k => if hk : k = i then hk ▸ same else off k hk
      · simpa [update_of_ne hj] using congrFun e j
    exact Prod.ext (Subtype.ext ts) (by simpa using congrFun inner i)
  simpa only [card_prod, card_coe] using card_le_of_injective pack inj

/--
id: F0044
from: [I0040, F0011, F0043]
keywords: [retry, response recovery, success probability]

If every source can be answered correctly with probability strictly
above (1 + attempts/q)/2, retained state determines the represented source.
Failure includes running out of attempts or returning an incorrect answer.
-/
theorem retry_recovery {T A : Type*} (keep : T → A) (source : T → I → X)
    (a : C → R) (units : ∀ u v, u ≠ v → IsUnit (a u - a v))
    (pick : A → (J → I → C) → J) (decode : A → (J → I → C) → X)
    (ok : T → Finset (J → I → C)) (correct : ∀ x, ∀ t ∈ ok x,
      decode (keep x) t = response (a ∘ t (pick (keep x) t)) (source x))
    (many : ∀ x, card (J → I → C) * (card C + card J) < (ok x).card * card C * 2) :
    FactorsThrough source keep := by
  classical
  intro x y he
  by_contra ne
  have bound := retry_count a units ne (pick (keep x)) (ok x ∩ ok y) (by
    intro t ht
    obtain ⟨hx,hy⟩ := Finset.mem_inter.mp ht
    rw [← correct x t hx, he, correct y t hy])
  have total := congrArg (fun n => n * card C) (Finset.card_union_add_card_inter (ok x) (ok y))
  have union := Nat.mul_le_mul_right (card C) (Finset.card_le_univ (ok x ∪ ok y))
  have mx := many x
  have my := many y
  rw [Nat.mul_comm (card J)] at bound
  simp only [Nat.add_mul, Nat.mul_add] at total mx my
  omega

end Akita.Fold
