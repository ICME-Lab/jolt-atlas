import Akita.ScoreLimit

/-! I0711. Orient a finite set with one self-complementary point. -/
namespace Akita.PairOrient
open ScoreWeights Finset
noncomputable section
variable {I T : Type*} [Fintype T]

def assign (z : T) (f : T → T) (p : I → T) : Channel I → T
  | none => z
  | some (i,false) => p i
  | some (i,true) => f (p i)

/--
id: F5244
from: [I0711, F2382, F5194, E05065]
keywords: [oriented pairs, finite involution, unique fixed point, half count]

With a single fixed point, orienting each pair by any injective
rank selects exactly half the remaining labels.
-/
theorem count (f : T → T) (z : T) (inv : Function.Involutive f)
    (fixed : ∀ t, f t=t ↔ t=z) (r : T → ℕ) (inj : Function.Injective r) :
    2*Fintype.card {t // r t<r (f t)}+1=Fintype.card T := by
  classical
  let b (t : T) := if r t<r (f t) then 1 else (0:ℕ)
  have one (t : T) : b t+b (f t)+(if t=z then 1 else 0)=1 := by
    have e : r (f t)=r t ↔ t=z := inj.eq_iff.trans (fixed t)
    unfold b
    rw [inv t,← e]
    split_ifs <;> omega
  have pop : (∑ t, b t)=Fintype.card {t // r t<r (f t)} := by
    unfold b
    rw [← sum_filter]
    simp [Fintype.card_subtype]
  have eq := sum_congr (s₁ := univ) rfl (fun t _ => one t)
  have swap : (∑ t, b (f t))=∑ t, b t := Equiv.sum_comp (inv.toPerm f) b
  rw [sum_add_distrib,sum_add_distrib,swap,pop] at eq
  simpa [two_mul] using eq

omit [Fintype T] in
/--
id: F5245
from: [I0711, F5193, F5194, E05065]
keywords: [paired addressing, injective ranking, oriented labels]

Rank orientation gives disjoint labels for both endpoints and the centre.
-/
theorem unique (f : T → T) (z : T) (inv : Function.Involutive f)
    (fz : f z=z) (r : T → ℕ) (p : I → T) (inj : Function.Injective p)
    (lt : ∀ i, r (p i)<r (f (p i))) : Function.Injective (assign z f p) := by
  have left (i : I) : z≠p i := by
    intro e
    have l := lt i
    rw [← e,fz] at l
    exact (lt_irrefl _ l)
  have right (i : I) : z≠f (p i) := by
    intro e
    apply left i
    exact inv.injective (fz.trans e)
  have cross (i j : I) : p i≠f (p j) := by
    intro e
    have l := lt i
    rw [e,inv] at l
    exact (lt_asymm (lt j) l)
  rintro (_|⟨i,_|_⟩) (_|⟨j,_|_⟩) eq <;>
    simp only [assign,Option.some.injEq,Prod.mk.injEq] at eq ⊢
  all_goals first
    | rfl
    | exact (left _ eq).elim
    | exact (right _ eq).elim
    | exact (left _ eq.symm).elim
    | exact (right _ eq.symm).elim
    | exact (cross _ _ eq).elim
    | exact (cross _ _ eq.symm).elim
    | exact ⟨inj eq,by trivial⟩
    | exact ⟨inj (inv.injective eq),by trivial⟩

/--
id: F5246
from: [I0711, F5194, F5244, F5245, E05065]
keywords: [involution embedding, paired labels, sharp capacity]

Every row type fitting the population can be labelled without
separate padding for the central value.
-/
theorem fits (I : Type*) [Fintype I] (f : T → T) (z : T) (inv : Function.Involutive f)
    (fixed : ∀ t, f t=t ↔ t=z) (room : 2*Fintype.card I+1≤Fintype.card T) :
    ∃ p : I → T, Function.Injective (assign z f p) := by
  let r (t : T) := (Fintype.equivFin T t).val
  have e := count f z inv fixed r (Fin.val_injective.comp (Fintype.equivFin T).injective)
  have bd : Fintype.card I≤Fintype.card {t // r t<r (f t)} := by omega
  obtain ⟨a⟩ := Function.Embedding.nonempty_of_card_le bd
  exact ⟨_,unique f z inv ((fixed z).mpr rfl) r (fun i => (a i).val)
    (Subtype.val_injective.comp a.injective) (fun i => (a i).property)⟩

end
end Akita.PairOrient
