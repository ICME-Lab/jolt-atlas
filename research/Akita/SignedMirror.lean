import Akita.PairOrient

/-! I0711. Select balanced words, dropping one coordinate without
any collision between the ends of a pair or the centre. -/
namespace Akita.SignedMirror
open SignedCount Finset PairOrient ScoreWeights
variable {d : ℕ}

def turn (k : Fin 3) : Fin 3 := ⟨2-k.val, by omega⟩
def reverseWord (w : Word d) : Word d := fun i => turn (w i)
def middle (d : ℕ) : Word d := fun _ => 1
def weight (w : Word d) : ℕ := ∑ i, (w i).val

/--
id: F5247
from: [I0711, F5226, E05065]
keywords: [balanced word, ternary reflection, signed offset]

Complement negates the signed sum.
-/
theorem reflect (w : Word d) : balance (reverseWord w)= -balance w := by
  have e (i : Fin d) : ((reverseWord w i).val:ℤ)=2-(w i).val := by
    change ((2-(w i).val:ℕ):ℤ)=_
    omega
  simp only [balance,e,sum_sub_distrib,sum_const,card_univ,Fintype.card_fin,
    nsmul_eq_mul]
  ring

def flip (w : Code d) : Code d :=
  ⟨reverseWord w.val,by rw [reflect,w.property,neg_zero]⟩

def origin (d : ℕ) : Code d :=
  ⟨middle d,by simp [balance,middle]⟩

/--
id: F5248
from: [I0711, F5244, F5247, E05065]
keywords: [complement involution, unique centre, balanced code]

The only fixed point on the balanced words is the all-one word.
-/
theorem mirror (d : ℕ) :
    Function.Involutive (@flip d) ∧ ∀ w : Code d, flip w=w ↔ w=origin d := by
  have both (k : Fin 3) : turn (turn k)=k := by fin_cases k <;> rfl
  have fix (k : Fin 3) : turn k=k ↔ k=1 := by fin_cases k <;> decide
  constructor
  · intro w
    exact Subtype.ext (funext fun i => both (w.val i))
  · intro w
    constructor
    · intro e
      exact Subtype.ext (funext fun i => (fix _).mp (congrFun (congrArg Subtype.val e) i))
    · rintro rfl
      rfl

def trim (w : Code d) : Word (d-1) := fun i => w.val ⟨i.val+1, by omega⟩

/--
id: F5249
from: [I0711, F5226, E05052, E05065]
keywords: [degree budget, first symbol, dehomogenization, fixed total]

One coordinate is recoverable and removing it can only lower the weight.
-/
theorem omitFirst (d : ℕ) :
    Function.Injective (@trim d) ∧ ∀ w : Code d, weight (trim w)≤d := by
  have total (n : ℕ) (w : Code n) : weight w.val=n := by
    have e := sub_eq_zero.mp w.property
    unfold weight
    exact_mod_cast e
  cases d with
  | zero =>
    constructor
    · exact fun _ _ _ => Subtype.ext (funext fun i => Fin.elim0 i)
    · intro w
      simp [weight]
  | succ n =>
    have add (w : Code (n+1)) : (w.val 0).val+weight (trim w)=n+1 := by
      have e := total _ w
      unfold weight at e
      rw [Fin.sum_univ_succ] at e
      exact e
    constructor
    · intro w v eq
      refine Subtype.ext (funext fun i => ?_)
      cases i using Fin.cases with
      | zero =>
        have a := add w
        have b := add v
        rw [eq] at a
        exact Fin.ext (Nat.add_right_cancel (a.trans b.symm))
      | succ i => exact congrFun eq i
    · intro w
      have := add w
      omega

/--
id: F5250
from: [I0711, F5226, F5246, F5248, F5249, E05065]
keywords: [paired ternary labels, dehomogenization, exact population, sharp degree]

Whenever the count permits, there are labels in D−1 variables whose
two ends and centre are all distinct and have weight at most D.
-/
theorem labels (I : Type*) [Fintype I] (d : ℕ) (room : 2*Fintype.card I+1≤ways d 0) :
    ∃ p : I → Word (d-1), Function.Injective (assign (middle (d-1)) reverseWord p) ∧
      ∀ t, weight (assign (middle (d-1)) reverseWord p t)≤d := by
  rw [← population] at room
  obtain ⟨a,ha⟩ := fits I flip (origin d) (mirror d).1 (mirror d).2 room
  have e : assign (middle (d-1)) reverseWord (trim ∘ a)=
      trim ∘ assign (origin d) flip a := by
    funext t
    rcases t with _|⟨i,_|_⟩ <;> rfl
  refine ⟨trim ∘ a,?_⟩
  rw [e]
  exact ⟨(omitFirst d).1.comp ha,fun t => (omitFirst d).2 _⟩

end Akita.SignedMirror
