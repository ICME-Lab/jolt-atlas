import Akita.Q4PackingBasis

/-! I0812. Supply a real setup tape from a uniform flat
prefix and an independent quotient per cell. Reject before
any Fiat–Shamir activity outside the admitted image. -/
namespace Akita.Q4Admission
open RoundTie
noncomputable section
set_option maxRecDepth 4096

def room (w : ℕ) := 2^w/P+1
def cells (w : ℕ) := P*room w
variable (w : ℕ)
def left (r : Fin (2^w)) : Fin P := ⟨r.val%P,Nat.mod_lt _ (by decide)⟩
def right (r : Fin (2^w)) : Fin (room w) :=
  ⟨r.val/P,Nat.lt_succ_of_le (Nat.div_le_div_right r.isLt.le)⟩
def word (a : Fin P) (b : Fin (room w)) := a.val+P*b.val

/--
id: F6716
from: [I0812, F6710, E05765]
keywords: [uniform prefix, division, pointwise simulation, raw word, public pages]

The original decoded coefficient and original bit string
are both recovered by this injection, including every carry.
-/
theorem recover (r : Fin (2^w)) : word w (left w r) (right w r)=r.val :=
  Nat.mod_add_div _ _

/--
id: F6717
from: [I0812, F6716]
keywords: [admitted word, simulation inverse, remainder, auxiliary randomness]

An in-bounds pair has a unique raw preimage.
-/
theorem inverse (a : Fin P) (b : Fin (room w)) (h : word w a b<2^w) :
    left w ⟨_,h⟩=a ∧ right w ⟨_,h⟩=b := by
  constructor <;> apply Fin.ext
  · simp only [left,word,Nat.add_mul_mod_self_left,Nat.mod_eq_of_lt a.isLt]
  simp only [right,word,Nat.add_mul_div_left _ _ (by decide : 0<P),
    Nat.div_eq_of_lt a.isLt,zero_add]

variable (n : ℕ) (Z : Type)
abbrev RealTape := (Fin n → Fin (2^w)) × Z
abbrev Trial := (Fin n → Fin P) × (Fin n → Fin (room w)) × Z

def link : RealTape w n Z ↪ Trial w n Z where
  toFun r := (left w ∘ r.1,right w ∘ r.1,r.2)
  inj' := by
    intro a b h
    have u := congrArg Prod.fst h
    have v := congrArg (fun x => x.2.1) h
    refine Prod.ext (funext fun i => Fin.ext ?_) (congrArg (fun x => x.2.2) h)
    rw [← recover w (a.1 i),← recover w (b.1 i)]
    exact congrArg₂ (word w) (congrFun u i) (congrFun v i)

def accept (s : Trial w n Z) := ∀ i, word w (s.1 i) (s.2.1 i)<2^w

/--
id: F6718
from: [I0812, F6716, F6717]
keywords: [full setup law, shared prefix, auxiliary tape, public oracle]

The admitted trials are exactly the image of all real tapes.
Other coins need no additional conditioning or independence
among themselves. Their joint law is kept in Z.
-/
theorem image (s : Trial w n Z) : accept w n Z s ↔ ∃ r, link w n Z r=s := by
  constructor
  · intro h
    refine ⟨(fun i => ⟨_,h i⟩,s.2.2),Prod.ext ?_ (Prod.ext ?_ rfl)⟩
    · exact funext fun i => (inverse w _ _ (h i)).1
    exact funext fun i => (inverse w _ _ (h i)).2
  rintro ⟨r,rfl⟩ i
  change word w (left w (r.1 i)) (right w (r.1 i))<_
  rw [recover]
  exact (r.1 i).isLt

/--
id: F6719
from: [I0812, F6718]
keywords: [admission denominator, uniform trial, full setup size, exact count]

The two counting measures differ by an explicit multiplicative
factor independent of all subsequent prover and verifier queries.
-/
theorem sizes [Fintype Z] :
    Fintype.card (RealTape w n Z)=(2^w)^n*Fintype.card Z ∧
    Fintype.card (Trial w n Z)=(cells w)^n*Fintype.card Z := by
  simp only [RealTape,Trial,Fintype.card_prod,Fintype.card_fun,Fintype.card_fin,
    cells,mul_pow,mul_assoc,and_self]

end
end Akita.Q4Admission
