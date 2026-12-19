import Akita.Q4RawWord

/-! I0816. Count the joint law of any finite prefix of an
XOF and all field symbols actually used. -/
namespace Akita.Q4Squeeze
open Q4RawWord RoundTie
noncomputable section
set_option exponentiation.threshold 256
variable {A R : Type} {n m : ℕ}

abbrev Tapes (A R : Type) (n m : ℕ) :=
  List.Vector (A ⊕ R) n × List.Vector A m

def swap (s : Tapes A R n m) : Tapes A R n m :=
  let z := mix s.1.val s.2.val
  let e := shape s.1.val s.2.val
  (⟨z.1,e.1.trans s.1.property⟩,⟨z.2,e.2.1.trans s.2.property⟩)

/--
id: F6824
from: [I0816, F6820, F6821]
keywords: [uniform finite raw words, product permutation, rejection sampling]

The exchange permutes the full finite sample space for
arbitrary lengths of both strings.
-/
theorem undo (s : Tapes A R n m) : swap (swap s)=s := by
  have e := twice s.1.val s.2.val
  exact Prod.ext (Subtype.ext (congrArg Prod.fst e)) (Subtype.ext (congrArg Prod.snd e))

def exchange : Equiv.Perm (Tapes A R n m) := ⟨swap,swap,undo,undo⟩

/--
id: F6825
from: [I0816, F6821, F6822, F6823, F6824]
keywords: [joint law, adaptive observation, discarded words, complete verifier answer]

On the left the verifier finishes from independent symbols
after the observed raw prefix. On the right a complete
uniform response supplies the raw tape by the online exchange.
The same test may use both inputs jointly.
-/
theorem law [Fintype A] [Fintype R] (n m : ℕ) (f : Raw A R → List A → ℝ) :
    (∑ s : Tapes A R n m, f s.1.val (finish s.1.val s.2.val)) =
    ∑ s : Tapes A R n m, f (mix s.1.val s.2.val).1 s.2.val := by
  rw [← Equiv.sum_comp (exchange (A:=A) (R:=R) (n:=n) (m:=m))
    (fun s => f s.1.val (finish s.1.val s.2.val))]
  apply Finset.sum_congr rfl
  intro s _
  change f (mix s.1.val s.2.val).1
    (finish (mix s.1.val s.2.val).1 (mix s.1.val s.2.val).2)=_
  rw [result]

def word : (Fin P ⊕ Fin 59) ≃ Fin (2^64) := finSumFinEquiv.trans (finCongr (by decide))

/--
id: F6826
from: [I0816, F6716, F6825]
keywords: [word alphabet, accept interval, 64 bits, discarded suffix]

The first summand encodes the actual digit. The remaining
59 words retain their original exact values.
-/
theorem split : (∀ a : Fin P, (word (.inl a)).val=a.val ∧ (word (.inl a)).val<P) ∧
    ∀ r : Fin 59, (word (.inr r)).val=P+r.val ∧ P≤(word (.inr r)).val := by
  constructor
  · intro a
    exact ⟨rfl,a.isLt⟩
  intro r
  exact ⟨rfl,Nat.le_add_right _ _⟩

/--
id: F6827
from: [I0816, F6826]
keywords: [geometric waiting, exact field digit, expected raw words]

For fresh words, summing the disjoint events for the next
particular accepted digit gives 1/P. Summing the waiting
time tails gives the mean number of word reads.
-/
theorem wait :
    HasSum (fun n : ℕ => (59/(2:ℝ)^64)^n * (1/2^64)) (1/(P:ℝ)) ∧
    HasSum (fun n : ℕ => (59/(2:ℝ)^64)^n) ((2:ℝ)^64/P) := by
  have t := hasSum_geometric_of_lt_one (r:=59/(2:ℝ)^64) (by norm_num) (by norm_num)
  constructor
  · convert t.mul_right (1/(2:ℝ)^64) using 1
    norm_num [P]
  convert t using 1
  norm_num [P]

end
end Akita.Q4Squeeze
