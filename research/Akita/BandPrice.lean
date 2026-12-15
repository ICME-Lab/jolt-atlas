import Akita.SplitGaps

/-! I0339. Ideal prices for splitting independent gaps between a
bounded early word and one shared late alphabet. -/
namespace Akita.BandPrice
open Function
variable {B b c N a H cap : ℕ}

def high (B b : ℕ) := (B-1)/2^b+1

def price (B c N b : ℕ) := N*b+c*high B b
def saving (B c b : ℕ) := c*(high B b/2)

/--
id: F2375
from: [I0339, F2353, E02589]
keywords: [high alphabet, dyadic split, ceiling, padded interval]

The minimum high alphabet covers a possibly partial last interval.
-/
theorem capacity (pos : 0<B) :
    high B b ≤ H ↔ B ≤ H*2^b := by
  unfold high
  rw [Nat.succ_le_iff, Nat.div_lt_iff_lt_mul (by positivity)]
  omega

/--
id: F2376
from: [I0339, F2204, F2375, E02589]
keywords: [joint decoder, fixed word, independent gaps, cardinality lower bound]

Even a joint encoding of the entire tuple must have this many
high symbols if all input patterns have to be recoverable.
-/
theorem bound (pos : 0<B) (many : a≠0)
    (enc : (Fin a → Fin B) → Fin (2^(b*a)) × (Fin a → Fin H))
    (inj : Injective enc) : high B b ≤ H := by
  have k := Fintype.card_le_of_injective _ inj
  simp only [Fintype.card_prod,Fintype.card_fun,Fintype.card_fin,pow_mul,← mul_pow] at k
  rw [capacity pos,mul_comm]
  exact (Nat.pow_le_pow_iff_left many).mp k

/--
id: F2377
from: [I0339, F2353, F2375, E02589]
keywords: [joint encoding, low residues, sharp bound, exact decoder]

Pack the low vector bijectively in the early word. The usual
division gives a recovery rule even when the last band is partial.
-/
theorem attain (pos : 0<B) (ok : high B b ≤ H) (a : ℕ) :
    ∃ enc : (Fin a → Fin B) → Fin (2^(b*a)) × (Fin a → Fin H), Injective enc := by
  let e : (Fin a → Fin (2^b)) ≃ Fin (2^(b*a)) :=
    Fintype.equivFinOfCardEq (by rw [Fintype.card_fun,Fintype.card_fin,Fintype.card_fin,pow_mul])
  have p : 0 < 2^b := by positivity
  have domain (x : Fin B) : x.val < H*2^b := lt_of_lt_of_le x.isLt ((capacity pos).mp ok)
  let low (x : Fin B) : Fin (2^b) := ⟨x.val%2^b,Nat.mod_lt _ p⟩
  let top (x : Fin B) : Fin H := ⟨x.val/2^b,(Nat.div_lt_iff_lt_mul p).mpr (domain x)⟩
  refine ⟨fun v => (e (low ∘ v), top ∘ v), ?_⟩
  intro u v h
  have l := e.injective (congrArg Prod.fst h)
  have t := congrArg Prod.snd h
  funext i
  apply Fin.ext
  have l' : (u i).val%2^b=(v i).val%2^b := congrArg Fin.val (congrFun l i)
  have t' : (u i).val/2^b=(v i).val/2^b := congrArg Fin.val (congrFun t i)
  exact ((SplitGaps.split p (u i).val (H:=H)).2.2.1).symm.trans
    (by rw [l',t']; exact (SplitGaps.split p (v i).val (H:=H)).2.2.1)

/--
id: F2378
from: [I0339, E02589]
keywords: [marginal savings, halving, dyadic split, value bits]

The next early bit removes exactly half the alphabet rounded down.
-/
theorem step (B c N b : ℕ) :
    high B (b+1) + high B b/2 = high B b ∧
      price B c N (b+1) + saving B c b = price B c N b + N := by
  have h : high B (b+1) + high B b/2 = high B b := by
    unfold high
    rw [pow_succ,← Nat.div_div_eq_div_mul]
    omega
  refine ⟨h,?_⟩
  unfold price saving
  rw [add_assoc,← mul_add,h,mul_add,mul_one]
  omega

/--
id: F2379
from: [I0339, F2378, E02589]
keywords: [discrete convexity, diminishing savings, table price]

The marginal saving is antitone in the number of low bits.
-/
theorem smaller (B c : ℕ) : Antitone (saving B c) := by
  apply antitone_nat_of_succ_le
  intro i
  apply Nat.mul_le_mul_left
  apply Nat.div_le_div_right
  exact Nat.le.intro (step B c 0 i).1

def localMin (B c N cap b : ℕ) : Prop :=
  b ≤ cap ∧ (b=0 ∨ N ≤ saving B c (b-1)) ∧ (b=cap ∨ saving B c b ≤ N)

instance : Decidable (localMin B c N cap b) := by unfold localMin; infer_instance

/--
id: F2380
from: [I0339, F2378, F2379, E02589]
keywords: [global minimum, marginal test, lookup price, shared table]

Two adjacent comparisons characterize every optimum over a
consecutive set of splits starting at zero, including all ties.
-/
theorem optimum (inRange : b ≤ cap) :
    localMin B c N cap b ↔ ∀ j, j ≤ cap → price B c N b ≤ price B c N j := by
  constructor
  · rintro ⟨_,left,right⟩ j hj
    rcases le_total b j with l|l
    · induction j, l using Nat.le_induction with
      | base => exact le_rfl
      | succ i hi ih =>
        have u := smaller B c hi
        have v := (step B c N i).2
        have t := ih (by omega)
        omega
    · clear hj
      induction l using Nat.decreasingInduction with
      | self => exact le_rfl
      | of_succ i hi ih =>
        have u := smaller B c (show i ≤ b-1 by omega)
        have v := (step B c N i).2
        omega
  · intro h
    refine ⟨inRange,?_,?_⟩
    · by_cases z : b=0
      · exact Or.inl z
      have u := h (b-1) (by omega)
      have v := (step B c N (b-1)).2
      rw [Nat.sub_add_cancel (by omega)] at v
      omega
    · by_cases z : b=cap
      · exact Or.inl z
      have u := h (b+1) (by omega)
      have v := (step B c N b).2
      omega

/--
id: F2381
from: [I0339, E02580, E02589]
keywords: [clipped window, Q10, shared histogram, request count, ideal bits]

The ideal optimum changes with both population and coverage.
The larger populations multiply only the number of occurrences.
-/
theorem examples :
    localMin 819584 128 20992000 7 2 ∧
    localMin 819584 128 41984000 7 1 ∧
    localMin 819584 128 503808000 7 0 ∧
    localMin 1072693505 128 503808000 7 7 ∧
    localMin 761179292 128 235110400 20 8 ∧
    localMin 761179292 128 5642649600 20 4 ∧
    localMin 8560336707 128 235110400 20 12 := by
  decide +kernel

end Akita.BandPrice
