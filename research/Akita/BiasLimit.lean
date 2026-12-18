import Akita.BiasRecomposition

/-! I0679. A top weight place whose independently safe digit
biases cannot disappear at the base-field output. -/
namespace Akita.BiasLimit
open Finset BiasWindow BiasRecomposition

def partialRead (b : ℕ → ℤ) (n : ℕ) := ∑ i ∈ range n, (24:ℤ)^i * b i
def lo (n : ℕ) : ℤ := 24^n - 576 - 23*819200
def hi (n : ℕ) : ℤ := 9*(24^n - 576) + 23*819175
def p : ℤ := 2^64-59
def window (n : ℕ) (x : ℤ) := lo n ≤ 23*x ∧ 23*x ≤ hi n
def cut (k : ℤ) (n : ℕ) := window n ((p*k) % 24^n)

/--
id: F4678
from: [I0679, F4668, E04785, E04786]
keywords: [truncated digit bounds, high place, asymmetric endpoints, bias interval]

Two unrestricted signed words followed by digits from one to
nine give explicit lower and upper bounds on every prefix.
-/
theorem bounds (b : ℕ → ℤ) (low : ∀ i, i < 2 → -32768 ≤ b i ∧ b i ≤ 32767)
    (high : ∀ i, 2 ≤ i → i < 16 → 1 ≤ b i ∧ b i ≤ 9)
    (n : ℕ) (h : 2 ≤ n) (hn : n ≤ 16) : window n (partialRead b n) := by
  induction n, h using Nat.le_induction with
  | base =>
    norm_num [window,lo,hi,partialRead,sum_range_succ]
    have x := low 0 (by decide)
    have y := low 1 (by decide)
    omega
  | succ n le ih =>
    obtain ⟨l,r⟩ := ih (by omega)
    obtain ⟨a,c⟩ := high n le hn
    have nn : (0:ℤ) ≤ 24^n := by positivity
    have u := mul_le_mul_of_nonneg_left a nn
    have v := mul_le_mul_of_nonneg_left c nn
    unfold window
    unfold lo hi partialRead at *
    rw [sum_range_succ,pow_succ]
    constructor <;> linarith

/--
id: F4679
from: [I0679, F4678, E04786]
keywords: [truncation, base-24 prefix, recomposition, nonnegative representative]

A prefix in its canonical interval is forced by the full read.
-/
theorem forced (b : ℕ → ℤ) (n m : ℕ) (h : n ≤ m)
    (nn : 0 ≤ lo n) (lt : hi n < 23 * 24^n) (a : window n (partialRead b n)) :
    window n (partialRead b m % 24^n) := by
  have dvd : (24:ℤ)^n ∣ partialRead b m - partialRead b n := by
    induction m, h using Nat.le_induction with
    | base => simp
    | succ m le ih =>
      have d := dvd_mul_of_dvd_left (pow_dvd_pow (24:ℤ) le) (b m)
      have eq : partialRead b (m+1) = partialRead b m + 24^m*b m := sum_range_succ _ _
      rw [eq,add_sub_right_comm]
      exact dvd_add ih d
  have eq : partialRead b m % 24^n = partialRead b n % 24^n :=
    Int.ModEq.symm (Int.modEq_iff_dvd.mpr dvd)
  have r := a.1
  have s := a.2
  rw [eq,Int.emod_eq_of_lt (by omega) (by omega)]
  exact a

set_option maxHeartbeats 1000000 in
/--
id: F4680
from: [I0679, F4678, F4679, E04785, E04786]
keywords: [finite arithmetic check, four prefix cuts, signed word counterexample, independent digits]

The four prefix tests have no common survivor among the possible
multiples. This finite proof uses kernel reduction.
-/
theorem exclude : ∀ k : Fin 258, 29 ≤ k.val →
    ¬(cut k.val 6 ∧ cut k.val 8 ∧ cut k.val 10 ∧ cut k.val 15) := by
  unfold cut window lo hi p
  decide +kernel

/--
id: F4681
from: [I0679, F4678, F4679, F4680, E04786]
keywords: [no common bias, sixteen positions, radix 24, necessary prefix conditions]

Even unrestricted low words cannot restore zero recomposition
with the higher fourteen corrections between one and nine.
-/
theorem impossible (b : ℕ → ℤ) (low : ∀ i, i < 2 → -32768 ≤ b i ∧ b i ≤ 32767)
    (high : ∀ i, 2 ≤ i → i < 16 → 1 ≤ b i ∧ b i ≤ 9) :
    ¬ p ∣ partialRead b 16 := by
  rintro ⟨k,eq⟩
  have h := bounds b low high 16 (by decide) le_rfl
  rw [eq] at h
  norm_num [window,lo,hi,p] at h
  have kl : 29 ≤ k := by omega
  have ku : k < 258 := by omega
  have cuts (n : ℕ) (nl : 2 ≤ n) (nu : n ≤ 16)
      (nn : 0 ≤ lo n) (lt : hi n < 23 * 24^n) : cut k n := by
    have a := forced b n 16 nu nn lt (bounds b low high n nl nu)
    rwa [eq] at a
  have no := exclude ⟨k.toNat,by omega⟩ (by simp; omega)
  simp only [Int.toNat_of_nonneg (show 0 ≤ k by omega)] at no
  apply no
  refine ⟨cuts 6 ?_ ?_ ?_ ?_,cuts 8 ?_ ?_ ?_ ?_,cuts 10 ?_ ?_ ?_ ?_,cuts 15 ?_ ?_ ?_ ?_⟩
  all_goals norm_num [lo,hi]

def weights (h : Fin 16) (i : Fin 2) : ℤ :=
  if h.val < 2 then 0 else if i.val = 0 then 1430 else -1419

/--
id: F4682
from: [I0679, F4668, F4669, F4677, F4681, E04784, E04785]
keywords: [tight universal budget, signed weight mass 2849, zero correction, high weight place]

The mass 2848 guarantee cannot be raised by one under fixed place
weights, independent digit inputs and a static zero-decoding bias.
The example uses only two signed weights in the top place.
-/
theorem lastUnit :
    (∀ h, ∑ i, |weights h i| ≤ 2849) ∧
    ¬∃ b : Fin 16 → ℤ, (∀ h, fits 12 (-32768) 32767 (weights h) (b h)) ∧
      p ∣ read 24 b := by
  constructor
  · intro h
    by_cases small : h.val < 2 <;> norm_num [weights,small,Fin.sum_univ_two]
  · rintro ⟨b,safe,eq⟩
    let a (i : ℕ) := if h : i < 16 then b ⟨i,h⟩ else 0
    have re : partialRead a 16 = read 24 b := by
      unfold partialRead BiasRecomposition.read
      rw [← Fin.sum_univ_eq_sum_range]
      simp [a]
    rw [← re] at eq
    refine impossible a (fun i hi => ?_) (fun i hl hu => ?_) eq
    · have g : i < 16 := by omega
      have v := (interval _ _ _ _ _ (by decide)).mp (safe ⟨i,g⟩)
      norm_num [start,span,weights,hi,Fin.sum_univ_two,BiasWindow.low] at v
      simpa [a,g] using v
    · have v := (interval _ _ _ _ _ (by decide)).mp (safe ⟨i,hu⟩)
      norm_num [start,span,weights,not_lt.mpr hl,Fin.sum_univ_two,BiasWindow.low] at v
      simp only [a,dif_pos hu]
      omega

end Akita.BiasLimit
