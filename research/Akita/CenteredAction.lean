import Akita.BiasCapacity
import Akita.DigitAxis

/-! I0680. The static correction serves all centered field inputs
on a sixteen-place convolution at a signed digit budget of 2849. -/
namespace Akita.CenteredAction
open Finset BiasCapacity BiasTemplates

def legal (u : Fin 14 → ℤ) :=
  (∀ i, -12 ≤ u i ∧ u i ≤ 11) ∧ -11 ≤ u (Fin.last 13)

def debit (w : ℤ) := 11*|w| + max w 0

/--
id: F4699
from: [I0680, F2734, F4691, E04788]
keywords: [centered field, radix 24, most significant digit, canonical input]

Every centered representative has fourteen digits with a top
digit between −11 and 11.
-/
theorem centered (x : ℤ) (h : |x| ≤ (2^64-60)/2) :
    ∃ u, legal u ∧ BiasRecomposition.read 24 u = x := by
  obtain ⟨u,hu,eq⟩ := (MassAxes.centered x h).1
  refine ⟨u,⟨fun i => by have := hu i; omega,?_⟩,eq⟩
  have low : (∑ i : Fin 13, (24:ℤ)^i.val*u i.castSucc) ≤
      ∑ i : Fin 13, (24:ℤ)^i.val*11 :=
    sum_le_sum fun i _ => mul_le_mul_of_nonneg_left
      (by have := hu i.castSucc; omega) (by positivity)
  rw [BiasBlocks.repeated] at low
  rw [Fin.sum_univ_castSucc] at eq
  simp only [Fin.val_castSucc,Fin.val_last] at eq
  rw [abs_le] at h
  norm_num [MassAxes.span] at low eq h
  omega

/--
id: F4700
from: [I0680, F4668, F4696, E04795]
keywords: [coefficient sign, endpoint charge, active public digit, single product]

The signed interval of one product is controlled by two charges
which become equal at the last public digit.
-/
theorem active (j : Fin 3) (k : Fin 14) (w : ℤ) (u : Fin 14 → ℤ) (hu : legal u) :
    -charge j.val (j.val+k.val) |w| (debit w) ≤ w*u k ∧
      w*u k ≤ charge j.val (j.val+k.val) |w| (23*|w|-debit w) := by
  have h := hu.1 k
  by_cases last : k.val = 13
  · have e : k = Fin.last 13 := Fin.ext last
    have z : |u k| ≤ 11 := abs_le.mpr ⟨e.symm ▸ hu.2,h.2⟩
    have b := mul_le_mul_of_nonneg_left z (abs_nonneg w)
    rw [← abs_mul,mul_comm |w| 11] at b
    simpa [charge,last] using abs_le.mp b
  · have before : k.val < 13 := by omega
    have hi : j.val+k.val < j.val+13 := by omega
    simp only [charge,Nat.le_add_right,hi,and_self,if_true,debit]
    rcases le_total 0 w with pos|neg
    · rw [abs_of_nonneg pos,max_eq_left pos]
      constructor <;> linarith [mul_le_mul_of_nonneg_left h.1 pos,
        mul_le_mul_of_nonneg_left h.2 pos]
    · rw [abs_of_nonpos neg,max_eq_right neg]
      constructor <;> linarith [mul_le_mul_of_nonpos_left h.1 neg,
        mul_le_mul_of_nonpos_left h.2 neg]

/--
id: F4701
from: [I0680, F2154, F4700, E04795]
keywords: [zero padding, convolution degree, digit window, signed product]

At each output place and fixed weight digit, at most one public
digit contributes. Out-of-range indices give zero.
-/
theorem entry (j : Fin 3) (h : ℕ) (w : ℤ) (u : Fin 14 → ℤ) (hu : legal u) :
    let y := ∑ k : Fin 14, if j.val+k.val=h then w*u k else 0
    (-charge j.val h |w| (debit w)) ≤ y ∧
      y ≤ charge j.val h |w| (23*|w|-debit w) := by
  dsimp only
  by_cases hit : ∃ k : Fin 14, j.val+k.val=h
  · obtain ⟨k,rfl⟩ := hit
    rw [sum_eq_single k]
    · rw [if_pos rfl]
      exact active j k w u hu
    · intro i _ ne
      exact if_neg fun e => ne (Fin.ext (Nat.add_left_cancel e))
    · simp
  · push Not at hit
    have gap : h < j.val ∨ j.val+13 < h := by
      by_contra! no
      exact hit ⟨h-j.val,by omega⟩ (by simp; omega)
    simp only [if_neg (hit _),sum_const_zero,charge]
    split_ifs <;> omega

variable {I : Type*} [Fintype I]

def masses (w : I → Fin 3 → ℤ) (j : Fin 3) := ∑ i, |w i j|
def reserves (w : I → Fin 3 → ℤ) (j : Fin 3) := ∑ i, debit (w i j)

def response (w : I → Fin 3 → ℤ) (u : I → Fin 14 → ℤ) (h : Fin 16) :=
  DigitAxis.diag w u h.val

/--
id: F4702
from: [I0680, F4696, F4698, F4701, E04795]
keywords: [diagonal bound, signed word, aggregation, simultaneous digit admission]

A static bias in the certified intervals makes every actual
coefficient of the convolution fit signed i16.
-/
theorem admitted (w : I → Fin 3 → ℤ) (u : I → Fin 14 → ℤ)
    (hu : ∀ i, legal (u i)) (h : Fin 16) (b : ℤ)
    (ok : within (lower (masses w) (reserves w)) (upper (masses w) (reserves w)) h.val b) :
    -32768 ≤ response w u h+b ∧ response w u h+b ≤ 32767 := by
  let f (j : Fin 3) (i : I) := ∑ k : Fin 14, if j.val+k.val=h.val then w i j*u i k else 0
  have re : response w u h = ∑ j, ∑ i, f j i := sum_comm
  have sumC (j : Fin 3) (v : I → ℤ) :
      charge j.val h.val (masses w j) (∑ i, v i) =
        ∑ i, charge j.val h.val |w i j| (v i) := by
    unfold charge masses
    split_ifs <;> simp [mul_sum]
  have low : -total (masses w) (reserves w) h.val ≤ response w u h := by
    unfold total reserves
    rw [re,← sum_neg_distrib]
    refine sum_le_sum fun j _ => ?_
    rw [sumC,← sum_neg_distrib]
    exact sum_le_sum fun i _ => (entry _ _ _ _ (hu i)).1
  have high : response w u h ≤
      total (masses w) (fun j => 23*masses w j - reserves w j) h.val := by
    unfold total
    rw [re]
    refine sum_le_sum fun j _ => ?_
    dsimp only
    rw [show 23*masses w j - reserves w j =
        ∑ i, (23*|w i j| - debit (w i j)) by simp [masses,reserves,mul_sum,sum_sub_distrib],
      sumC]
    exact sum_le_sum fun i _ => (entry _ _ _ _ (hu i)).2
  unfold within lower upper at ok
  omega

/--
id: F4703
from: [I0306, I0408, I0410, I0679, I0680, F2156, F4676, F4698, F4699, F4702, E04795]
keywords: [Akita, registered action, signed 16-bit, mass 2849, exact field output, centered multiplier]

One correction vector fixed before all input choices admits every
centered public vector. The digit read is the exact unshifted dot
product in the output field.
-/
theorem action (w : I → Fin 3 → ℤ) (cost : ∑ j, masses w j ≤ 2849) :
    ∃ b : Fin 16 → ℤ, ∀ x : I → ℤ, (∀ i, |x i| ≤ (2^64-60)/2) →
      ∃ u : I → Fin 14 → ℤ, (∀ i, legal (u i) ∧ BiasRecomposition.read 24 (u i) = x i) ∧
        (∀ h, -32768 ≤ response w u h+b h ∧ response w u h+b h ≤ 32767) ∧
        BiasRecomposition.read 24 (response w u+b) % prime =
          (∑ i, BiasRecomposition.read 24 (w i)*x i) % prime := by
  have ok (j : Fin 3) : 11*masses w j ≤ reserves w j ∧ reserves w j ≤ 12*masses w j := by
    unfold masses reserves
    rw [mul_sum,mul_sum]
    constructor <;> refine sum_le_sum fun i _ => ?_ <;>
      simp only [debit,abs_eq_max_neg] <;> omega
  obtain ⟨z,⟨b,safe,eq⟩,dv⟩ := budget (masses w) (reserves w) cost ok
  rw [← eq] at dv
  refine ⟨b,?_⟩
  intro x hx
  choose u legalU readU using fun i => centered (x i) (hx i)
  refine ⟨u,fun i => ⟨legalU i,readU i⟩,fun h => admitted w u legalU h _ (by
    simpa only [zero_add] using safe h),?_⟩
  rw [BiasRecomposition.cancel _ _ _ _ dv]
  have rd : BiasRecomposition.read 24 (response w u) =
      ∑ i, BiasRecomposition.read 24 (w i)*x i := by
    have h := DigitAxis.integer w u 24 16 (by decide) (fun i => BiasRecomposition.read 24 (w i))
      x (fun _ => rfl) readU
    rw [← Fin.sum_univ_eq_sum_range] at h
    exact h
  rw [rd]

end Akita.CenteredAction
