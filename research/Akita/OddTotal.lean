import Akita.CappedMass
import Akita.CenteredMass

/-! I0767. The second label certifies the threshold only.
The value contraction continues to use the original current label. -/
namespace Akita.OddTotal
open Finset RoundTie
variable {I : Type*} [Fintype I]

def admitted (a b w : ℤ) : Prop :=
  2*a ≤ w ∧ w ≤ 2*b ∧ (w = 2*a ∨ w = 2*b ∨ w%2 = 1)
def test (e f w : I → ℤ) (M : ℤ) :=
  (∀ i, admitted (e i) (f i) (w i)) ∧ (∑ i, w i) = 2*M+1
def active (a : ℤ) : ℤ := if 0 < a then 1 else 0
def count (x : I → ℤ) := ∑ i, active (x i)
def covered (e f : I → ℤ) := ∑ i, if 0 < e i then f i else 0
def ordered (e f w k : I → ℤ) :=
  ∀ i j, k j < k i → 2*e j < w j → w i = 2*f i

/--
id: F5700
from: [I0767, F4133, E05423]
keywords: [odd row total, integer threshold, normalization, no slack]

The two closed integer intervals on a proposed witness imply both
strict and weak sides of a crossing. No ordering is required.
-/
theorem sound (e f w : I → ℤ) (M : ℤ)
    (bounds : ∀ i, 2*e i ≤ w i ∧ w i ≤ 2*f i)
    (total : ∑ i, w i = 2*M+1) :
    (∑ i, e i) ≤ M ∧ M < ∑ i, f i := by
  have a := sum_le_sum (s:=univ) fun i _ => (bounds i).1
  have b := sum_le_sum (s:=univ) fun i _ => (bounds i).2
  rw [← mul_sum] at a b
  omega

/--
id: F5701
from: [I0767, F4617, F5523, E05424]
keywords: [odd row total, integral capacity, strict priorities, single partial jump]

Any strict priorities give a witness with only one interior choice.
All higher-priority jumps must already have been saturated when
the witness uses any of a lower-priority jump.
-/
theorem build (e f k : I → ℤ) (M : ℤ) (edge : ∀ i, e i ≤ f i)
    (distinct : Function.Injective k) (lo : ∑ i, e i ≤ M) (hi : M < ∑ i, f i) :
    ∃ w, test e f w M ∧ ordered e f w k ∧
      ∃ p, w p%2 = 1 ∧ ∀ i, i ≠ p → w i = 2*e i ∨ w i = 2*f i := by
  classical
  let d := fun i => f i - e i
  have room : M - (∑ i, e i) < ∑ i, d i := by
    unfold d
    rw [sum_sub_distrib]
    omega
  obtain ⟨x,⟨hx,tx⟩,order⟩ := CappedMass.fill d k (M-∑ i, e i)
    (fun i => sub_nonneg.mpr (edge i)) (by omega) room.le
  let s := univ.filter fun i => x i < d i
  have ne : s.Nonempty := by
    by_contra empty
    have h (i : I) : d i ≤ x i :=
      le_of_not_gt fun lt => empty ⟨i,mem_filter.mpr ⟨mem_univ _,lt⟩⟩
    have h' := sum_le_sum (s:=univ) fun i _ => h i
    omega
  obtain ⟨p,hp,top⟩ := exists_max_image s k ne
  have slack := (mem_filter.mp hp).2
  have below (i : I) (lt : x i < d i) : k i ≤ k p :=
    top i (mem_filter.mpr ⟨mem_univ _,lt⟩)
  have ends (i : I) (neq : i ≠ p) : x i = 0 ∨ x i = d i := by
    by_cases pos : x i = 0
    · exact Or.inl pos
    right
    by_contra unsat
    have h := hx i
    have a := order i p (by omega) slack
    have b := below i (by omega)
    exact neq (distinct (by omega))
  let w := fun i => 2*(e i + x i) + if i=p then (1:ℤ) else 0
  have rest (i : I) (neq : i ≠ p) : w i = 2*e i ∨ w i = 2*f i := by
    simp only [w,if_neg neq]
    have q := ends i neq
    unfold d at q
    omega
  have wp : w p = 2*(e p+x p)+1 := by simp [w]
  refine ⟨w,⟨?_,?_⟩,?_,p,by omega,rest⟩
  · intro i
    have h := edge i
    unfold admitted
    by_cases eq : i=p
    · subst i
      have z := (hx p).1
      unfold d at slack
      omega
    · have h' := rest i eq
      omega
  · simp [w,sum_add_distrib,← mul_sum,tx]
  · intro i j pref used
    have h : x i = d i := by
      by_contra ns
      have z := hx i
      have lt : x i < d i := by omega
      by_cases jp : j=p
      · subst j
        have b := below i lt
        omega
      · simp only [w,if_neg jp] at used
        have a := order j i (by omega) lt
        omega
    have ip : i ≠ p := by rintro rfl; omega
    simp [w,ip,h,d]

noncomputable def priority (e : I → ℤ) (i : I) : ℤ :=
  (if 0 < e i then (Fintype.card I:ℤ) else 0) + (Fintype.equivFin I i).val

/--
id: F5702
from: [I0767, F4617, E05424]
keywords: [greedy priority, positive support, injective order, finite address]

Break ties by any enumeration of the finite row and put all
positive current weights above all zero weights.
-/
theorem priority_order (e : I → ℤ) :
    Function.Injective (priority e) ∧
    ∀ i j, 0 < e i → e j = 0 → priority e j < priority e i := by
  constructor
  · intro i j eq
    have a := (Fintype.equivFin I i).isLt
    have b := (Fintype.equivFin I j).isLt
    apply (Fintype.equivFin I).injective
    apply Fin.ext
    unfold priority at eq
    split_ifs at eq <;> omega
  · intro i j pos zero
    have h := (Fintype.equivFin I j).isLt
    simp only [priority,if_pos pos,zero,lt_self_iff_false,if_false]
    omega

/--
id: F5703
from: [I0767, F5700, F5701, F5702]
keywords: [odd total, normalization certificate, predecessor mass, endpoint dictionary]

The reduced dictionary with endpoints and odd interior choices
gives exactly the original integer predicate, including zero jumps.
-/
theorem crossing (e f : I → ℤ) (M : ℤ) (edge : ∀ i, e i ≤ f i) :
    ((∑ i, e i) ≤ M ∧ M < ∑ i, f i) ↔ ∃ w, test e f w M := by
  constructor
  · rintro ⟨lo,hi⟩
    obtain ⟨w,h,_⟩ := build e f _ M edge (priority_order e).1 lo hi
    exact ⟨w,h⟩
  · rintro ⟨w,h,t⟩
    exact sound e f w M (fun i => ⟨(h i).1,(h i).2.1⟩) t

/--
id: F5704
from: [I0767, F5701, E05424]
keywords: [sparse support, odd witness, active addresses, length independent]

A nonnegative certificate with at most one odd entry uses at most
M+1 addresses, regardless of the number of causal positions.
-/
theorem support (w : I → ℤ) (M : ℤ) (p : I)
    (nonneg : ∀ i, 0 ≤ w i) (total : ∑ i, w i = 2*M+1)
    (even : ∀ i, i ≠ p → w i%2 = 0) : count w ≤ M+1 := by
  classical
  have h (i : I) : 2*active (w i) ≤ w i + if i=p then (1:ℤ) else 0 := by
    have a := nonneg i
    by_cases same : i=p
    · rw [if_pos same]
      unfold active
      split <;> omega
    · rw [if_neg same]
      have b := even i same
      unfold active
      split <;> omega
  have a := sum_le_sum (s:=univ) fun i _ => h i
  rw [← mul_sum,sum_add_distrib,total] at a
  simp only [sum_ite_eq',mem_univ,if_true] at a
  unfold count
  omega

/--
id: F5705
from: [I0767, F5700, E05424]
keywords: [minimum support, zero boundary, positive current mass, counting]

Every valid certificate must retain every positive current entry.
Each further address can contribute at most two units when its
predecessor is at most one.
-/
theorem lower (e f w : I → ℤ) (M : ℤ) (nonneg : ∀ i, 0 ≤ e i)
    (unit : ∀ i, e i = 0 → f i ≤ 1) (ok : test e f w M) :
    count e + max 0 (M+1-covered e f) ≤ count w := by
  have a (i : I) : active (e i) ≤ active (w i) ∧
      w i ≤ 2*(if 0 < e i then f i else 0) + 2*(active (w i)-active (e i)) := by
    have z := nonneg i
    have u := unit i
    obtain ⟨b,c,_⟩ := ok.1 i
    unfold active
    split_ifs <;> omega
  have b := sum_le_sum (s:=univ) fun i _ => (a i).1
  have c := sum_le_sum (s:=univ) fun i _ => (a i).2
  rw [ok.2,sum_add_distrib,← mul_sum,← mul_sum,sum_sub_distrib] at c
  unfold count covered
  omega

/--
id: F5706
from: [I0767, F5701, F5702, F5704, F5705]
keywords: [optimal sparse witness, exact active count, integer softmax, positive priorities]

The lower bound is attained. If a zero-current address is used,
all positive-current jumps must have been saturated already.
-/
theorem minimum (e f : I → ℤ) (M : ℤ) (nonneg : ∀ i, 0 ≤ e i)
    (edge : ∀ i, e i ≤ f i) (unit : ∀ i, e i = 0 → f i ≤ 1)
    (lo : ∑ i, e i ≤ M) (hi : M < ∑ i, f i) :
    ∃ w, test e f w M ∧ count w ≤ M+1 ∧
      count w = count e + max 0 (M+1-covered e f) := by
  classical
  obtain ⟨inj,pref⟩ := priority_order e
  obtain ⟨w,ok,order,p,_,ends⟩ := build e f _ M edge inj lo hi
  have pos (i : I) : 0 ≤ w i := by
    have a := (ok.1 i).1
    have b := nonneg i
    omega
  have even (i : I) (ip : i ≠ p) : w i%2 = 0 := by
    have h := ends i ip
    omega
  refine ⟨w,ok,support w M p pos ok.2 even,le_antisymm ?_ (lower e f w M nonneg unit ok)⟩
  by_cases used : ∃ j, e j = 0 ∧ 0 < w j
  · obtain ⟨j,z,hj⟩ := used
    have a (i : I) :
        2*(if 0 < e i then f i else 0) + 2*(active (w i)-active (e i)) ≤
        w i + if i=p then (1:ℤ) else 0 := by
      have sat (h : 0 < e i) := order i j (pref i j h z) (by omega)
      have c := (ok.1 i).1
      have u := nonneg i
      by_cases same : i=p
      · rw [if_pos same]
        unfold active
        split_ifs <;> omega
      · rw [if_neg same]
        have b := even i same
        unfold active
        split_ifs <;> omega
    have h := sum_le_sum (s:=univ) fun i _ => a i
    rw [sum_add_distrib,← mul_sum,← mul_sum,sum_sub_distrib,sum_add_distrib,ok.2] at h
    simp only [sum_ite_eq',mem_univ,if_true] at h
    unfold count covered
    omega
  · have a (i : I) : active (w i) ≤ active (e i) := by
      have t : e i = 0 → ¬0 < w i := fun h q => used ⟨i,h,q⟩
      have b := nonneg i
      unfold active
      split_ifs <;> omega
    have h := sum_le_sum (s:=univ) fun i _ => a i
    unfold count
    omega

/--
id: F5707
from: [I0767, F0058, F4134, F5700]
keywords: [integer lift, odd total, finite width, conditional field equation]

Given genuine table values, it suffices to lift just the odd row
total. The explicit width condition also covers adversarial choices.
-/
theorem lift (e f w : I → ℤ) (M B : ℤ) (nonneg : ∀ i, 0 ≤ e i)
    (cap : ∀ i, f i ≤ B) (bounds : ∀ i, 2*e i ≤ w i ∧ w i ≤ 2*f i)
    (size : |2*M+1| ≤ (Fintype.card I:ℤ)*(2*B))
    (small : 2*((Fintype.card I:ℤ)*(2*B)) < (P:ℤ))
    (check : ((∑ i, w i : ℤ) : ZMod P) = ((2*M+1 : ℤ) : ZMod P)) :
    (∑ i, e i) ≤ M ∧ M < ∑ i, f i := by
  apply sound e f w M bounds
  apply Parity.no_wrap _ size small check
  have h (i : I) : 0 ≤ w i ∧ w i ≤ 2*B := by
    have a := bounds i
    have b := nonneg i
    have c := cap i
    omega
  rw [abs_of_nonneg (sum_nonneg fun i _ => (h i).1)]
  have k := sum_le_sum (s:=univ) fun i _ => (h i).2
  simpa [nsmul_eq_mul] using k

end Akita.OddTotal
