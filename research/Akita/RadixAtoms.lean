import Akita.GreedyRadius

/-! I0408. Exact scalar optimization over three unbounded signed places. -/
namespace Akita.RadixAtoms
open Akita.GreedyRadius

def pick (z : ℤ) := if z = 0 then 0 else if z ≤ 12 then 1 else if z ≤ 300 then 24 else 576

private theorem act (z : ℤ) (h : 0 ≤ z) : step (z:ℝ) = |((z - pick z:ℤ):ℝ)| := by
  have key : min z (min |z-1| (min |z-24| |z-576|)) = |z-pick z| := by
    unfold pick
    split_ifs <;> simp only [abs_eq_max_neg] <;> omega
  have hd := congrArg (Int.cast (R := ℝ)) key
  push_cast at hd
  simpa only [step,abs_of_nonneg (show 0 ≤ (z:ℝ) by exact_mod_cast h),
    Int.cast_sub] using hd

/--
id: F2724
from: [I0408, E02818, F2720]
keywords: [signed carry, radix 24, digit mass, nearest unit]

A nonnegative integer expression permits a cost-reducing carry
or the nearest signed step without overdrawing the remaining budget. -/
theorem reduceCost (n : ℕ) (a b c : ℤ) (h : mass a b c ≤ ↑(n+1:ℕ))
    (p : 0 ≤ val a b c) :
    ∃ x y z, mass x y z ≤ n ∧
      (val x y z = val a b c ∨ val x y z = val a b c - pick (val a b c)) := by
  unfold mass val at *
  simp only [abs_eq_max_neg] at h
  by_cases u : 13 ≤ a
  · exact ⟨a-24,b+1,c,by simp only [abs_eq_max_neg]; omega,.inl (by ring)⟩
  by_cases v : a ≤ -13
  · exact ⟨a+24,b-1,c,by simp only [abs_eq_max_neg]; omega,.inl (by ring)⟩
  by_cases w : 13 ≤ b
  · exact ⟨a,b-24,c+1,by simp only [abs_eq_max_neg]; omega,.inl (by ring)⟩
  by_cases r : b ≤ -13
  · exact ⟨a,b+24,c-1,by simp only [abs_eq_max_neg]; omega,.inl (by ring)⟩
  unfold pick
  split_ifs
  · exact ⟨0,0,0,by simp,.inl (by omega)⟩
  · by_cases d : 0 < a
    · exact ⟨a-1,b,c,by simp only [abs_eq_max_neg]; omega,.inr (by ring)⟩
    exact ⟨11,0,0,by norm_num; omega,.inr (by omega)⟩
  · by_cases d : 0 < b
    · exact ⟨a,b-1,c,by simp only [abs_eq_max_neg]; omega,.inr (by ring)⟩
    by_cases e : b = -12
    · exact ⟨a,11,0,by simp only [abs_eq_max_neg]; omega,.inr (by omega)⟩
    exact ⟨12,11,0,by norm_num; omega,.inr (by omega)⟩
  · exact ⟨a,b,c-1,by simp only [abs_eq_max_neg]; omega,.inr (by ring)⟩

private theorem shift (x y : ℝ) (h : step x = |y|) (n : ℕ) : rem x (n+1) = rem y n := by
  induction n with
  | zero => simpa [rem,step] using h
  | succ t ih => exact congrArg step ih

/--
id: F2725
from: [I0408, F2724, F2720]
keywords: [signed radix, integer code, nearest distance, exact recovery]

Every affordable code is sent to zero within budget. -/
theorem vanish (n : ℕ) (a b c : ℤ) (h : mass a b c ≤ n) : rem (val a b c:ℝ) n = 0 := by
  induction n generalizing a b c with
  | zero =>
    simp only [mass,abs_eq_max_neg] at h
    simp [rem,val,show a = 0 by omega,show b = 0 by omega,show c = 0 by omega]
  | succ n ih =>
    have pos (a b c : ℤ) (hn : mass a b c ≤ ↑(n+1:ℕ)) (hv : 0 ≤ val a b c) :
        rem (val a b c:ℝ) (n+1) = 0 := by
      obtain ⟨x,y,z,ok,eq | eq⟩ := reduceCost n a b c hn hv
      · rw [rem,← eq,ih x y z ok]
        norm_num [step]
      rw [shift _ (val x y z:ℝ) (by rw [eq]; exact act _ hv)]
      exact ih x y z ok
    rcases le_total 0 (val a b c) with p | p
    · exact pos a b c h p
    have neg : val (-a) (-b) (-c) = -val a b c := by unfold val; ring
    have u := pos (-a) (-b) (-c) (by simpa only [mass,abs_neg] using h)
      (by rw [neg]; exact neg_nonneg.mpr p)
    have same (x : ℝ) (k : ℕ) : rem (-x) k = rem x k := by
      induction k with
      | zero => simp [rem]
      | succ k e => exact congrArg step e
    rwa [neg,Int.cast_neg,same] at u

/--
id: F2726
from: [I0408, F2722, F2720, F2725]
keywords: [scalar quantizer, exact optimum, greedy signed digit, real target]

For any real target the greedy error is the minimum over all
signed integer triples of mass at most n. -/
theorem best (x : ℝ) (n : ℕ) :
    (∃ a b c, mass a b c ≤ n ∧ rem x n = |x-(val a b c:ℝ)|) ∧
    ∀ a b c, mass a b c ≤ n → rem x n ≤ |x-(val a b c:ℝ)| :=
  ⟨achieve x n,fun a b c h => lower _ _ n (vanish n a b c h)⟩

/--
id: F2727
from: [I0408, I0306, I0308, F2156, E02815]
keywords: [modulus capacity, signed product, radix 24, inner coefficient]

Fourteen public radix places cover the modulus and fit sixteen
product lanes with three weight places. The signed bound is tight
as a whole number of units for the independent box. -/
theorem capacity : (2:ℕ)^64-59 ≤ 24^14 ∧ 3+14-1 = (16:ℕ) ∧
    2730*12 ≤ (32767:ℕ) ∧ (32767:ℕ) < 2731*12 := by norm_num

end Akita.RadixAtoms
