import Akita.AsymmetricLeaf

/-! I0290. A reflected quotient and a coincident optional symbol.
Use the short quotient itself for the deferred fraction term. -/
namespace Akita.ReverseQuotient
open Finset RoundTie
noncomputable section
variable {F I : Type*} [Field F] {p : ℕ} {B a b D : ℤ}

/--
id: F2012
from: [I0290, F1972, F1986, E02363]
keywords: [set equality, shared alphabet, optional mark, exact count, attainment]

After proving the extremal implication, one total guard excludes
orphan first marks, even with both roles using the same symbol. -/
theorem coincide [CharP F p] (x y : Finset I) (H : ℕ) (sub : y ⊆ x)
    (one : #y=H) (size : #x+#y < p)
    (total : (#x:F)+#y=2*(H:F)) : x=y := by
  have hit : (#x : F)=#y := by rw [← one] at total; linear_combination total
  have h := CharP.natCast_injOn_Iio F p (show #x < p by omega)
    (show #y < p by omega) hit
  exact (eq_of_subset_of_card_le sub h.le).symm

/--
id: F2013
from: [I0290, F1976, E02363]
keywords: [quotient reversal, candidate maximum, matched mark, score]

Use the two marked keys over the field. No integer range for
the maximum candidate is needed at this step. -/
theorem attained (L a' b' m z : F) (ha : a'=L) (hb : b'=L)
    (read : a'+L*(L-1-b')=m-z) : m=z := by
  apply sub_eq_zero.mp
  rw [← read,ha,hb]
  ring

/--
id: F2014
from: [I0290, F0058, F2012, F2013, E02363]
keywords: [modular lift, reversed quotient, no wrap, arbitrary field source]

Two untrusted keys in the full shared alphabet suffice to lift
the affine gap equation, even before removing orphan markers. -/
theorem recover {M : ℤ} (pos : 0 < B)
    (ha : 0 ≤ a ∧ a ≤ B) (hb : 0 ≤ b ∧ b ≤ B)
    (hd : |D| ≤ M) (size : 2*M < p) (rad : B*B ≤ M)
    (read : (a : ZMod p)+B*(B-1-(b : ZMod p))=D) :
    a+B*(B-1-b)=D := by
  have lo := mul_nonneg pos.le hb.1
  have hi := mul_le_mul_of_nonneg_left hb.2 pos.le
  apply Parity.no_wrap (p:=p) (M:=M) _ hd size
  · push_cast
    exact read
  rw [abs_le]
  constructor <;> nlinarith

/--
id: F2015
from: [I0290, F1978, F2012, F2014, E02363]
keywords: [floor quotient, exponent address, shifted division, ties, arbitrary radix]

Decode every admitted pair. Subdivision of an exponential
interval by any positive factor preserves its address. -/
theorem address (pos : 0 < B) (ha : 0 ≤ a ∧ a ≤ B) (hb : 0 ≤ b ∧ b ≤ B)
    (hit : a=B ↔ b=B) (read : a+B*(B-1-b)=D) (t : ℤ) (_ht : 0 < t) :
    0 ≤ D ∧ D < B*B ∧ ((b=B ∧ D=0) ∨
      (b≠B ∧ B-1-b=D/B ∧ (B-1-b)/t=D/(B*t))) := by
  by_cases h : b=B
  · rw [hit.mpr h,h] at read
    have zz : D=0 := by linear_combination -read
    exact ⟨zz.ge,by rw [zz]; positivity,.inl ⟨h,zz⟩⟩
  have aa : a < B := by have := mt hit.mp h;omega
  have lo : 0 ≤ B-1-b := by omega
  have e : D/B=B-1-b := by
    apply le_antisymm
    · apply Int.lt_add_one_iff.mp
      rw [Int.ediv_lt_iff_lt_mul pos]
      linarith
    · rw [Int.le_ediv_iff_mul_le pos]
      linarith
  refine ⟨by rw [← read];exact add_nonneg ha.1 (mul_nonneg pos.le lo),
    (Int.ediv_lt_iff_lt_mul pos).mp (by rw [e];omega),.inr ⟨h,e.symm,?_⟩⟩
  rw [← e,Int.ediv_ediv_of_nonneg pos.le]

/--
id: F2016
from: [I0290, F1979, E02363]
keywords: [completeness, optional zero, unmarked tie, reflected digit]

Ordinary zero and the selected zero coexist. The quotient
stored in the selected cell is minus one. -/
theorem encode (pos : 0 < B) (h : 0 ≤ D ∧ D < B*B) (chosen : Bool)
    (zero : chosen → D=0) :
    let q := if chosen then (-1 : ℤ) else D/B
    0 ≤ D-B*q ∧ D-B*q ≤ B ∧ 0 ≤ B-1-q ∧ B-1-q ≤ B ∧
    (D-B*q=B ↔ chosen) ∧ (B-1-q=B ↔ chosen) ∧
    D-B*q+B*(B-1-(B-1-q))=D := by
  cases chosen
  · have lo := Int.emod_nonneg D pos.ne'
    have hi := Int.emod_lt_of_pos D pos
    have eq := Int.emod_add_mul_ediv D B
    have ql := Int.ediv_nonneg h.1 pos.le
    have qh := (Int.ediv_lt_iff_lt_mul pos).mpr h.2
    simp only [Bool.false_eq_true,if_false,iff_false]
    refine ⟨by omega,by omega,by omega,by omega,by omega,by omega,by ring⟩
  · rw [zero rfl]
    simp only [if_true]
    refine ⟨by linarith,by linarith,by omega,by omega,by simp,by simp,by ring⟩

/--
id: F2017
from: [I0290, F2016, E02363, E02364]
keywords: [Akita, centered quotient, signed short input, honest width, exact threshold]

Center a full signed storage interval at the shifted digit q+1.
The one lost nonnegative quotient buys the selected zero. -/
theorem fits (pos : 0 < B) (hd : 0 ≤ D) (H : ℤ) (hh : 0 < H) (chosen : Bool)
    (zero : chosen → D=0) :
    let q := if chosen then (-1 : ℤ) else D/B
    (-H ≤ q+1-H ∧ q+1-H < H) ↔ D < B*(2*H-1) := by
  cases chosen
  · have lo := Int.ediv_nonneg hd pos.le
    rw [mul_comm B,← Int.ediv_lt_iff_lt_mul pos]
    simp only [Bool.false_eq_true,if_false]
    omega
  · rw [zero rfl]
    simp only [if_true]
    exact iff_of_true (by omega) (mul_pos pos (by omega))

/--
id: F2018
from: [I0290, F1988, F1989, E02363]
keywords: [alphabet width, interval cardinality, separate integer symbols]

A common integer interval supporting the full square and
one distinct extra code has diameter at least the radix. -/
theorem minimum {B : ℕ} (l u : ℤ)
    (c : Fin (B*B+1) → (↥(Icc l u) × ↥(Icc l u))) (sep : Function.Injective c) :
    (B:ℤ) ≤ u-l := by
  have h := ExtremalMark.symbols c sep
  rw [Fintype.card_coe,Int.card_Icc] at h
  omega

/--
id: F2019
from: [I0290, F2015, E02363]
keywords: [boundary counterexample, orphan marker, incorrect address]

Dropping the marker count can change the decoded exponent at
the first positive multiple of the radix. -/
theorem boundary (large : 1 < B) : B+B*(B-1-(B-1))=B ∧
    B-1≠B ∧ B-1-(B-1)≠B/B := by
  rw [Int.ediv_self (by omega : B≠0)]
  omega

/--
id: F2020
from: [I0290, F1990, F1992, F1994, F1995, F1996, E02365]
keywords: [asymmetric fraction, one product, late term, value scan, affine remainder]

The alternative factorization sends only the reflected short
digit to the old point. Both virtual reads use the new point. -/
theorem factor (z u v μ r l : F) :
    (z-u)*(z-v)+l*(r*(z-v)+μ*(z-u)) =
      (z-u)*(z-v+l*μ)+l*r*(z-v) := by ring

/--
id: F2021
from: [I0290, F1994, F1995, F2020, E02365]
keywords: [fresh terminal, late correction, shared mask, linear combination]

After the first sibling carries are fixed, opening one factor
leaves a single coefficient on each b and a single mask on μ. -/
theorem terminal (s : Finset I) (y x u v μ r : I → F) (z l A : F)
    (mass : ∑ i ∈ s, x i=1) (binding : ∑ i ∈ s, x i*u i=A) :
    (∑ i ∈ s, x i*(z-u i))*(∑ i ∈ s, x i*(z-v i+l*μ i))
      +l*(∑ i ∈ s, y i*r i*(z-v i)) =
    (z-A)*z+l*z*(∑ i ∈ s, y i*r i)
      - (∑ i ∈ s, ((z-A)*x i+l*y i*r i)*v i) +
      (z-A)*l*(∑ i ∈ s, x i*μ i) := by
  have rhs (i : I) : ((z-A)*x i+l*y i*r i)*v i =
      (z-A)*(x i*v i)+l*(y i*r i*v i) := by ring
  have coeff (i : I) : x i*(l*μ i)=l*(x i*μ i) := by ring
  simp_rw [rhs, mul_add, mul_sub,coeff]
  simp only [sum_add_distrib,sum_sub_distrib,← sum_mul,← mul_sum,mass,binding]
  ring

/--
id: F2022
from: [I0290, F1985, F2014, F2017, E02363, E02364]
keywords: [Q10, modular capacity, short digit, quotient envelope]

The larger radix admits a 13-bit honest input over the full
32-bit interval. A smaller form covers the indicated prefix. -/
theorem capacity :
    (2:ℤ)*2^54 < P ∧ (2:ℤ)^20*2^20 ≤ 2^54 ∧
    448*1024*1025/2*(2^20:ℕ)+1024 < P ∧
    (761179291:ℤ) < 2^20*(2*512-1) ∧
    (2:ℤ)^32 ≤ 2^20*(2*4096-1) ∧
    ¬ (2:ℤ)^32 ≤ 2^20*(2*2048-1) := by decide

end
end Akita.ReverseQuotient
