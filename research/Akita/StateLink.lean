import Akita.EmbeddingLink
import Akita.RouterRanges

/-! I0259 and I0260. Fixed-table tests before reductions, bounds conditional
on upstream range evidence, and the embedding calculation. -/
namespace Akita.StateLink
open Finset Suffix Tagged RowCheck
noncomputable section
variable {F I K Vocab : Type*} [Field F]

/--
id: F1677
from: [I0259]
keywords: [adaptive next state, fingerprint collision, kernel, two coefficients]

Even two entries suffice to preserve an early projection after a nonzero change. -/
theorem adapt (a b x y : F) (nz : a ≠ 0 ∨ b ≠ 0) :
    a * (x+b) + b * (y-a) = a*x + b*y ∧ (x+b,y-a) ≠ (x,y) := by
  refine ⟨by ring,?_⟩
  intro h
  have h₁ : b = 0 := by simpa using (Prod.mk.inj h).1
  have h₂ : a = 0 := by simpa using (Prod.mk.inj h).2
  exact nz.elim (fun v => v h₂) (fun v => v h₁)

def delta (x o d y : Fin 5 → Row 20 → F) : Fin 5 → Table 20 F :=
  fun k => ⟨20,Function.Embedding.refl _,fun i => x k i + o k i + d k i - y k i⟩

def project (x : Fin 5 → Row 20 → F) (a : V F (5+20)) :=
  ∑ k : Fin 5, a (Fin.castAdd 20 k) *
    ∑ i, x k i * eqWeight (fun j => a (Fin.natAdd 5 j)) i

/--
id: F1678
from: [I0259, F0172]
keywords: [residual update, adjacent state, shared scalar, tagged projection]

A shared scalar may be chosen after the common point. Its two discrepancies
still differ by the fixed boundary polynomial. -/
theorem linked (x o d y : Fin 5 → Row 20 → F) (a : V F (5+20)) (v : F) :
    v - project y a =
      (v - (project x a + project o a + project d a)) + Entry.mix (delta x o d y) a := by
  unfold Entry.mix
  rw [Tagged.formula (delta x o d y) a]
  change _ = _ + ∑ k : Fin 5, a (Fin.castAdd 20 k) *
    ∑ i, (x k i + o k i + d k i - y k i) * eqWeight (fun j => a (Fin.natAdd 5 j)) i
  simp only [project,sub_mul,add_mul,
    sum_add_distrib,sum_sub_distrib,mul_add,mul_sub]
  ring

/--
id: F1679
from: [I0259, F0616, F1678]
keywords: [delayed challenge, residual state, fixed discrepancy, degree budget]

For unequal fixed states, the set on which both local scalar claims
can be correct costs at most 21 units before the local reductions. -/
theorem collision [Fintype F] [DecidableEq F]
    (x o d y : Fin 5 → Row 20 → F) (v : V F (5+20) → F)
    (bad : ∃ k i, x k i + o k i + d k i ≠ y k i) :
    bound (Q F) 21 (univ.filter fun a =>
      v a = project x a + project o a + project d a ∧ v a = project y a) := by
  have ne : Entry.wrong (delta x o d y) := by
    obtain ⟨k,i,h⟩ := bad
    exact ⟨k,i,sub_ne_zero.mpr h⟩
  have h := Entry.tables (delta x o d y) (d:=20) (fun _ => le_rfl) ne (Equiv.refl _)
  apply le_trans _ h
  apply Nat.mul_le_mul_right
  apply card_le_card
  intro a ha
  obtain ⟨_,e₁,e₂⟩ := mem_filter.mp ha
  refine mem_filter.mpr ⟨mem_univ _,?_⟩
  have z := linked x o d y a (v a)
  rw [← e₁, ← e₂, sub_self, zero_add] at z
  exact z.symm

/--
id: F1680
from: [I0259, F0058]
keywords: [signed lift, residual transition, modular consistency, stream bound]

Small signed states and increments lift a field transition uniquely.
A signed data format by itself does not imply these hypotheses. -/
theorem lift (x o d y : ℤ) (hx : |x| ≤ 2^39) (ho : |o| ≤ 2^40)
    (hd : |d| ≤ 2^40) (hy : |y| ≤ 2^39)
    (h : ((x+o+d : ℤ) : ZMod RoundTie.P) = (y : ZMod RoundTie.P)) :
    x + o + d = y := by
  rw [abs_le] at hx ho hd hy
  apply Parity.no_wrap (M:=2^42) _ _ (by decide) h <;> rw [abs_le] <;> omega

/--
id: F1681
from: [I0259, F0058]
keywords: [low remainder, normalized word, residual increment, exact division]

Two bounded states determine a bounded increment. One low table word
then determines the exact rounding when the scaled product fits. -/
theorem rounded (x y a b t h : ℤ) (hx : |x| ≤ 2^39) (hy : |y| ≤ 2^39)
    (hb : 0 ≤ b ∧ b < 131072) (ht : 0 < t) (hh : t*(2*h)=131072)
    (ha : |t*(a+h)| ≤ 2^62-1)
    (e : ((t*(a+h) : ℤ) : ZMod RoundTie.P) = ((131072*(y-x)+b : ℤ) : ZMod RoundTie.P)) :
    (a+h)/(2*h) = y-x ∧ t ∣ b := by
  rw [abs_le] at hx hy
  have z := Parity.no_wrap (M:=2^62-1) ha (by rw [abs_le];omega) (by decide) e
  have r : t*(a+h-(y-x)*(2*h)) = b := by
    rw [mul_sub, mul_left_comm t (y-x), hh]
    omega
  refine ⟨?_,⟨a+h-(y-x)*(2*h),r.symm⟩⟩
  have lo : 0 ≤ a+h-(y-x)*(2*h) := by
    apply nonneg_of_mul_nonneg_right _ ht
    rw [r]
    exact hb.1
  have hi : a+h-(y-x)*(2*h) < 2*h := by
    apply lt_of_mul_lt_mul_left _ ht.le
    rw [hh,r]
    exact hb.2
  conv_lhs =>
    congr
    rw [show a+h = a+h-(y-x)*(2*h)+(y-x)*(2*h) by ring]
  rw [Int.add_mul_ediv_right _ _ (by omega),Int.ediv_eq_zero_of_lt lo hi,zero_add]

/--
id: F1682
from: [I0260, F0435]
keywords: [untied embedding, repeated IDs, aggregated position weights, vocabulary polynomial]

The vocabulary sum uses an accumulated coefficient even when a request
contains many copies of the same token. -/
theorem repeated [DecidableEq Vocab] (ids : Finset I) (vocab : Finset Vocab)
    (tok : I → Vocab) (wt : I → F) (w : Vocab → F)
    (hi : ∀ i ∈ ids, tok i ∈ vocab) :
    ∑ i ∈ ids, wt i * w (tok i) =
    ∑ k ∈ vocab, (∑ i ∈ ids, if tok i = k then wt i else 0) * w k :=
  WeightBasis.repeated ids tok wt w vocab hi

/--
id: F1683
from: [I0260]
keywords: [embedding bias, signed limbs, multilinear interpolation, zero padding]

Account for the low-limb center exactly once per normalized read. -/
theorem centered (s : Finset I) (wt lo hi : I → F) (h : ∑ i ∈ s, wt i = 1) :
    ∑ i ∈ s, wt i * (lo i + 32768 + 65536*hi i) =
      (∑ i ∈ s, wt i*lo i) + 32768 + 65536*∑ i ∈ s, wt i*hi i := by
  simp only [mul_add, sum_add_distrib]
  rw [← sum_mul,h,one_mul,mul_sum]
  congr 1
  exact sum_congr rfl fun i _ => mul_left_comm _ _ _

/--
id: F1684
from: [I0259, I0260]
keywords: [signed blocks, sparse response, accumulation, state reach]

The same 237-polynomial catalog accepts an int32 sparse response accumulator. -/
theorem response (s : Finset I) (n : s.card ≤ 237*4*31)
    (x : I → ℤ) (hx : ∀ i ∈ s, |x i| ≤ 32768) :
    |∑ i ∈ s, x i| < 2^30 := by
  calc
    _ ≤ ∑ i ∈ s, |x i| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ _i ∈ s, (32768:ℤ) := sum_le_sum hx
    _ < _ := by rw [sum_const, nsmul_eq_mul]; omega

end
end Akita.StateLink
