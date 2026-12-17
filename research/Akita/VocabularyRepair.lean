import Akita.VocabularyBlocks
import Akita.PrefixTerminal

/-! I0564. Fixed-size triangular tests with sparse affine corrections. -/
namespace Akita.VocabularyRepair
open Finset HeadCover FoldedCover MomentTail
variable {I : Type*}

/--
id: F3808
from: [I0564, F3804, E03965]
keywords: [coarse query, signed residual, vocabulary projection, bound]

The residual is bounded before testing either kind of change.
-/
theorem size (q w : Row) (L : ℤ) (hq : HeadCover.sq q ≤ 1024^2)
    (hw : HeadCover.sq w ≤ 2048^2) (hl : |L| ≤ 2^23) :
    |L - dot w q| ≤ 2^23+2^21 := by
  exact (abs_sub _ _).trans (add_le_add hl (VocabularyBlocks.product w q hw hq))

/--
id: F3809
from: [I0564, F0058, F1881, F1882, F1885, F3808, E03966]
keywords: [affine map, sparse correction, integer lift, triangular number, exact comparison]

The direct predicate includes the leader test. A negative offset
requires a bound report whose lift uses the original residual.
-/
theorem repair (s : Finset I) (r a b : I → ℤ) (c w : ℤ) (direct : I → Prop)
    (n : s.card ≤ 128) (hc : 0 ≤ c ∧ c ≤ 65535)
    (hr : ∀ i ∈ s, |r i| ≤ 2^23+2^21)
    (ha : ∀ i ∈ s, 1 ≤ a i ∧ a i ≤ 16) (hb : ∀ i ∈ s, |b i| ≤ 2^24)
    (hw : 0 ≤ w ∧ w < 2^32)
    (mark : ∀ i ∈ s, b i < 0 →
      (r i : ZMod P) = ((b i+c : ℤ) : ZMod P) ∧ (b i+c < 0 → direct i))
    (test : (∑ i ∈ s, (tri (a i*r i-b i-c) : ZMod P)) + w =
      (tri (-1-c):ZMod P)-1) :
    ∀ i ∈ s, 0 ≤ r i ∨ direct i := by
  have bounds (i : I) (hi : i ∈ s) : |a i*r i-b i-c| ≤ 2^28 := by
    have k : |a i*r i| ≤ 16*(2^23+2^21) := by
      rw [abs_mul,abs_of_nonneg (by have := ha i hi; omega : 0 ≤ a i)]
      exact mul_le_mul (ha i hi).2 (hr i hi) (abs_nonneg _) (by decide)
    rw [abs_le] at k ⊢
    have := abs_le.mp (hb i hi)
    omega
  have cut := envelope (r:=65536) (x:= -1-c) (by rw [abs_le]; omega)
  have cap : (s.card:ℤ)*tri (-(2^28)) + 2^32-1 < P := by
    have z : (s.card : ℤ) ≤ 128 := by exact_mod_cast n
    have t := mul_le_mul_of_nonneg_right z (pos (-(2^28)))
    exact lt_of_le_of_lt (sub_le_sub (add_le_add_left t (2^32)) le_rfl) (by decide)
  have h := MomentTail.lift s (fun i => a i*r i-b i) c (2^28) (2^32) w hc.1
    bounds hw (cut.trans_lt (by decide)) cap test
  intro i hi
  by_cases g : b i < 0
  · obtain ⟨e,d⟩ := mark i hi g
    have tail := abs_le.mp (hb i hi)
    have v := Parity.no_wrap (M:=2^25) ((hr i hi).trans (by decide))
      (by rw [abs_le]; omega) (by decide) e
    exact (le_or_gt 0 (r i)).imp_right fun u => d (by omega)
  · left
    by_contra! neg
    have bad := mul_neg_of_pos_of_neg (show 0 < a i by have := ha i hi; omega) neg
    have : 0 ≤ a i*r i-b i := h i hi
    omega

/--
id: F3810
from: [I0564, F1880, F1881, F1882, F1884, E03967]
keywords: [integer grid, affine map, slack, honest completeness, vocabulary block]

A nearest offset at the proposed spacing leaves enough room for
128 terms. The original expression can be kept wherever cheaper.
-/
theorem rounded (s : Finset I) (d : I → ℤ) (c : ℤ)
    (n : s.card ≤ 128) (hc : 128 ≤ c)
    (err : ∀ i ∈ s, 2*|d i-c| ≤ (c+15)/16) :
    0 < margin s d c := by
  let u := c/16
  have hu : 0 ≤ u ∧ 16*u ≤ c := by unfold u; omega
  have bound : (∑ i ∈ s, tri (d i-c)) ≤ 128*tri (-u) := by
    calc
      _ ≤ ∑ _i ∈ s, tri (-u) := by
        refine sum_le_sum fun i hi => envelope ?_
        have := err i hi
        unfold u
        omega
      _ = (s.card:ℤ)*tri (-u) := by simp
      _ ≤ _ := mul_le_mul_of_nonneg_right (by exact_mod_cast n) (pos _)
  have k := pow_le_pow_left₀ (by omega : 0 ≤ 16*u) hu.2 2
  unfold margin
  nlinarith [twice (-1-c),twice (-u),sq_nonneg u]

/--
id: F3811
from: [I0564, E03964, E03967]
keywords: [minimum repairs, exchange argument, order statistic, clipped excess]

A set above a nonnegative cutoff maximizes total saving among
sets of at most its size. Cutoff ties may be split arbitrarily.
-/
theorem largest (all s t : Finset I) (save : I → ℤ) (u : ℤ)
    (hs : s ⊆ all) (ht : t ⊆ all) (n : t.card ≤ s.card)
    (hu : 0 ≤ u) (inside : ∀ i ∈ s, u ≤ save i)
    (outside : ∀ i ∈ all, i ∉ s → save i ≤ u) :
    ∑ i ∈ t, save i ≤ ∑ i ∈ s, save i := by
  let f (i : I) := max (save i-u) 0
  have b : ∑ i ∈ t, f i ≤ ∑ i ∈ s, f i := by
    calc
      _ ≤ ∑ i ∈ all, f i := sum_le_sum_of_subset_of_nonneg ht
        (fun i _ _ => le_max_right _ _)
      _ = _ := by
        symm
        refine sum_subset hs fun i hi no => ?_
        exact max_eq_right (sub_nonpos.mpr (outside i hi no))
  calc
    _ ≤ ∑ i ∈ t, (u + f i) := by
      refine sum_le_sum fun i _ => ?_
      unfold f
      omega
    _ = (t.card:ℤ)*u + ∑ i ∈ t, f i := by simp [sum_add_distrib]
    _ ≤ (s.card:ℤ)*u + ∑ i ∈ s, f i := by
      exact add_le_add (mul_le_mul_of_nonneg_right (by exact_mod_cast n) hu) b
    _ = ∑ i ∈ s, (u + f i) := by simp [sum_add_distrib]
    _ = _ := by
      refine sum_congr rfl fun i hi => ?_
      have := inside i hi
      unfold f
      omega

/--
id: F3812
from: [I0564, F1881, F3811, E03964]
keywords: [optimal repair count, triangular number, public offset, exact digit]

If removing this upper prefix still fails, replacing terms on
any equally small support cannot pass. At zero cost each replacement
is realizable by reporting the true residual.
-/
theorem minimum (all s t : Finset I) (r b edited : I → ℤ) (c u : ℤ)
    (hs : s ⊆ all) (ht : t ⊆ all) (n : t.card ≤ s.card) (hu : 0 ≤ u)
    (inside : ∀ i ∈ s, u ≤ tri (r i-b i-c))
    (outside : ∀ i ∈ all, i ∉ s → tri (r i-b i-c) ≤ u)
    (fail : tri (-1-c) ≤ (∑ i ∈ all, tri (r i-b i-c)) -
      ∑ i ∈ s, tri (r i-b i-c)) :
    tri (-1-c) ≤ (∑ i ∈ all, tri (r i-b i-c)) -
      ∑ i ∈ t, (tri (r i-b i-c)-tri (edited i-c)) := by
  apply le_trans fail
  apply sub_le_sub_left
  refine le_trans ?_ (largest all s t (fun i => tri (r i-b i-c)) u hs ht n hu inside outside)
  exact sum_le_sum fun i _ => sub_le_self _ (pos _)

/--
id: F3813
from: [I0564, F1880, E03966]
keywords: [exact report, residual equality, zero cost, public disclosure]

A reported change has a signed encoding and cancels the term.
-/
theorem cancel (r c : ℤ) (hr : |r| ≤ 2^23+2^21) (hc : 0 ≤ c ∧ c ≤ 65535) :
    -(2^24) ≤ r-c ∧ r-c < 2^24 ∧ tri (r-(r-c)-c) = 0 := by
  rw [abs_le] at hr
  have := twice (r-(r-c)-c)
  rw [show r-(r-c)-c = 0 by ring] at *
  omega

variable {F : Type*} [Field F]

/--
id: F3814
from: [I0564, F1886, F3558, E03964, E03965]
keywords: [sparse term, score projection, affine map, mixed moment]

An independent linear residual report enters the doubled quadratic
test through the linear and constant coefficients only.
-/
theorem coefficients (A r a h u v : F) :
    A*((a*r-h)*(a*r-h-1)) + u*(r-v) =
    (A*a^2)*r^2 + (u-A*a*(2*h+1))*r + (A*h*(h+1)-u*v) := by
  ring

def line (t x y : F) := x+t*(y-x)
def cost (a b c r : F) := a*r^2 + b*r + c

/--
id: F3815
from: [I0564, F3814, E03964, E03965]
keywords: [weighted round, degree three, degree two, sumcheck, affine map]

All four tables fold separately. A shared quadratic coefficient
on the two children cancels the cubic coefficient at every point.
-/
theorem step (x t a b c r A B C R : F) :
    let u := cost a b c r
    let v := cost A B C R
    let k := (A-a)*(R-r)^2
    cost (line t a A) (line t b B) (line t c C) (line t r R) =
      line x u v + (t-x)*(v-u) +
      t*(t-1)*(A*(R-r)^2 + (2*r*(A-a)+(B-b))*(R-r) + t*k) := by
  simp only [cost,line]
  ring

end Akita.VocabularyRepair
