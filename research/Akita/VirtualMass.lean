import Akita.CommonMass
import Akita.SlackWeights
import Akita.UnitColumns

/-! I0436. Virtual output and threshold leaves at a common mass.
A fresh row endpoint also detects missing addresses. -/
namespace Akita.VirtualMass
open Finset
variable {J : Type*} [Fintype J]

/--
id: F2966
from: [I0436, I0435, E03031, E03032]
keywords: [integer threshold, successor table, mass slack, address test]

An integer inequality on the registered columns bounds both slacks
together without invoking an exponential in the verifier. -/
theorem slack (e f : J → ℤ)
    (step : ∀ j, 1911*(f j-e j-1) ≤ e j)
    (lo : ∑ j, e j ≤ 1048576) (hi : 1048576 < ∑ j, f j) :
    let d := 1048576 - ∑ j, e j
    let r := ∑ j, f j - 1048577
    0 ≤ d ∧ 0 ≤ r ∧ d + r ≤ Fintype.card J + (547:ℤ) := by
  have t := sum_le_sum (s:=univ) (fun j _ => step j)
  rw [← mul_sum, sum_sub_distrib, sum_sub_distrib] at t
  simp only [sum_const, card_univ, nsmul_eq_mul, mul_one] at t
  dsimp only
  omega

/--
id: F2967
from: [I0436, F0058, F2957, F2966]
keywords: [threshold lift, virtual range, fixed mass]

Two short field representatives for the slacks enforce the adjacent
integer inequalities on bounded true row sums. -/
theorem threshold (z f d r : ℤ) (hz : 0 ≤ z ∧ z ≤ 2^33)
    (hf : 0 ≤ f ∧ f ≤ 2^33)
    (hd : 0 ≤ d ∧ d < 65536) (hr : 0 ≤ r ∧ r < 65536)
    (lz : (z : ZMod RoundTie.P) = ((1048576-d : ℤ) : ZMod RoundTie.P))
    (lf : (f : ZMod RoundTie.P) = ((1048577+r : ℤ) : ZMod RoundTie.P)) :
    z ≤ 1048576 ∧ 1048576 < f := by
  have := Parity.no_wrap (M:=2^33) (by rw [abs_le]; omega) (by rw [abs_le]; omega) (by decide) lz
  have := Parity.no_wrap (M:=2^33) (by rw [abs_le]; omega) (by rw [abs_le]; omega) (by decide) lf
  omega

/--
id: F2968
from: [I0436, F2965]
keywords: [virtual remainder, radix 65536, output projection]

One committed upper digit and two virtual range tests suffice for the
low word and the upper word of the fused projected result. -/
theorem output (x y l h : ℤ) (hx : |x| ≤ 2^62) (hy : |y| ≤ 2^23)
    (hl : 0 ≤ l ∧ l < 65536) (hh : 0 ≤ h ∧ h < 65536)
    (eq : (x : ZMod RoundTie.P) = ((2^32*y+(l+65536*h)-2^31 : ℤ) : ZMod RoundTie.P)) :
    y = (x+2^31)/2^32 ∧ l+65536*h = (x+2^31)%2^32 :=
  CommonMass.short x y _ hx hy (by omega) eq

section Terminal
variable {F : Type*} [Field F]

/--
id: F2969
from: [I0436, F2962, F2968, E03030, E03031]
keywords: [projected output, centered value, diagonal anchor, upper remainder]

Eliminate both the explicit shortfall and the low digit from one
terminal. The formula also holds when the low-coordinate weight is zero. -/
theorem projected (e v : J → F) (A V Q B h t : F) :
    (1-t)*((∑ j, e j*v j) + (A-∑ j, e j)*V + Q - B*h) + t*h =
      (1-t)*(A*V+Q) + (t-B*(1-t))*h + ∑ j, e j*((1-t)*(v j-V)) := by
  have a : (∑ j, e j*((1-t)*(v j-V))) =
      (1-t)*((∑ j, e j*v j)-(∑ j, e j)*V) := by
    rw [sum_mul, ← sum_sub_distrib, mul_sum]
    exact sum_congr rfl fun _ _ => by ring
  rw [a]
  ring

/--
id: F2970
from: [I0436, F2967, E03031]
keywords: [auxiliary leaves, predecessor threshold, directional lookup]

Expose the signed coefficients of the two already needed functions
in a paired read of the lower and upper threshold slacks. -/
theorem paired (e f : J → F) (A w t : F) :
    w*((1-t)*(A-∑ j, e j) + t*((∑ j, f j)-A-1)) =
      w*((1-t)*A-t*(A+1)) + ∑ j, ((-w*(1-t))*e j + w*t*f j) := by
  rw [sum_add_distrib, ← mul_sum, ← mul_sum]
  ring

open MvPolynomial SlackWeights Suffix
variable {I X : Type*} {m n : ℕ}

/--
id: F2971
from: [I0436, F0666, F1039, F1044, E03033]
keywords: [missing key, equality weights, constant depth, predecessor direction]

Equal address widths admit a nonvanishing test at one half with just
a cardinality bound on the selected occurrences. Repeated rows are allowed. -/
theorem nonzero {p : ℕ} [CharP F p] (h : (2:F) ≠ 0)
    (s : Finset I) (hs : s.Nonempty) (small : s.card < p)
    (v : Fin m → X) (a : I → Fin m → Bool) :
    (∑ i ∈ s, label v (a i) : MvPolynomial X F) ≠ 0 := by
  have eq : 1-(2:F)⁻¹ = (2:F)⁻¹ := by field_simp; ring
  intro bad
  have t := congrArg (eval (fun _ => (2:F)⁻¹)) bad
  have nz := Poles.missing (F:=F) (p:=p) s.card ⟨card_pos.mpr hs,small⟩
  simp [map_sum,SlackWeights.project,eq,nsmul_eq_mul,nz,h] at t

/--
id: F2972
from: [I0436, F1041, F1048, F2971]
keywords: [Schwartz-Zippel, arbitrary row multiplicities, Boolean equality]

For a missing value fixed before the row challenges, losing the entire
fiber costs at most its address width in field units. -/
theorem vanish [Fintype F] [DecidableEq F] {p : ℕ} [CharP F p] (h : (2:F) ≠ 0)
    (s : Finset I) (hs : s.Nonempty) (small : s.card < p)
    (v : Fin m → Fin n) (a : I → Fin m → Bool) :
    bound (Q F) m (univ.filter fun x : (Fin n) → F =>
      ∑ i ∈ s, eval x (label v (a i)) = 0) := by
  have deg : (∑ i ∈ s, label v (a i) : MvPolynomial (Fin n) F).totalDegree ≤ m :=
    (totalDegree_finset_sum _ _).trans (Finset.sup_le fun i _ => labelDegree _ _)
  have z := schwartz_zippel_totalDegree (nonzero h s hs small v a) univ
  have b := z.trans (div_le_div_of_nonneg_right (Nat.cast_le.mpr deg) (by positivity))
  simp only [Fintype.piFinset_univ,card_univ,map_sum] at b
  have numeric := (div_le_div_iff₀ (by positivity) (by positivity)).mp b
  unfold bound Q
  rw [Fintype.card_fun,Fintype.card_fin]
  exact_mod_cast numeric

/--
id: F2973
from: [I0436, F2006, F2893, F2898, F2972]
keywords: [reverse fold, missing address, nonzero slope, unit direction]

A nonvanishing predecessor sum protects the weighted lookup against
any already fixed other direction without a third unit column. -/
theorem fold [Fintype F] [DecidableEq F] (b c : F) (hc : c ≠ 0) (s : Finset F)
    (lost : ∀ r ∈ s, b+r*c=0) : bound (Q F) 2 s := by
  apply ProjectedFractions.project (b,c,0) (.inr hc) s
  simpa [ProjectedFractions.form] using lost
end Terminal

/--
id: F2974
from: [I0436, F2968, F2970, E03029, E03031]
keywords: [Qwen3, source capacity, high word, threshold slack, power of two]

The two shift limbs and one high word fit in the early polynomial.
Both row inequalities fit in the same 26-bit occurrence allocation. -/
theorem fit :
    28*1024*1024+2*448*1024 ≤ (2:ℕ)^25 ∧
    2*(28*1024*1024+448*1024) ≤ (2:ℕ)^26 ∧
    2*448*1024 ≤ (2:ℕ)^20 := by decide
end Akita.VirtualMass
