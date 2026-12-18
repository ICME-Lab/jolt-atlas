import Akita.EnergyChord
import Akita.TernaryRow

/-! I0706. Concrete charges for a batch of integer ceiling directions. -/
namespace Akita.CeilingEnergy
open Finset RatioDirection RatioAngle RatioBracket TernaryCell TernaryRow
open SharedDivisor (low)
open RoundTie (P)

abbrev Row := Fin 1024 → ℤ
abbrev W : ℤ := 268431361
abbrev U : ℤ := 4294967296
def allowance (t : ℤ) := 511*t/512
def charge (t : ℤ) (h : Row) := RatioDirection.norm h-66847232+allowance t
def admissible (t d : ℤ) :=
  0≤t ∧ t≤2457 ∧ 109222≤d ∧ d≤3340646626 ∧ W≤d*(t+1)

/--
id: F5152
from: [I0705, I0706, F5134, F5139, E05017, E05019]
keywords: [unconditional charge, absolute mass, energy, full address]

Bound even a malicious direction before either score has been lifted.
-/
theorem raw (s : Row) (t : ℤ) (ht : t≤2457) (valid : ∀ i, word (s i)) :
    mass (current s)≤11184128 ∧ charge t (current s)≤122153046016 := by
  have b (i : Fin 1024) : |current s i|≤10922 := (ranges _ (valid i)).1
  have u := sum_le_sum (s:=univ) fun i _ => b i
  have v := sum_le_sum (s:=univ) fun i _ =>
    pow_le_pow_left₀ (abs_nonneg (current s i)) (b i) 2
  simp only [sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul,sq_abs] at u v
  unfold mass charge allowance RatioDirection.norm
  norm_num at u v
  constructor <;> omega

/--
id: F5153
from: [I0608, I0684, I0706, F5148, F5150, E05020, E05021]
keywords: [upper score, energy cap, signed ties, normalization]

There is a tight upper bound once the current score has its integer sign.
-/
theorem upper (x h : Row) (d : ℤ) (hd : 0<d) (rounds : code x d 1=h)
    (pass : score x h 8192 d≤0) :
    RatioDirection.norm h≤67371520 ∧ mass h≤262656 := by
  have m := (abs_le.mp (EnergyChord.envelope x h 8192 d hd rounds)).1
  have b : RatioDirection.norm h-mass h≤Fintype.card (Fin 1024)*(256:ℤ)^2 := by
    norm_num
    apply le_of_mul_le_mul_left _ hd
    linarith only [m,pass]
  have z := EnergyChord.top h 256 (by decide) b
  norm_num at z
  omega

/--
id: F5154
from: [I0608, I0706, F5149, F5151, F5153, E05019, E05021]
keywords: [energy strip, group charge, exact score, slack range]

The lower chord controls the charge even when the upper slack
can reach several multiples of a small divisor.
-/
theorem window (x h : Row) (d t v : ℤ) (hd : admissible t d)
    (rounds : code x d 1=h) (hv : low W v) (eq : -score x h 8192 d=v) :
    0≤charge t h ∧ charge t h≤524288+allowance t := by
  have pos : 0<d := by have := hd.2.2.1; omega
  have pass : score x h 8192 d≤0 := by have := hv.1; omega
  have top := (upper _ _ _ pos rounds pass).1
  have b := (EnergyChord.strip x h 8192 d t pos rounds pass
    (eq.trans_lt (hv.2.trans_le hd.2.2.2.2))).2
  have lo := EnergyChord.bottom h 256 t (by decide) (by norm_num at b ⊢; exact b)
  norm_num at lo
  unfold charge allowance
  omega

/--
id: F5155
from: [I0659, I0705, I0706, F4510, F5134, F5145, F5150, F5152, E05017, E05019]
keywords: [conditional score lift, bounded aggregate, fixed modulus, signed difference]

A charge below the guard width forces equality. This implication
includes initially negative charges.
-/
theorem lift (x s : Row) (d t v : ℤ) (hd : admissible t d)
    (valid : ∀ i, word (s i)) (rounds : code x d 1=current s)
    (hv : low W v) (eq : ((-score x (current s) 8192 d : ℤ) : ZMod P)=(v : ZMod P))
    (small : charge t (current s)<U) : -score x (current s) 8192 d=v := by
  have m := (raw s t hd.2.1 valid).1
  obtain ⟨ht,_,lo,hi,_⟩ := hd
  have pos : 0<d := by omega
  have rel := abs_le.mp (EnergyChord.envelope x (current s) 8192 d pos rounds)
  have nn : 0≤RatioDirection.norm (current s) := sum_nonneg fun _ _ => sq_nonneg _
  unfold charge allowance U at small
  have u : RatioDirection.norm (current s)≤4361814528 := by omega
  have l := mul_le_mul_of_nonneg_left u pos.le
  have r := mul_le_mul_of_nonneg_left m pos.le
  have n := mul_nonneg pos.le nn
  apply CenteredLift.distance _ _ 1 0 (by decide) eq
  unfold low W at hv
  norm_num [P,abs_of_nonneg hv.1,abs_neg]
  rw [← lt_sub_iff_add_lt,abs_lt]
  constructor <;> linarith only [rel.1,rel.2,lo,hi,l,r,n,hv.2]

end Akita.CeilingEnergy
