import Akita.HalfWire

/-! I0713, I0714. Recover the tight bound after the pooled check.
No local alphabet for the current direction is assumed. -/
namespace Akita.LooseGuard
open Finset RatioDirection RatioAngle RatioBracket CeilingEnergy CeilingGuard
open RoundTie (P)
open SharedDivisor (low)
variable {I : Type*}

def guard (s : Finset I) (t : I → ℤ) (h : I → Row) :=
  ∃ y : ℤ, low U y ∧ ((∑ i ∈ s, charge (t i) (h i) : ℤ) : ZMod P)=(y : ZMod P)

/--
id: F5329
from: [I0706, I0714, F5147, F5155, E05109, E05110]
keywords: [conditional mass, energy cap, integer chord, no address]

A small charge supplies its own mass bound, even for a direction
that came with no coordinate bounds at all.
-/
theorem conditional (h : Row) (t : ℤ) (ht : 0≤t) (small : charge t h<U) :
    RatioDirection.norm h≤4361814528 ∧ mass h≤2113409 := by
  have q := EnergyChord.line h 2063
  norm_num at q
  unfold charge allowance U at small
  omega

/--
id: F5330
from: [I0659, I0706, I0714, F4510, F5150, F5155, F5329, E05109]
keywords: [local lift, conditional energy, rounding only, modular score]

The conditional lift uses only nearest rounding, the scale and
the upper comparison, with no source of small coordinates.
-/
theorem lift (x h : Row) (d t v : ℤ) (hd : admissible t d)
    (rounds : code x d 1=h) (hv : low W v)
    (eq : ((-score x h 8192 d : ℤ) : ZMod P)=(v : ZMod P))
    (small : charge t h<U) : -score x h 8192 d=v := by
  obtain ⟨u,m⟩ := conditional h t hd.1 small
  obtain ⟨_,_,lo,hi,_⟩ := hd
  have pos : 0<d := by omega
  have rel := abs_le.mp (EnergyChord.envelope x h 8192 d pos rounds)
  have nn : 0≤RatioDirection.norm h := sum_nonneg fun _ _ => sq_nonneg _
  have l := mul_le_mul_of_nonneg_left u pos.le
  have r := mul_le_mul_of_nonneg_left m pos.le
  have n := mul_nonneg pos.le nn
  apply CenteredLift.distance _ _ 1 0 (by decide) eq
  unfold low W at hv
  norm_num [P,abs_of_nonneg hv.1,abs_neg]
  rw [← lt_sub_iff_add_lt,abs_lt]
  constructor <;> linarith only [rel.1,rel.2,lo,hi,l,r,n,hv.2]

/--
id: F5331
from: [I0706, I0713, I0714, F5146, F5154, F5156, F5330, E05109]
keywords: [aggregate cap, pooled guard, loose representative, no local range]

A single bound on the total charge before reduction is sufficient.
The current directions can have unrelated or implicit encodings.
-/
theorem pooled_iff (s : Finset I) (x h : I → Row) (d t v : I → ℤ)
    (batch : group s t) (hd : ∀ i ∈ s, admissible (t i) (d i))
    (raw : ∑ i ∈ s, charge (t i) (h i)<P)
    (rounds : ∀ i ∈ s, code (x i) (d i) 1=h i)
    (hv : ∀ i ∈ s, low W (v i))
    (eq : ∀ i ∈ s, ((-score (x i) (h i) 8192 (d i) : ℤ) : ZMod P)=(v i : ZMod P)) :
    guard s t h ↔ ∀ i ∈ s, -score (x i) (h i) 8192 (d i)=v i := by
  have le (i : I) (hi : i ∈ s) (e : -score (x i) (h i) 8192 (d i)=v i) :=
    window _ _ _ _ _ (hd i hi) (rounds i hi) (hv i hi) e
  refine PooledLift.iff_all (P:=P) s (fun i => charge (t i) (h i))
    (fun i => -score (x i) (h i) 8192 (d i)=v i) U
    (fun i hi => lift _ _ _ _ _ (hd i hi) (rounds i hi) (hv i hi) (eq i hi))
    (fun i hi e => (le i hi e).1) raw (by decide) ?_
  exact fun q => (sum_le_sum fun i hi => (le i hi (q i hi)).2).trans_lt batch.2

/--
id: F5332
from: [I0706, I0713, I0714, F5152, F5331, E05108, E05109]
keywords: [raw energy, arbitrary group size, coordinate envelope, quadratic budget]

Convert a uniform loose coordinate bound into the required raw sum bound.
-/
theorem raw (s : Finset I) (h : I → Row) (t : I → ℤ) (B : ℤ)
    (ht : ∀ i ∈ s, t i≤2457) (b : ∀ i ∈ s, ∀ j, |h i j|≤B)
    (room : (s.card : ℤ)*(1024*B^2)<P) :
    ∑ i ∈ s, charge (t i) (h i)<P := by
  have le (i : I) (hi : i ∈ s) : charge (t i) (h i)≤1024*B^2 := by
    have e := sum_le_sum (s:=univ) fun j _ =>
      pow_le_pow_left₀ (abs_nonneg (h i j)) (b i hi j) 2
    simp only [sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul,sq_abs] at e
    norm_num at e
    have := ht i hi
    unfold charge allowance RatioDirection.norm
    omega
  refine (sum_le_sum le).trans_lt ?_
  rwa [sum_const,nsmul_eq_mul]

/--
id: F5333
from: [I0705, I0706, I0714, F5128, F5135, F5163, E05107, E05110]
keywords: [prior lift, post hoc radius, score difference, virtual predecessor]

Only after the upper equality is established do we insert a short
address into the earlier predecessor argument.
-/
theorem prior (x h k : Row) (d v w : ℤ) (pos : 0<d) (hi : d≤3340646626)
    (rounds : code x d 1=h) (jump : ∀ j, |k j-h j|≤1)
    (hv : low W v) (hw : low W w) (up : -score x h 8192 d=v)
    (eq : ((score x k 8192 (d-1)-1 : ℤ) : ZMod P)=(w : ZMod P)) :
    score x k 8192 (d-1)-1=w := by
  have cap := bounded x h 8192 d (by decide) pos rounds (by have := hv.1; omega)
  let z (j : Fin 1024) := 2*h j+k j+32767
  have p (j : Fin 1024) := TernaryCell.pair _ _ ((cap j).trans (by decide : (8192:ℤ)≤10922)) (jump j)
  have a : TernaryRow.current z=h := funext fun j => (p j).2.1
  have b : TernaryRow.prior z=k := funext fun j => (p j).2.2
  rw [← a] at rounds up
  rw [← b] at eq ⊢
  exact CeilingWitness.lower _ _ _ _ _ pos hi (fun j => (p j).1) rounds hv hw up eq

end Akita.LooseGuard
