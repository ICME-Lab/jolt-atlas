import Akita.FoldCarry
import Akita.MixedSlabs

/-! I0639. Bind exactly the partial sums from the device reductions.
The denominator in a layer never contains an equality prefix. -/
namespace Akita.WeightedDevice
open Finset TreeEndpoints WeightedRound FoldCarry MixedSlabs Polynomial
open scoped Classical
noncomputable section
variable {F I : Type*} [Field F]

def step (x : F) := if x = 0 then 1 else x
def coeff (x r : F) := if x = 0 then 1-r else r
def top (x a b u z r : F) :=
  coeff x r*a + (step x-coeff x r)*b*u + (step x*b)*r*(r-1)*z

/--
id: F4365
from: [I0639, E04581]
keywords: [homogeneous coordinates, denominator, zero branch, equality round]

Every update preserves the nonzero scale, independently of the challenge.
-/
theorem nonzero (x b : F) (hb : b ≠ 0) : step x*b ≠ 0 := by
  apply mul_ne_zero _ hb
  by_cases hx : x = 0 <;> simp [step,hx]

/--
id: F4366
from: [I0639, F3957, F0733, E04581]
keywords: [homogeneous coordinates, selected endpoint, untrusted message, curvature]

For any two fields received before r there is one fixed difference.
The executable update is multiplication and addition in either branch.
-/
theorem arbitrary (x b s u z r : F) :
    top x (b*s) b u z r =
      step x*b * update x s ((recover x s u).2-(recover x s u).1) z r := by
  by_cases h : x = 0
  · simp [top,coeff,step,recover,h,WeightedRound.update]
    ring
  · simp only [top,coeff,step,recover,if_neg h,WeightedRound.update]
    field_simp
    ring

/--
id: F4367
from: [I0639, F4366, F3957, F0733]
keywords: [fused reduction, pole variance, honest update, homogeneous coordinates]

A common shift changes only the selected endpoint. The curvature
of the unshifted product is unchanged, even at x=0 or x=1.
-/
theorem shifted (x b l v c z r : F) :
    top x (b*((1-x)*(l+c)+x*(v+c))) b (pick x l v+c) z r =
      step x*b * quad r (l+c) (v+c) z := by
  have h : pick x l v+c = pick x (l+c) (v+c) := by
    unfold pick
    split <;> rfl
  rw [h,arbitrary,both]
  exact congrArg (fun a => step x*b*a) (carry x (l+c) (v+c) z r)

/--
id: F4368
from: [I0639, F4365, F4366, F0738]
keywords: [weighted sumcheck, projective claim, bad challenges, quadratic]

If the incoming claim is false, at most two choices for a fresh
challenge reach the true claim after this fixed message.
-/
theorem falseStep [DecidableEq F] (x b s u z : F) (hb : b ≠ 0)
    (p : F[X]) (hp : p.natDegree ≤ 2) (bad : s ≠ (1-x)*p.eval 0+x*p.eval 1)
    (accept : Finset F)
    (ok : ∀ r ∈ accept, top x (b*s) b u z r = step x*b*p.eval r) :
    accept.card ≤ 2 := by
  refine WeightedRound.roots x s ((recover x s u).2-(recover x s u).1) z p hp bad accept ?_
  intro r hr
  have h := ok r hr
  rw [arbitrary] at h
  exact mul_left_cancel₀ (nonzero x b hb) h

/--
id: F4369
from: [I0639, F0733, F0738]
keywords: [first round, inherited endpoints, bad challenges, curvature]

Sending the curvature alone is valid only with the held endpoints.
This bound also covers a choice of false inherited endpoints.
-/
theorem falseFirst [DecidableEq F] (x l v z : F)
    (p : F[X]) (hp : p.natDegree ≤ 2)
    (bad : (1-x)*l+x*v ≠ (1-x)*p.eval 0+x*p.eval 1)
    (accept : Finset F) (ok : ∀ r ∈ accept, quad r l v z = p.eval r) :
    accept.card ≤ 2 := by
  apply WeightedRound.roots x _ (v-l) z p hp bad accept
  intro r hr
  rw [carry,ok r hr]

def denom (b : F) : List F → F
  | [] => b
  | x::xs => denom (step x*b) xs

/--
id: F4370
from: [I0639, F4365]
keywords: [terminal check, homogeneous coordinates, nonzero scale, list induction]

The terminal cross multiplication is equivalent to equality at
every depth and for every sequence of previous addresses.
-/
theorem terminal (xs : List F) (b s v : F) (hb : b ≠ 0) :
    denom b xs*s = denom b xs*v ↔ s=v := by
  induction xs generalizing b with
  | nil => exact mul_right_inj' hb
  | cons x xs ih => exact ih _ (nonzero x b hb)

/--
id: F4371
from: [I0639, F0784]
keywords: [count roots, low bit, even and odd, equality vector]

The first ordinary pair of scalar claims for a count tree comes
from every supplied root with its low selector fixed separately.
-/
theorem splitCount (xs : List F) (x : F) (a : ℕ → F) :
    QuotientReads.bind (x::xs) a 0 =
      (1-x)*(∑ i ∈ range (2^xs.length), QuotientReads.weight xs i*a (2*i))+
      x*(∑ i ∈ range (2^xs.length), QuotientReads.weight xs i*a (2*i+1)) := by
  rw [QuotientReads.bind,QuotientReads.dense,mul_sum,mul_sum,← sum_add_distrib]
  apply sum_congr rfl
  intro i _
  simp only [mul_zero,zero_add,LowProjection.mix]
  ring

/--
id: F4372
from: [I0639, F3940, F0733]
keywords: [mixed fraction, prior endpoints, constant correction, affine projection]

The same correction applies on both sides of a projected pair.
This includes the last transition to the one-product factors.
-/
theorem subtractBoth (x r c : F) (a b : F × F) :
    proj r (line x a b) - c = (1-x)*(proj r a-c)+x*(proj r b-c) := by
  unfold proj line LowProjection.mix
  ring

/--
id: F4373
from: [I0639, F3928, F3933, E04582]
keywords: [pole axis, centered factors, last layer, child challenge]

The centered siblings and the variance close the scalar product
before a last pole round. A fresh child coordinate reads the raw word.
Both statements allow the word to include a marking constant.
-/
theorem centered (u z t a b r : F) :
    let v := TwoPoints.line u z t
    let c := TwoPoints.line u (z*z) (t*t) - v*v
    TwoPoints.line u ((z-a)*(z-b)) ((t-a)*(t-b)) = (v-a)*(v-b)+c ∧
      v-TwoPoints.line r (v-a) (v-b) = TwoPoints.line r a b := by
  dsimp only [TwoPoints.line]
  constructor <;> ring

/--
id: F4374
from: [I0639, F4373]
keywords: [child challenge, omitted pole, affine read, two points]

Unequal proposed word siblings cannot satisfy two distinct
child reads. No assumption about the centered product is needed.
-/
theorem twoReads (v a b l h x y : F) (ne : x ≠ y)
    (p : v-TwoPoints.line x l h = TwoPoints.line x a b)
    (q : v-TwoPoints.line y l h = TwoPoints.line y a b) :
    l=v-a ∧ h=v-b := by
  unfold TwoPoints.line at p q
  have d : (x-y)*(h-l+(b-a))=0 := by linear_combination q-p
  have z := (mul_eq_zero.mp d).resolve_left (sub_ne_zero.mpr ne)
  constructor
  · linear_combination -p - x*z
  · linear_combination -p + (1-x)*z

def words (d : ℕ) := 2 + (∑ j ∈ range (d+1), (2*(j+1)+1)) + (2*(d+1)+1)
def sites (d : ℕ) := 6 + (∑ j ∈ range d, (2*(j+1)+3)) + (2*(d+1)+1)

/--
id: F4375
from: [I0639, F4362]
keywords: [tree size, equality rounds, zero depth, projected tail]

The word depth is d+2 so that its final layer has d+1 rounds
after skipping the pole. The first d+1 inner layers use their
ordinary depths. The fraction depth is d+1 including its terminal.
-/
theorem counts (d : ℕ) :
    words d = (d+2)^2 + 2*(d+2) ∧
    sites d = (d+1)^2 + 4*(d+1) + 4 := by
  induction d with
  | zero => decide
  | succ d ih =>
    unfold words sites at *
    constructor <;> rw [sum_range_succ] <;> nlinarith [ih.1,ih.2]

def saving (d : ℕ) := d*(d+1)/2 + d

/--
id: F4376
from: [I0639, F4375, F4362]
keywords: [full height, wire size, count tree, paired application]

The word tree also omits the two fields of the last pole round.
There are sixteen count layers starting with eight root coordinates.
-/
theorem forecast :
    let meter := ∑ j ∈ range 16, (8+j+1)
    16*(2*(saving 29+2)+2*saving 27+saving 26+meter)=38128 ∧
    16*(saving 30+2+saving 28+saving 26+meter)=25152 := by decide

/--
id: F4377
from: [I0639, F4362, F4375]
keywords: [wire savings, quadratic message, comparison, pole round]

For all positive fraction depths and all word depths at least two,
the omitted fields equal one per round plus one per positive layer.
The last word transition saves two more.
-/
theorem compare (d : ℕ) :
    2*scal (d+2) = 2*words d+(d+2)*(d+3)+2*(d+2)+4 ∧
    2*frac (d+1) = 2*sites d+(d+1)*(d+2)+2*(d+1) := by
  rw [(MixedSlabs.wire (d+2)).1,(MixedSlabs.wire (d+1)).2,(counts d).1,(counts d).2]
  constructor <;> ring

end
end Akita.WeightedDevice
