import Akita.CubicSampler
import Akita.PoleCache
import Akita.WeightedRound

/-! I0542. Price the constrained pair of poles separately from the
cubic terminal. Both keep the original address and weight endpoint. -/
namespace Akita.ProbeRound
open Finset LateResidues ColumnLookup MixedPoles Polynomial
open Suffix (Q bound sectionAt)
noncomputable section
variable {I J K F : Type*} [Field F]

/--
id: F3643
from: [I0542, F0534, F1810, F2976, F2977, E03804]
keywords: [structured poles, conditional error, independent mixture, distinct keys]

Sampling any injective list of pairs preserves the squared count
of simultaneous pole failures. The mixture is sampled separately.
-/
theorem pairs [Fintype F] [DecidableEq F] [Fintype J] [DecidableEq J]
    (s : Finset I) (u w : I → F) (D : Finset F) (c : F → F)
    (bad : ∃ x ∈ poles s u D, bins s u w x - pad D c x ≠ 0)
    (a b : J → F) (inj : Function.Injective fun j => (a j,b j))
    (T : Finset (J × F))
    (safe : ∀ z ∈ T, a z.1 ∉ poles s u D ∧ b z.1 ∉ poles s u D)
    (ok : ∀ z ∈ T, (∑ i ∈ s, ker (a z.1) (b z.1) z.2 (u i) (w i)) =
      ∑ i ∈ D, ker (a z.1) (b z.1) z.2 i (c i)) :
    bound (Q J*Q F) ((s.card+D.card-1)^2*Q F+Q J) T := by
  classical
  let W := univ.filter (passes s u w D c)
  have cap := (late s u w D c bad W (fun _ hz => (mem_filter.mp hz).2.1)
    (fun _ hz => (mem_filter.mp hz).2.2)).2
  let B := univ.filter (fun j => a j ∈ W ∧ b j ∈ W)
  have both : B.card ≤ (s.card+D.card-1)^2 := by
    rw [← card_image_of_injective B inj,sq]
    refine le_trans (b := (W ×ˢ W).card) (card_le_card ?_) ?_
    · intro v hv
      obtain ⟨j,hj,rfl⟩ := mem_image.mp hv
      exact mem_product.mpr (mem_filter.mp hj).2
    rw [card_product]
    exact Nat.mul_le_mul cap cap
  refine Suffix.join T B _ _ _ ?_ ?_
  · unfold bound Q
    rw [mul_comm (Fintype.card J),← mul_assoc]
    exact Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ both)
  intro j hj
  by_cases h : (sectionAt T j).Nonempty
  · obtain ⟨r,hr⟩ := h
    obtain ⟨ha,hb⟩ := safe (j,r) (mem_filter.mp hr).2
    have away (x : F) (hx : x ∈ poles s u D) : a j ≠ x ∧ b j ≠ x :=
      ⟨fun e => ha (e.symm ▸ hx), fun e => hb (e.symm ▸ hx)⟩
    have miss : (∑ i ∈ s, w i/(a j-u i)) ≠ (∑ i ∈ D, c i/(a j-i)) ∨
                (∑ i ∈ s, w i/(b j-u i)) ≠ (∑ i ∈ D, c i/(b j-i)) := by
      by_contra! no
      exact hj (mem_filter.mpr ⟨mem_univ _,mem_filter.mpr ⟨mem_univ _,ha,no.1⟩,
        mem_filter.mpr ⟨mem_univ _,hb,no.2⟩⟩)
    have one : bound (Q F) 1 (sectionAt T j) := by
      refine mixing _ _ _ _ miss _ ?_
      intro t ht
      have eq := ok (j,t) (mem_filter.mp ht).2
      have l := total s u w (a j) (b j) t (fun i hi => away _ (mem_union_left _ (mem_image_of_mem u hi)))
      have r := total D id c (a j) (b j) t (fun i hi => away _ (mem_union_right _ hi))
      exact l.symm.trans (eq.trans r)
    unfold bound at *
    rw [one_mul] at one
    rw [mul_comm (Q J),← mul_assoc]
    exact Nat.mul_le_mul_right _ one
  rw [not_nonempty_iff_eq_empty.mp h]
  simp [bound]

/--
id: F3644
from: [I0542, F3643, E03804]
keywords: [pole sum, subfield challenge, injective pairs, mixed poles]

The two poles can have their sum fixed to an independently embedded scalar.
-/
theorem pairSum (ι : K → F) (h : Function.Injective ι) :
    Function.Injective fun t : F × K => (t.1,ι t.2 - t.1) := by
  rintro ⟨a,b⟩ ⟨c,d⟩ eq
  obtain ⟨rfl,f⟩ : a=c ∧ ι b-a=ι d-c := Prod.mk.inj eq
  rw [h (sub_left_inj.mp f)]

/--
id: F3645
from: [I0542, F2996, E03804]
keywords: [quadratic denominator, prime subfield, common offset, finite differences]

At embedded keys the pole product is the only extension offset
if the sum of the poles is in the base field.
-/
theorem bias [Field K] (ι : K →+* F) (a : F) (b x : K) :
    (a-ι x)*(ι b-a-ι x) = a*(ι b-a) + ι (x*(x-b)) := by
  rw [map_mul,map_sub]
  ring

def gate (a b u v g l : F) := (g^2+a*g+b)*l+u*g+v
def second (a g l d e : F) := d*((g+g+a)*e+d*l)
def third (d e : F) := d^2*e

/--
id: F3646
from: [I0542, F3626, E03806]
keywords: [projected leaf, polynomial division, cubic gate]

One affine change to the weight before the descent is invertible for every projection.
-/
theorem shifted (A B C a b g w r : F) :
    let l := w+r*(g+A-a)
    let d := B-b-a*(A-a)
    let e := C-b*(A-a)
    gate a b (r*d) (r*e) g l = w*CubicProbe.num a b g+r*CubicProbe.den A B C g ∧
      l-r*(g+A-a) = w := by
  dsimp only
  rw [CubicProbe.leaf]
  unfold gate CubicProbe.num
  constructor <;> ring

/--
id: F3647
from: [I0542, F0733, F3646, E03806]
keywords: [weighted sumcheck, cubic coefficients, endpoint difference, multilinear folding]

The high coefficients use only the first values and their increments.
-/
theorem step (a b u v g l d e x t : F) :
    let f := fun y => gate a b u v (g+y*d) (l+y*e)
    f t = ((1-x)*f 0 + x*f 1) + (t-x)*(f 1-f 0) +
      t*(t-1)*(second a g l d e + (t+1)*third d e) := by
  unfold gate second third
  ring

/--
id: F3648
from: [I0542, F0734, F3647]
keywords: [sumcheck, signed suffix, degree three, aggregation]

With arbitrary suffix weights, all endpoints and the two transmitted
high coefficients can be summed independently.
-/
theorem fold (s : Finset I) (a b u v x t : F) (w g l d e : I → F) :
    let f := fun y => ∑ i ∈ s, w i*gate a b u v (g i+y*d i) (l i+y*e i)
    let k := ∑ i ∈ s, w i*second a (g i) (l i) (d i) (e i)
    let h := ∑ i ∈ s, w i*third (d i) (e i)
    f t = ((1-x)*f 0 + x*f 1) + (t-x)*(f 1-f 0) + t*(t-1)*(k+(t+1)*h) := by
  dsimp only
  simp only [mul_sum,← sum_sub_distrib,← sum_add_distrib]
  apply sum_congr rfl
  intro i _
  have h := step a b u v (g i) (l i) (d i) (e i) x t
  dsimp only at h
  rw [h]
  ring

def wire (x s d k h : F) : F[X] :=
  WeightedRound.wire x s d k + (X^3-X)*C h

/--
id: F3649
from: [I0542, F0729, F0730, F0731, F0738, F3648]
keywords: [degree bound, equality functional, weighted sumcheck, cubic message]

A false incoming weighted evaluation allows only three points of
agreement with a fixed correct cubic, independent of both endpoints.
-/
theorem roots [DecidableEq F] (x s d k h : F) (p : F[X]) (hp : p.natDegree ≤ 3)
    (bad : s ≠ (1-x)*p.eval 0+x*p.eval 1) (accept : Finset F)
    (ok : ∀ t ∈ accept, s+(t-x)*d+t*(t-1)*(k+(t+1)*h) = p.eval t) :
    accept.card ≤ 3 := by
  have n : wire x s d k h - p ≠ 0 := by
    intro eq
    rw [← sub_eq_zero.mp eq] at bad
    apply bad
    simp [wire,WeightedRound.functional]
  have deg : (wire x s d k h).natDegree ≤ 3 := by
    apply (natDegree_add_le ..).trans
    refine max_le ((WeightedRound.degreeBound ..).trans (by decide)) ?_
    apply natDegree_mul_le.trans
    rw [natDegree_C,add_zero]
    exact (natDegree_sub_le ..).trans (max_le (by simp) (by simp))
  refine (card_le_card (t := (wire x s d k h - p).roots.toFinset) ?_).trans
    ((Multiset.toFinset_card_le _).trans ((card_roots' _).trans
      ((natDegree_sub_le _ _).trans (max_le deg hp))))
  intro t ht
  apply Multiset.mem_toFinset.mpr
  apply (mem_roots n).mpr
  change (wire x s d k h - p).eval t = 0
  rw [eval_sub,← ok t ht]
  simp only [wire,eval_add,eval_mul,eval_sub,eval_pow,eval_C,eval_X,
    WeightedRound.evalWire,WeightedRound.update]
  ring

/--
id: F3650
from: [I0542, F3001, F3648]
keywords: [communication, degree three, cubic sumcheck, full fraction edges]

With four words per interior edge the cubic comparison adds one
field word per leaf coordinate over either quadratic alternative.
-/
theorem words (b : ℕ) (hb : 2 ≤ b) :
    let common := 4 + ∑ d ∈ range (b-1), (2*(d+1)-1+4)
    let control := common + (2*(b-1)-1+4)
    let cubic := common + (3*b-1+2)
    cubic = control+b ∧ cubic = b*b+5*b+2 := by
  have h := PoleCache.wire b hb
  dsimp only at h ⊢
  omega

end
end Akita.ProbeRound
