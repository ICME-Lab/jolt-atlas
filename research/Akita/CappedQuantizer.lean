import Akita.RangePrice

/-! I0678. Signed digits for fixed-mass nonnegative inputs.
The shift for choosing digits and the bias on the result differ. -/
namespace Akita.CappedQuantizer
open Finset UniversalGreedy UniversalAtoms GreedyRadius RangePrice CappedMass
variable {I : Type} [Fintype I]

def decode (z : Triple) := val z.1 z.2.1 z.2.2
noncomputable def residual (x : I → ℝ) (z : I → Triple) (i : I) := x i - decode (z i)
noncomputable def loss (u : I → ℤ) (x : I → ℝ) (d α : ℝ) (z : I → Triple) :=
  ∑ i, (u i : ℝ)*hinge α |residual x z i-d|

def fit (u : I → ℤ) (x : I → ℝ) (C : ℕ) (d α : ℝ) (z : I → Triple) :=
  permitted C z ∧ ∀ y, permitted C y → loss u x d α z ≤ loss u x d α y

def eligible (x : I → ℝ) (C : ℕ) (d α : ℝ) :=
  0 ≤ α ∧ ∃ i j : I, ∃ a b : ℤ, |a| ≤ 576*(C:ℤ) ∧ |b| ≤ 576*(C:ℤ) ∧
    d = ((x i-a)+(x j-b))/2 ∧ α = ((x i-a)-(x j-b))/2

/--
id: F4663
from: [I0678, F2727, F4647, E04776, E04780]
keywords: [code range, digit mass, finite translations, signed radix]

Each possible code value lies in a finite interval known from
the budget, even when the optimum has not been computed yet.
-/
theorem extent (z : I → Triple) (C : ℕ) (hz : permitted C z) (i : I) :
    |decode (z i)| ≤ 576*(C:ℤ) := by
  have h := le_trans (single_le_sum (f:=fun j => (mass (z j).1 (z j).2.1 (z j).2.2).toNat)
    (fun j _ => Nat.zero_le _) (mem_univ i)) hz
  unfold decode GreedyRadius.val
  simp only [mass,abs_eq_max_neg,Int.toNat_le] at h ⊢
  omega

/--
id: F4664
from: [I0678, F4656, F4660, F4661, E04776]
keywords: [free public bias, minimax absolute product, midrange, real bound]

On a nontrivial mass at most half the capacity, the exact minimax
bias test is equivalent to a bound on the difference of two reads.
-/
theorem bias (u : I → ℤ) (w : I → ℝ) (M : ℤ) (H : ℝ) (caps : ∀ i, 0 ≤ u i)
    (lo : 0 < M) (half : 2*M ≤ ∑ i, u i) :
    (∃ b : ℝ, ∀ x, row u M x → |value x w-b| ≤ H) ↔ spread u M w (2*H) := by
  constructor
  · rintro ⟨b,h⟩ x y hx hy
    linarith [(abs_le.mp (h x hx)).2,(abs_le.mp (h y hy)).1]
  · intro h
    obtain ⟨x,y,i,j,hx,hy,order,eq⟩ := tight u w M caps lo half
    have upper' := RangePrice.upper u w M ((w i+w j)/2) ((w i-w j)/2) (by linarith)
    have width := h x y hx hy
    refine ⟨(value x w+value y w)/2,fun a ha => abs_le.mpr ⟨?_,?_⟩⟩
    · linarith [upper' x a hx ha]
    · linarith [upper' a y ha hy]

/--
id: F4665
from: [I0678, F4647, F4648, E04780]
keywords: [equal caps, translated least squares, reusable quantizer, tail loss]

With equal activation caps any square optimum at the translated
target works for all choices of the tail threshold.
-/
theorem uniform [Nonempty I] (x : I → ℝ) (C : ℕ) (d α : ℝ) (z : I → Triple)
    (h : ℤ) (nn : 0 ≤ h)
    (ok : bestSquares (permitted C) (error (fun i => x i-d)) z) :
    fit (fun _ => h) x C d α z := by
  have win := (equivalence _ _ _).mp ok
  refine ⟨win.1,fun y hy => ?_⟩
  unfold loss
  rw [← mul_sum,← mul_sum]
  apply mul_le_mul_of_nonneg_left _ (by exact_mod_cast nn)
  have eq (w : I → Triple) (i : I) : |residual x w i - d| = error (fun j => x j-d) w i := by
    unfold error residual decode
    rw [sub_right_comm]
  simp only [eq]
  exact win.2 _ hy α

/--
id: F4666
from: [I0678, I0409, I0676, F2719, F2726, F4636, F4637, F4639, F4640, E04780]
keywords: [unequal caps, weighted hinge, marginal allocation, exact digit fitting]

For heterogeneous caps, spend successive units according to
weighted hinge improvements. This attains the fixed-price optimum.
-/
theorem weighted [Nonempty I] (u : I → ℤ) (x : I → ℝ) (C : ℕ) (d α : ℝ)
    (caps : ∀ i, 0 ≤ u i) : ∃ z, fit u x C d α z := by
  let r (i : I) (n : ℕ) := rem (x i-d) n
  have nn (i : I) (n : ℕ) : 0 ≤ r i n := by
    unfold r
    cases n <;> simp only [rem,step] <;> positivity
  have path := lipschitz r step nn (fun _ _ => by simp [r,rem])
    (fun a ha => by rw [step,abs_of_nonneg ha]; exact min_le_left ..)
    (fun a b _ _ => stable a b)
  have ch := clipped r path.1 path.2 α
  let f (i : I) (n : ℕ) := (u i:ℝ)*hinge α (r i n)
  let g (i : I) (n : ℕ) := f i n - f i (n+1)
  have sign (i : I) : (0:ℝ) ≤ u i := by exact_mod_cast caps i
  have dec : falls f := fun i n => mul_le_mul_of_nonneg_left (ch.1 i n) (sign i)
  have order : falls g := by
    intro i n
    unfold g f
    rw [← mul_sub,← mul_sub]
    exact mul_le_mul_of_nonneg_left (ch.2 i i _ _ (path.1 i n)) (sign i)
  obtain ⟨n,tot,front⟩ := allocate g order C
  choose a b c amt exactR using fun i => (RadixAtoms.best (x i-d) (n i)).1
  let z (i : I) : Triple := (a i,b i,c i)
  refine ⟨z,(sum_le_sum (s:=univ) fun i _ => Int.toNat_le.mpr (amt i)).trans_eq tot,?_⟩
  intro y hy
  let m (i : I) := (mass (y i).1 (y i).2.1 (y i).2.2).toNat
  have win := optimal g f order dec (fun _ _ _ _ h => h) n m front
    ((show ∑ i, m i ≤ C from hy).trans_eq tot.symm)
  calc
    _ = ∑ i, f i (n i) := by
      refine sum_congr rfl fun i _ => ?_
      unfold f r residual decode
      rw [exactR,sub_right_comm]
    _ ≤ ∑ i, f i (m i) := win
    _ ≤ _ := by
      refine sum_le_sum fun i _ => mul_le_mul_of_nonneg_left ?_ (sign i)
      have h := (RadixAtoms.best (x i-d) (m i)).2 (y i).1 (y i).2.1 (y i).2.2
        (Int.toNat_le.mp le_rfl)
      unfold residual decode
      rw [sub_right_comm]
      exact max_le_max (sub_le_sub_right h α) le_rfl

/--
id: F4667
from: [I0678, F4660, F4661, F4663, F4664, F4666, E04776, E04780]
keywords: [finite candidate search, exact minimax quantization, fixed mass, signed coefficient budget]

A free bias and some affordable code control every input iff one
of finitely many paired prices passes. At a winning pair every
weighted hinge optimum passes, regardless of its tie policy.
-/
theorem criterion [Nonempty I] (u : I → ℤ) (x : I → ℝ) (C : ℕ) (M : ℤ) (H : ℝ)
    (caps : ∀ i, 0 ≤ u i) (lo : 0 < M) (half : 2*M ≤ ∑ i, u i) :
    (∃ z, permitted C z ∧ ∃ b : ℝ,
      ∀ y, row u M y → |value y (residual x z)-b| ≤ H) ↔
    (∃ d α, eligible x C d α ∧ ∀ z, fit u x C d α z →
      widthCost u (residual x z) M d α ≤ 2*H) := by
  constructor
  · rintro ⟨z,hz,ok⟩
    have h := (bias _ _ _ _ caps lo half).mp ok
    let w := residual x z
    obtain ⟨r,s,i,j,hr,hs,ord,eq⟩ := tight u w M caps lo half
    let d := (w i+w j)/2
    let α := (w i-w j)/2
    have bound : widthCost u w M d α ≤ 2*H := eq.symm.trans_le (h r s hr hs)
    refine ⟨d,α,⟨by unfold α; linarith,i,j,decode (z i),decode (z j),extent z C hz i,
      extent z C hz j,rfl,rfl⟩,?_⟩
    intro y hy
    exact (add_le_add (le_refl (2*(M:ℝ)*α)) (hy.2 z hz)).trans bound
  · rintro ⟨d,α,h,win⟩
    obtain ⟨z,hz⟩ := weighted u x C d α caps
    refine ⟨z,hz.1,(bias _ _ _ _ caps lo half).mpr ?_⟩
    exact fun a b ha hb => (RangePrice.upper _ _ _ d α h.1 a b ha hb).trans (win z hz)

end Akita.CappedQuantizer
