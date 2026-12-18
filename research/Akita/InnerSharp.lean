import Akita.InnerTie
import Akita.StripOrder

/-! I0698. With a slightly weaker guard the same source exhibits
both erroneous acceptance and loss of the canonical answer. -/
namespace Akita.InnerSharp
open InnerTie InnerScore
open RatioDirection (cert num den)
variable {n : ℕ}

/--
id: F4986
from: [I0684, I0698, F4968, F4982, E04947, E04949]
keywords: [trailing energy, exact tie, integer cap, shared fraction]

The tail is too small to change any other comparison when
R≥3. The first entry is exactly a full half tie.
-/
theorem tail (R : ℤ) (t : Fin n → ℤ) (ht : RatioDirection.norm t=R-2) (i : Fin n) :
    |t i| ≤ R-2 := by
  have s : (t i)^2 ≤ RatioDirection.norm t :=
    Finset.single_le_sum (f:=fun j => (t j)^2) (fun _ _ => sq_nonneg _) (Finset.mem_univ i)
  have := (excess (t i)).1
  omega

/--
id: F4987
from: [I0446, I0684, I0698, F3039, F4982, F4983, F4986, E04947, E04949]
keywords: [canonical partner, full ratio, exact rounding, paired obstruction]

For R≥3 the candidate obtained by incrementing only the first
coordinate is the canonical code, at the common fraction p/q.
-/
theorem partner (R k : ℤ) (t : Fin n → ℤ) (hr : 3≤R) (hk : 0≤k)
    (ht : RatioDirection.norm t=R-2) :
    cert (src R k t) (row R 1 t) R (p R k) (q R) := by
  have ql : 5 ≤ q R := by unfold q; omega
  have pl : 2*R-2 ≤ p R k := by
    have h := mul_le_mul_of_nonneg_left (show 1 ≤ a k by unfold a; omega)
      (show 0 ≤ q R by omega)
    unfold p q at *
    omega
  have hp : 0 < p R k := by omega
  have b := moments R k 1 t ht (Or.inr rfl)
  refine ⟨hp,by omega,by rw [b.1,b.2.1]; ring,funext fun i => ?_⟩
  unfold RatioDirection.code
  rw [RadiusCrossing.nearest _ _ _ hp]
  refine Fin.cases ?_ (fun j => Fin.cases ?_ (fun l => ?_) j) i
  · simp only [src,row,pair,Fin.cons_zero,sub_add_cancel]
    rw [show 2*(q R*(a k*(R-1)+k)-p R k*R)= -p R k by unfold p q a; ring]
    omega
  · simp only [src,row,pair,Fin.cons_zero,Fin.cons_succ]
    rw [show 2*(q R*(a k+k)-p R k*1)=p R k-(q R-3) by unfold p q a; ring]
    unfold q at *
    omega
  · simp only [src,row,pair,Fin.cons_succ]
    rw [show q R*(a k*t l)-p R k*t l=t l by unfold p; ring]
    have := abs_le.mp (tail R t ht l)
    omega

def weak (R k : ℤ) (x h : Fin n → ℤ) :=
  let E := num x h-a k*den R h
  (2*R-2)*|E|<den R h

/--
id: F4988
from: [I0684, I0696, I0698, F4980, F4982, F4983, F4984, F4987, E04947, E04949]
keywords: [same input, loose guard, acceptance reversal, strict one-step failure]

Order 2R−2 admits the same short fraction at both candidates.
The accepted one is incorrect and the rejected one is canonical.
-/
theorem reversal (R k : ℤ) (t : Fin n → ℤ) (hr : 3≤R) (hk : 0≤k)
    (ht : RatioDirection.norm t=R-2) :
    let x := src R k t
    let l := row R 0 t
    let u := row R 1 t
    weak R k x l ∧ weak R k x u ∧
      cells x l (a k) 1 (num x l-a k*den R l) ∧ (¬∃ f g, cert x l R f g) ∧
      (¬ cells x u (a k) 1 (num x u-a k*den R u)) ∧ cert x u R (p R k) (q R) := by
  dsimp only
  obtain ⟨_,l,e⟩ := moments R k 0 t ht (Or.inl rfl)
  obtain ⟨_,u,d⟩ := moments R k 1 t ht (Or.inr rfl)
  unfold weak
  simp only [e,d]
  simp only [l,u,add_zero,abs_neg,abs_of_pos (show 0<R by omega),
    abs_of_pos (show 0<R+1 by omega)]
  refine ⟨?_,?_,(short R k t hk).1,missed R k t (by omega) ht,
    (short R k t hk).2,partner R k t hr hk ht⟩ <;> unfold q <;> linarith

/--
id: F4989
from: [I0684, I0695, I0697, I0698, F4982, F4987, F4988, E04947, E04949]
keywords: [padded direction, scale band, concrete inner obstruction, full input cap]

Both candidates pass the weaker comparison order at the original
width and in the original band. Only five source entries are nonzero.
-/
theorem bandExample :
    ∃ x l u : Fin 1024 → ℤ, (∀ i, |x i| ≤ 2^62) ∧
      RatioBand.band (num x l) (den 8192 l) ∧ RatioBand.band (num x u) (den 8192 u) ∧
      weak 8192 380000000 x l ∧ weak 8192 380000000 x u ∧
      cells x l 760000001 1 (num x l-760000001*den 8192 l) ∧
      (¬∃ f g, cert x l 8192 f g) ∧
      (¬ cells x u 760000001 1 (num x u-760000001*den 8192 u)) ∧
      cert x u 8192 (p 8192 380000000) 16383 := by
  let t : Fin 1022 → ℤ := pair 90 9 (pair 3 0 (fun _ : Fin 1018 => 0))
  have pe {d : ℕ} (y z : ℤ) (r : Fin d → ℤ) :
      RatioDirection.norm (pair y z r)=y^2+(z^2+RatioDirection.norm r) := by
    simp only [RatioDirection.norm,pair,Fin.sum_univ_succ,Fin.cons_zero,Fin.cons_succ]
  have ht : RatioDirection.norm t=8192-2 := by
    unfold t
    rw [pe,pe]
    norm_num [RatioDirection.norm]
  have test := reversal 8192 380000000 t (by decide) (by decide) ht
  obtain ⟨m1,d1,_⟩ := moments 8192 380000000 0 t ht (Or.inl rfl)
  obtain ⟨m2,d2,_⟩ := moments 8192 380000000 1 t ht (Or.inr rfl)
  refine ⟨src 8192 380000000 t,row 8192 0 t,row 8192 1 t,?_,?_,?_,test⟩
  · have b := (StripOrder.honest _ _ _ _ test.2.2.2.2.2
      (by unfold RatioBand.band; decide)).1
    exact fun i => (b i).trans (by decide)
  · rw [m1,d1]; unfold RatioBand.band; decide
  · rw [m2,d2]; unfold RatioBand.band; decide

end Akita.InnerSharp
