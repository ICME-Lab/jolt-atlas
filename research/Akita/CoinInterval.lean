import Akita.CoinCaps

/-! I0703. The two classical conductors locate a consecutive
interval of attainable widths, with an explicit hole on each side. -/
namespace Akita.CoinInterval
open CoinCaps

def start (m k : ℤ) := (m-1)*(k-1)
def stop (m k C R q : ℤ) := cap m k C R q-start m (m*q+k)
variable {m k C R q x u v : ℤ}

/--
id: F5101
from: [I0550, I0703, F3705, F5098, E04998, E05000]
keywords: [Frobenius number, coin problem, signed target, conductor, Bezout identity]

A negative representative of the target puts the first stride
from F3705 in the entire canonical interval starting at zero.
-/
theorem ray (hm : 0<m) (hk : 0<k) (unit : m*u+k*v=1) (h : start m k ≤ x) :
    coin m k x := by
  obtain ⟨a,b,l,r,eq⟩ := CornerStride.choose k (-((-x)%k)) k m u v hk hk unit
  have small := Int.emod_lt_of_pos (-x) hk
  have pos := Int.emod_nonneg (-x) hk.ne'
  have lo : 0≤a := by
    by_contra! t
    linarith only [l,small,mul_le_mul_of_nonneg_left (show a≤-1 by omega) hk.le]
  have hi : a<k := lt_of_mul_lt_mul_left (by linarith only [pos,r] : k*a<k*k) hk.le
  let c := b-(-x)/k
  have exactSum : m*a+k*c=x := by
    unfold c
    linear_combination eq - (Int.emod_add_mul_ediv (-x) k)
  refine ⟨a,c,lo,?_,exactSum⟩
  by_contra! neg
  unfold start at h
  linarith only [h,exactSum,mul_le_mul_of_nonneg_left (show a≤k-1 by omega) hm.le,
    mul_le_mul_of_nonneg_left (show c≤-1 by omega) hk.le]

/--
id: F5102
from: [I0703, F5098, F5101, E04998, E05000]
keywords: [two generators, Frobenius hole, positive multiple, integer target]

The preceding integer is impossible, including the case where
one of the generators equals one.
-/
theorem hole (hm : 0<m) (hk : 0<k) (unit : m*u+k*v=1) :
    ¬coin m k (start m k-1) := by
  intro h
  obtain ⟨a,b,lo,hi,p,e⟩ := trim hm.le hk h
  unfold start at e
  have div : k ∣ a+1 := by
    refine ⟨u*(m-1-b)+v*(a+1),?_⟩
    linear_combination u*e-(a+1)*unit
  have ge := Int.le_of_dvd (by omega : 0<a+1) div
  linarith only [e,mul_nonneg hk.le p,mul_le_mul_of_nonneg_left ge hm.le,hk]

/--
id: F5103
from: [I0703, F5100, F5101, F5102, E04998, E05000]
keywords: [bounded Frobenius interval, two missing ends, all widths, sharp stride]

All intermediate values are attained. Neither endpoint can
be extended by one, irrespective of the chosen strides.
-/
theorem full (hm : 0<m) (hk : 0<k) (unit : m*u+k*v=1)
    (hq : 0≤q) (hc : k-1≤C) (hr : m-1≤R) :
    (∀ t, start m k≤t → t≤stop m k C R q → feasible m k C R q t) ∧
    ¬feasible m k C R q (start m k-1) ∧ ¬feasible m k C R q (stop m k C R q+1) := by
  have g : 0<m*q+k := by positivity
  have inv : m*(u-q*v)+(m*q+k)*v=1 := by linear_combination unit
  unfold stop
  refine ⟨fun t l r => (exactCaps hm hk hq hc hr).mpr
    ⟨ray hm hk unit l,ray hm g inv (by omega)⟩,fun h => hole hm hk unit (distances h).1,?_⟩
  intro h
  have e := (distances h).2
  rw [show cap m k C R q-(cap m k C R q-start m (m*q+k)+1)=start m (m*q+k)-1 by omega] at e
  exact hole hm g inv e

end Akita.CoinInterval
