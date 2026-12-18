import Akita.CornerStride

/-! I0703. The two tails of a bounded sum of two generators.
The upper bound on one coefficient can grow with the other. -/
namespace Akita.CoinCaps

def coin (m k x : ℤ) : Prop := ∃ a b : ℤ, 0≤a ∧ 0≤b ∧ m*a+k*b=x

def feasible (m k C R q x : ℤ) : Prop :=
  ∃ c r : ℤ, 0≤c ∧ c≤C+q*r ∧ 0≤r ∧ r≤R ∧ m*c+k*r=x

def cap (m k C R q : ℤ) := m*C+(m*q+k)*R
variable {m k C R q x : ℤ}

/--
id: F5098
from: [I0545, I0550, I0703, F3669, F3705, E04999]
keywords: [coin representation, Euclidean division, normalized coefficient]

Every sum has a representative whose first coefficient is
strictly smaller than the second generator.
-/
theorem trim (hm : 0≤m) (hk : 0<k) (h : coin m k x) :
    ∃ a b : ℤ, 0≤a ∧ a<k ∧ 0≤b ∧ m*a+k*b=x := by
  obtain ⟨a,b,ha,hb,rfl⟩ := h
  refine ⟨a%k,b+m*(a/k),Int.emod_nonneg _ hk.ne',Int.emod_lt_of_pos _ hk,
    add_nonneg hb (mul_nonneg hm (Int.ediv_nonneg ha hk.le)),?_⟩
  rw [Int.emod_def]
  ring

/--
id: F5099
from: [I0550, I0690, I0703, F3704, F4826, E04998]
keywords: [capacity deficit, reflected generators, two strides, sloping cap]

Both distances to the ends of the budget are nonnegative
combinations. The second pair uses a different generator.
-/
theorem distances (h : feasible m k C R q x) :
    coin m k x ∧ coin m (m*q+k) (cap m k C R q-x) := by
  obtain ⟨c,r,hc,top,hr,hi,rfl⟩ := h
  refine ⟨⟨c,r,hc,hr,rfl⟩,⟨C+q*r-c,R-r,by omega,by omega,?_⟩⟩
  unfold cap
  ring

/--
id: F5100
from: [I0548, I0550, I0703, F3689, F5098, F5099, E04998, E04999]
keywords: [bounded coin problem, two generators, exact feasibility, sloping cap]

The two independent unbounded tests suffice if both caps cover
the respective residue ranges. No coprimality is required.
-/
theorem exactCaps (hm : 0<m) (hk : 0<k) (hq : 0≤q) (hc : k-1≤C) (hr : m-1≤R) :
    feasible m k C R q x ↔ coin m k x ∧ coin m (m*q+k) (cap m k C R q-x) := by
  refine ⟨distances,fun ⟨l,h⟩ => ?_⟩
  obtain ⟨a,b,lo,hi,b0,e⟩ := trim hm.le hk l
  by_cases small : b≤R
  · exact ⟨a,b,lo,by have := mul_nonneg hq b0; omega,b0,small,e⟩
  have flip : coin (m*q+k) m (cap m k C R q-x) := by
    obtain ⟨i,j,u,v,w⟩ := h
    exact ⟨j,i,v,u,by rw [add_comm,w]⟩
  obtain ⟨s,t,s0,s1,t0,f⟩ := trim (by positivity) hm flip
  let r := R-s
  let c := C+q*r-t
  have eq : m*c+k*r=x := by
    unfold c r
    unfold cap at f
    linear_combination -f
  have ac : a≤c := by
    apply le_of_mul_le_mul_left _ hm
    have less := mul_le_mul_of_nonneg_left (show r≤b by unfold r; omega) hk.le
    linarith only [eq,less,e]
  exact ⟨c,r,lo.trans ac,by unfold c; omega,by unfold r; omega,by unfold r; omega,eq⟩

end Akita.CoinCaps
