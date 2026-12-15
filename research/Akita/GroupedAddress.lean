import Akita.CausalMaverick
import Akita.WeightedRound
import Akita.BitCells

/-! I0276. Push corrections to both endpoints before reducing
physical key coordinates. The application supplies any fixed map
from query heads to groups, including uneven head multiplicities. -/
namespace Akita.GroupedAddress
open Finset
noncomputable section
section Concrete
variable {I J R : Type*} [CommRing R]

/-- Position p i gets the selected term. Position q i gets the
unselected term. Multiple rows can have either address. -/
def send [Fintype I] [DecidableEq J] (p q : I → J) (r s b : I → R) (j : J) :=
  ∑ i, ((if p i = j then r i+s i*b i else 0) - (if q i = j then s i*b i else 0))

/--
id: F1845
from: [I0276, I0166, F0693, F0857, E02241, E02245]
keywords: [scatter add, selected key, diagonal swap, grouped query attention]

The edge updates give the original selected read even for repeated
addresses, a tied diagonal or many query heads using one KV head. -/
theorem transpose [Fintype I] [Fintype J] [DecidableEq J] (p q : I → J)
    (r s b : I → R) (x : J → R) :
    ∑ j, send p q r s b j * x j =
    ∑ i, SelectedKeys.selected (r i) (s i) (b i) (x (p i)) (x (q i)) := by
  unfold send SelectedKeys.selected
  simp only [sum_mul,sub_mul,ite_mul,zero_mul]
  rw [sum_comm]
  exact sum_congr rfl fun i _ => by rw [sum_sub_distrib]; simp; ring

/--
id: F1846
from: [I0276, F1845, E02241]
keywords: [key terminal, shared head, correction weight, multilinear extension]

Apply exactly the same map to the public key evaluation vector. The
self term needs no extra evaluation of a hidden key or value. -/
theorem terminal [Fintype I] [Fintype J] [DecidableEq J] (p q : I → J)
    (r s b : I → R) (a : J → R) :
    ∑ j, send p q r s b j * a j = ∑ i,
      (r i*a (p i) + s i*(a (p i)*b i) - (s i*a (q i))*b i) := by
  rw [transpose]
  exact sum_congr rfl fun i _ => by unfold SelectedKeys.selected; ring

/--
id: F1847
from: [I0276, E02245]
keywords: [grouped query attention, head contraction, common channel]

Each group's contribution can be computed before replication. No
particular order, surjectivity or power of two is assumed for the map. -/
theorem heads [Fintype I] [Fintype J] [DecidableEq J] (g : I → J)
    (t : I → R) (x : J → R) :
    ∑ i, t i*x (g i) = ∑ j, (∑ i, if g i = j then t i else 0)*x j := by
  simp only [sum_mul,ite_mul,zero_mul]
  rw [sum_comm (s:=univ) (t:=univ) (f:=fun j i => if g i=j then t i*x j else 0)]
  simp

def weight (t a b : R) := (1-t)*a + t*b

/--
id: F1848
from: [I0276, F0862, E02185]
keywords: [weighted equality, affine factor, selector bit]

Fuse public factors on each Boolean setting of the hidden bit. -/
theorem boolean (u : Bool) (a b c d : R) :
    let p := SelectedKeys.bit u
    weight p (a*c) (b*d) = weight p a b * weight p c d := by
  cases u <;> simp [SelectedKeys.bit,weight]

/--
id: F1849
from: [I0276, F1848]
keywords: [rank one, address, pointwise product, weighted selector]

The pointwise product of two separable weight vectors is separable.
This property is used on the address cube before extending in rows. -/
theorem fuse [Fintype I] (u : I → Bool) (a b c d : I → R) :
    (∏ i, weight (SelectedKeys.bit (u i)) (a i*c i) (b i*d i)) =
    (∏ i, weight (SelectedKeys.bit (u i)) (a i) (b i)) *
    (∏ i, weight (SelectedKeys.bit (u i)) (c i) (d i)) := by
  rw [← prod_mul_distrib]
  exact prod_congr rfl fun i _ => boolean ..

/--
id: F1850
from: [I0276, F1848]
keywords: [non-Boolean point, interpolation, product correction]

Interpolation after multiplying and multiplication after interpolation
differ by a single bit correction. -/
theorem correction (u a b c d : R) :
    weight u (a*c) (b*d) - weight u a b * weight u c d =
    u*(1-u)*(b-a)*(d-c) := by
  unfold weight
  ring

/--
id: F1851
from: [I0276, E02246]
keywords: [diagonal coefficient, bilinear projection, one scatter]

A new draw can instead project two contractions together once
both cross terms have been bound. -/
theorem cross [Fintype I] (k v a d : I → R) (x : R) :
    ∑ i, (k i+x*v i)*(d i+x*a i) = (∑ i, k i*d i) +
      x*(∑ i, (k i*a i+v i*d i)) + x^2*(∑ i, v i*a i) := by
  simp only [mul_sum,← sum_add_distrib]
  exact sum_congr rfl fun _ _ => by ring
end Concrete

open Polynomial
variable {F I : Type*} [Field F] {d : ℕ}

/--
id: F1852
from: [I0276, F1849, F0869]
keywords: [address factors, sumcheck degree, hidden address]

Two arbitrary public endpoints at each bit keep degree at most d.
No division by a public weight or its normalization is required. -/
theorem productDegree (p : Fin d → F[X]) (hp : ∀ i, (p i).natDegree ≤ 1)
    (a b : Fin d → F) :
    (∏ i, weight (p i) (C (a i)) (C (b i))).natDegree ≤ d := by
  refine (natDegree_prod_le ..).trans ?_
  calc
    _ ≤ ∑ _ : Fin d, 1 := by
      refine sum_le_sum fun i _ => (natDegree_add_le ..).trans (max_le ?_ ?_)
      · refine natDegree_mul_le.trans ?_
        have h := natDegree_sub_le (1:F[X]) (p i)
        simp only [natDegree_one] at h
        rw [natDegree_C,add_zero]
        exact h.trans (max_le (by decide) (hp i))
      · exact natDegree_mul_le.trans (by simpa using hp i)
    _ = _ := by simp

/--
id: F1853
from: [I0276, F1846, F1852]
keywords: [address reduction, degree bound, endpoint correction]

Multiply by extended coefficients only after taking their entire
Boolean values, including the known self weight in the last term. -/
theorem edgeDegree (a b ab r s t : F[X]) (ha : a.natDegree ≤ d)
    (hb : b.natDegree ≤ d) (hab : ab.natDegree ≤ d)
    (hr : r.natDegree ≤ 1) (hs : s.natDegree ≤ 1) (ht : t.natDegree ≤ 1) :
    (r*a+s*ab-t*b).natDegree ≤ d+1 := by
  rw [add_comm d 1]
  exact (natDegree_sub_le ..).trans (max_le ((natDegree_add_le ..).trans
    (max_le (natDegree_mul_le.trans (Nat.add_le_add hr ha))
      (natDegree_mul_le.trans (Nat.add_le_add hs hab))))
    (natDegree_mul_le.trans (Nat.add_le_add ht hb)))

/--
id: F1854
from: [I0276, F0865, F0866, F0135, E02244]
keywords: [causal address, counted violation, binary guard]

For Boolean addresses the sum of all future-read flags vanishes
exactly when every selected address is causal. -/
theorem ordered {p : ℕ} [CharP F p] (s : Finset I) (small : s.card < p)
    (v : I → List (Bool × Bool)) :
    (∑ i ∈ s, SelectedKeys.earlier
      ((v i).map (fun x => (SelectedKeys.bit x.1, SelectedKeys.bit x.2))) : F) = 0 ↔
    ∀ i ∈ s, SelectedKeys.number Prod.fst (v i) ≤ SelectedKeys.number Prod.snd (v i) := by
  let y (i : I) : F := SelectedKeys.earlier
      ((v i).map (fun x => (SelectedKeys.bit x.1, SelectedKeys.bit x.2)))
  have h (i : I) (_ : i ∈ s) : y i * (y i - 1) = 0 := by
    unfold y
    rw [SelectedKeys.future]
    split <;> simp
  rw [BitCells.forbidden s small y h]
  simp only [y,SelectedKeys.causal]

/--
id: F1855
from: [I0276, F0135, F1854]
keywords: [guard aggregation, no wrap, padding, one bits]

Index both ordering violations and forbidden bit occurrences in
one set. The entries first have to be shown to be Boolean. -/
theorem flags {p : ℕ} [CharP F p] (s : Finset I) (small : s.card < p)
    (f : I → F) (ok : ∀ i ∈ s, f i = 0 ∨ f i = 1) :
    (∑ i ∈ s, f i) = 0 ↔ ∀ i ∈ s, f i = 0 := by
  apply BitCells.forbidden s small
  intro i hi
  rcases ok i hi with h|h <;> simp [h]

/-- Evaluate a round from its incoming sum, endpoint difference
and the evaluation of the quotient by X(X−1). -/
def advance (s δ q r : F) := s/2+(r-1/2)*δ+r*(r-1)*q

/--
id: F1856
from: [I0276, F0732, E02247]
keywords: [sumcheck carry, difference basis, pending linear read]

The same update works for a quotient of any allowed degree.
An unresolved constant contributes exactly its half in the next claim. -/
theorem shift (a b t r q : F) (two : (2:F) ≠ 0) :
    advance (a+b+t) (b-a) q r = a+r*(b-a)+r*(r-1)*q+t/2 := by
  unfold advance
  field_simp
  ring

def follow (s : F) : List (F × F × F) → F
  | [] => s
  | (δ,q,r)::xs => follow (advance s δ q r) xs

/--
id: F1857
from: [I0276, F1856, E02247]
keywords: [unequal domains, deferred scalar, all challenges]

Use the same transcript, even at Boolean challenge values. A scalar
summand reaches the endpoint with a known power of two denominator. -/
theorem carry (s t : F) (xs : List (F × F × F)) :
    follow (s+t) xs = follow s xs + t/2^xs.length := by
  induction xs generalizing s t with
  | nil => simp [follow]
  | cons x xs ih =>
    rcases x with ⟨δ,q,r⟩
    have h : advance (s+t) δ q r = advance s δ q r + t/2 := by unfold advance; ring
    rw [follow,follow,h,ih,List.length_cons,pow_succ',div_div]

/--
id: F1858
from: [I0276, I0264, E02244, E02245, E02247]
keywords: [payload, grouped KV heads, key domain, independent reader]

At the comparison shape the old key and row reductions have
256 values together. The grouped version uses 214. This excludes
the other reductions and the final Akita opening. -/
theorem maverick :
    16*3+4+16*12+12 = (256:ℕ) ∧ 13*2+2+16*11+10 = (214:ℕ) ∧
    (256-214)*16 = (672:ℕ) ∧ 64*1024 = (65536:ℕ) ∧ 8*1024 = (8192:ℕ) ∧
    11*65536 < RoundTie.P := by decide

/--
id: F1859
from: [I0276, F1852, E02248]
keywords: [layer dependent weights, row extension, public slice]

Use separate products with the same bit polynomials for each public
slice. Public coefficients include the whole layer selector before
extension. Only one factor per bit depends on the hidden address. -/
theorem slices (s : Finset I) (p : Fin d → F[X]) (hp : ∀ i, (p i).natDegree ≤ 1)
    (a b : I → Fin d → F) (r : I → F[X]) (hr : ∀ i ∈ s, (r i).natDegree ≤ 1) :
    (∑ i ∈ s, (∏ j, weight (p j) (C (a i j)) (C (b i j))) * r i).natDegree ≤ d+1 := by
  refine (natDegree_sum_le ..).trans (Finset.sup_le fun i hi => ?_)
  exact natDegree_mul_le.trans (Nat.add_le_add (productDegree p hp (a i) (b i)) (hr i hi))

/--
id: F1860
from: [I0276, F0873, F1859]
keywords: [Qwen3, payload, selected key, grouped layer]

Five layer bits and three KV bits suffice on the physical key
side. Retain the query-head width in the second proof. -/
theorem qwen :
    (1+3*19+2+12*19+2+10)*16 = (4800:ℕ) ∧
    (1+2*18+2+11*19+10)*16 = (4128:ℕ) ∧
    32*8*1024 = (262144:ℕ) ∧ 11*(32*16*1024) < RoundTie.P := by decide

end
end Akita.GroupedAddress
