import Akita.PackedDivision
import Mathlib.Logic.Equiv.Fin.Basic

/-! I0475. A divisor can vary across the preserved residue classes of
one coefficient word when the multiplier lives in the monomial subring. -/
namespace Akita.OrbitDivisor
open Finset Polynomial
open PackedDivision WeakDivision
noncomputable section
variable {n h p q : ℕ} {R : Type*} [CommRing R]

abbrev Lanes (n h : ℕ) := Fin h → Fin n → ℤ
def interleave (v : Lanes n h) (j : Fin (n*h)) : ℤ :=
  let i := finProdFinEquiv.symm j
  v i.2 i.1

/--
id: F3254
from: [I0475, F0381, F0382, F0383, E03369]
keywords: [coefficient packing, residue class, subring, bit permutation, interleaving]

The ambient word has the original coefficient at k+h·i. -/
theorem slot (v : Lanes n h) (k : Fin h) (i : Fin n) :
    interleave v (finProdFinEquiv (i,k)) = v k i := by
  simp only [interleave,Equiv.symm_apply_apply]

/--
id: F3255
from: [I0475, F3235, F3254, E03369]
keywords: [Akita, subring embedding, polynomial expansion, coefficient packing]

A packed polynomial is the sum over residue classes evaluated in the
smaller variable, each shifted to its own residue. -/
theorem split (w : R) (v : Lanes n h) :
    PackedDivision.read w (interleave v) = ∑ k : Fin h, w^k.val * PackedDivision.read (w^h) (v k) := by
  unfold PackedDivision.read
  rw [← Equiv.sum_comp finProdFinEquiv, Fintype.sum_prod_type, sum_comm]
  apply sum_congr rfl
  intro k _
  rw [mul_sum]
  apply sum_congr rfl
  intro i _
  rw [slot]
  change (v k i:R) * w^(k.val+h*i.val) = _
  rw [pow_add,pow_mul]
  ring

/--
id: F3256
from: [I0475, F0385, F0386, F3235, F3255, E03369]
keywords: [negacyclic ring, restricted multiplier, coefficient orbits, signed rotation]

One multiplication in the ambient ring acts by the smaller convolution
independently on each residue class. -/
theorem action [NeZero n] (w : R) (hw : w^(n*h) = -1) (a : Fin n → ℤ) (v : Lanes n h) :
    PackedDivision.read (w^h) a * PackedDivision.read w (interleave v) =
    PackedDivision.read w (interleave (fun k => conv a (v k))) := by
  have rel : (w^h)^n = -1 := by rw [←pow_mul, Nat.mul_comm h,hw]
  rw [split,split,mul_sum]
  apply sum_congr rfl
  intro k _
  rw [product _ rel]
  ring

private theorem view (p : ℕ) (a : Fin n → ℤ) :
    WeakDivision.image p a = PackedDivision.read (AdjoinRoot.root (WeakDivision.neg p n)) a := by
  simp [WeakDivision.image, OrbitProjection.side, PackedDivision.read, map_sum, AdjoinRoot.mk_X]

def embedded (p h : ℕ) (a : Fin n → ℤ) : block p (n*h) :=
  PackedDivision.read ((AdjoinRoot.root (WeakDivision.neg p (n*h)))^h) a

/--
id: F3257
from: [I0475, F3199, F3237, F3254, F3256, E03369]
keywords: [weak opening, subring action, source projection, orbit restriction, short product]

The ambient weak equation projects to a genuine small-word weak
equation for every k, without finding the multiplier algorithmically. -/
theorem restrict [NeZero n] [Fact p.Prime] (a : Fin n → ℤ) (v z : Lanes n h)
    (weak : embedded p h a * WeakDivision.image p (interleave v) =
        WeakDivision.image p (interleave z)) (k : Fin h) :
    WeakDivision.image p a * WeakDivision.image p (v k) = WeakDivision.image p (z k) := by
  let t := AdjoinRoot.root (WeakDivision.neg p (n*h))
  have power : t^(n*h) = -1 := by
    have b := AdjoinRoot.mk_self (f:=WeakDivision.neg p (n*h))
    rw [show WeakDivision.neg p (n*h) = X^(n*h) + 1 from rfl, map_add, map_pow,
      map_one, AdjoinRoot.mk_X] at b
    exact eq_neg_of_add_eq_zero_left b
  let c : Lanes n h := fun k => conv a (v k)
  have eq : WeakDivision.image p (interleave c) = WeakDivision.image p (interleave z) := by
    rw [← weak, view,view]
    exact (action t power a v).symm
  have diff : WeakDivision.image p (fun j => interleave c j - interleave z j) = 0 := by
    rw [view]
    rw [view,view] at eq
    simp only [PackedDivision.read,Int.cast_sub,sub_mul,sum_sub_distrib]
    exact sub_eq_zero.mpr eq
  rw [← multiply, view, view]
  unfold PackedDivision.read
  apply sum_congr rfl
  intro i _
  have d := decode _ diff (finProdFinEquiv (i,k))
  rw [slot, slot] at d
  have e := (CharP.intCast_eq_zero_iff (ZMod p) p _).mpr d
  have f : (c k i:ZMod p) = (z k i:ZMod p) := sub_eq_zero.mp (by simpa using e)
  have g := congrArg (algebraMap (ZMod p) (block p n)) f
  simp only [map_intCast] at g
  exact congrArg (fun u : block p n => u * (AdjoinRoot.root (WeakDivision.neg p n)) ^ i.val) g

/--
id: F3258
from: [I0475, F3240, F3245, F3257, E03369, E03370]
keywords: [row denominator, quotient integrality, variable prime, signed source, weak extraction]

Pick any one orbit and use only its own prime and its own numerator.
The original weak product is on the full interleaved vector. -/
theorem divide [Fact p.Prime] [Fact q.Prime] (d : ℕ)
    (a b : Fin (2^(d+1)+2^(d+1)) → ℤ) (v z : Lanes (2^(d+1)+2^(d+1)) h)
    (K T B : ℤ) (ht : 0 ≤ T)
    (mod8 : ∃ t, q = 5+8*t) (hn : ¬q ∣ 2^(d+3)) (r : ZMod q) (hr : r^2 = -1)
    (ne : a ≠ 0) (ha : ∑ i, |a i| ≤ K) (hb : ∀ i, |b i| ≤ T)
    (k : Fin h) (hz : ∀ i, |z k i| ≤ B) (large : K^2 < (q:ℤ))
    (room : K*T+(q:ℤ)*B < (p:ℤ))
    (weak : embedded p h a * WeakDivision.image p (interleave v) =
        WeakDivision.image p (interleave z))
    (scale : ∀ i, (b i:ZMod p) = (q:ZMod p) * (v k i:ZMod p)) :
    ∀ i, (q:ℤ) ∣ b i := by
  apply PackedDivision.clear d a b (z k) (WeakDivision.image p (v k)) K T B ht
    mod8 hn r hr ne ha hb hz large room (restrict a v z weak k)
  rw [view, view, PackedDivision.read, PackedDivision.read, mul_sum]
  apply sum_congr rfl
  intro i _
  have g := congrArg (algebraMap (ZMod p) (block p (2^(d+1)+2^(d+1)))) (scale i)
  simp only [map_intCast,map_natCast,map_mul] at g
  rw [g,mul_assoc]

end
end Akita.OrbitDivisor
