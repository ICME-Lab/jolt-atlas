import Akita.SmallNorm
import Akita.Carrier

/-! I0472. Coefficient-packed divisibility starting from a single short
multiplied source. The challenge pair is not part of the hypotheses. -/
namespace Akita.PackedDivision
open Finset Polynomial
open WeakDivision
noncomputable section

variable {n m P q : ℕ} {S : Type*} [CommRing S]

def read (w : S) (u : Fin n → ℤ) : S := ∑ i, (u i:S) * w^i.val

def sign (j k : Fin n) (z : ℤ) := if j.val+k.val < n then z else -z

/--
id: F3234
from: [I0472, E03355]
keywords: [negacyclic shift, signed rotation, coefficient packing]

Each wrapped exponent contributes exactly one sign change.
-/
theorem turn [NeZero n] (w : S) (hw : w^n = -1) (j k : Fin n) (z : ℤ) :
    (sign j k z:S)*w^(j+k).val = (z:S)*w^j.val*w^k.val := by
  rw [Fin.val_add, mul_assoc, ←pow_add]
  unfold sign
  split
  · next h => rw [Nat.mod_eq_of_lt h]
  · next h =>
      have e : (j.val+k.val)%n = j.val+k.val-n := by
        rw [Nat.mod_eq_sub_mod (by omega),Nat.mod_eq_of_lt (by omega)]
      have hp : w^(j.val+k.val) = w^(j.val+k.val-n) * w^n := by
        rw [← pow_add, Nat.sub_add_cancel (by omega)]
      rw [e,hp,hw,Int.cast_neg]
      ring

def rotate (j : Fin n) (b : Fin n → ℤ) (i : Fin n) :=
  sign j (i-j) (b (i-j))

def conv (a b : Fin n → ℤ) (i : Fin n) := ∑ j, a j * rotate j b i

/--
id: F3235
from: [I0472, F3234, E03355]
keywords: [negacyclic convolution, integral product, two characteristics]

One and the same integer convolution represents multiplication in
every commutative ring satisfying the power relation.
-/
theorem product [NeZero n] (w : S) (hw : w^n = -1) (a b : Fin n → ℤ) :
    read w (conv a b) = read w a * read w b := by
  have h (j : Fin n) : read w (rotate j b) = w^j.val * read w b := by
    unfold read
    rw [←Equiv.sum_comp (Equiv.addLeft j) (fun i => (rotate j b i:S)*w^i.val), mul_sum]
    apply sum_congr rfl
    intro k _
    simp only [Equiv.coe_addLeft, rotate,add_sub_cancel_left]
    rw [turn w hw]
    ring
  unfold read conv
  simp only [Int.cast_sum, Int.cast_mul, sum_mul]
  rw [sum_comm]
  apply sum_congr rfl
  intro j _
  have e := h j
  unfold read at e
  rw [mul_assoc, ← e, mul_sum]
  apply sum_congr rfl
  intro k _
  ring

/--
id: F3236
from: [I0472, F3196, E03355]
keywords: [negacyclic convolution, coefficient bound, challenge mass]

The convolution has the certified bound at every index.
-/
theorem cost (a b : Fin n → ℤ) (K T : ℤ)
    (ht : 0 ≤ T) (ha : ∑ i, |a i| ≤ K) (hb : ∀ i, |b i| ≤ T) (i : Fin n) :
    |conv a b i| ≤ K*T := by
  apply mass univ a (fun j => rotate j b i) K T ht ha
  intro j _
  simp only [rotate,sign]
  split <;> simpa using hb (i-j)

private theorem view (p : ℕ) (a : Fin n → ℤ) :
    WeakDivision.image p a = read (AdjoinRoot.root (WeakDivision.neg p n)) a := by
  simp [WeakDivision.image, OrbitProjection.side, read, map_sum, AdjoinRoot.mk_X]

private theorem power (p n : ℕ) :
    (AdjoinRoot.root (WeakDivision.neg p n))^n = -1 := by
  have h := AdjoinRoot.mk_self (f:=WeakDivision.neg p n)
  rw [show WeakDivision.neg p n = X^n + 1 from rfl, map_add, map_pow,
    map_one, AdjoinRoot.mk_X] at h
  exact eq_neg_of_add_eq_zero_left h

/--
id: F3237
from: [I0472, F3235]
keywords: [modular image, quotient ring, coefficient product]

The image of the actual integer convolution is the claimed ring product.
-/
theorem multiply [NeZero n] (p : ℕ) (a b : Fin n → ℤ) :
    WeakDivision.image p (conv a b) = WeakDivision.image p a * WeakDivision.image p b := by
  rw [view,view,view]
  exact product _ (power _ _) _ _

/--
id: F3238
from: [I0472, F3199, F3237, E03355]
keywords: [weak opening, scalar equation, product identity, Akita]

Two identities on the decoded committed source imply coefficientwise
congruences for the exact integer convolution.
-/
theorem certificate [NeZero n] [Fact P.Prime] (q : ℕ) (a b z : Fin n → ℤ) (u : block P n)
    (weak : WeakDivision.image P a * u = WeakDivision.image P z)
    (scale : (q:block P n) * u = WeakDivision.image P b) (i : Fin n) :
    (conv a b i:ZMod P) = (q:ZMod P) * (z i:ZMod P) := by
  have c : WeakDivision.image P (conv a b) = (q:block P n) * WeakDivision.image P z := by
    rw [multiply,←scale,←weak]
    ring
  have e : WeakDivision.image P (fun i => conv a b i - (q:ℤ)*z i) = 0 := by
    rw [view,read]
    simp only [Int.cast_sub, Int.cast_mul, Int.cast_natCast, sub_mul, sum_sub_distrib, mul_assoc,
      ←mul_sum]
    rw [view,view,read,read] at c
    exact sub_eq_zero.mpr c
  have h := (CharP.intCast_eq_zero_iff (ZMod P) P _).mpr (decode _ e i)
  push_cast at h
  exact sub_eq_zero.mp h

private theorem pairing (q : ℕ) (a : Fin (m+m) → ℤ) :
    let b : OrbitProjection.Pair m := fun i => (a (Fin.castAdd m i), a (Fin.natAdd m i))
    OrbitProjection.side q a = OrbitProjection.encode q b := by
  simp only [OrbitProjection.side, OrbitProjection.encode, Fin.sum_univ_add, Fin.val_castAdd,
    Fin.val_natAdd, pow_add, mul_sum]
  congr 1
  apply sum_congr rfl
  intro i _
  ring

/--
id: F3239
from: [I0472, F2071, E03332, E03355]
keywords: [arbitrary short multiplier, secondary unit, coefficient packing, prime field]

A nonzero integer representative of small mass suffices at the second
prime. No distributional or actual-pair premise is used.
-/
theorem unit [Fact q.Prime] (d : ℕ) (a : Fin (2^(d+1)+2^(d+1)) → ℤ) (K : ℤ)
    (mod8 : ∃ t, q = 5+8*t) (hn : ¬q ∣ 2^(d+3)) (r : ZMod q) (hr : r^2 = -1)
    (ne : a ≠ 0) (ha : ∑ i, |a i| ≤ K) (room : K^2 < (q:ℤ)) :
    IsUnit (WeakDivision.image q a) := by
  let k := 2^(d+1)
  let b : OrbitProjection.Pair k := fun i => (a (Fin.castAdd k i), a (Fin.natAdd k i))
  have hnz : b ≠ 0 := by
    intro h
    apply ne
    funext i
    refine Fin.addCases (m:=k) (n:=k) (fun j => ?_) (fun j => ?_) i
    · exact congrArg Prod.fst (congrFun h j)
    · exact congrArg Prod.snd (congrFun h j)
  have close : OrbitProjection.Close q b 0 := by
    intro i
    have m : ∑ j : Fin k, (|(b j).1|+|(b j).2|) ≤ K := by
      rw [sum_add_distrib]
      rw [Fin.sum_univ_add] at ha
      exact ha
    have h := (single_le_sum (f:=fun j => |(b j).1|+|(b j).2|)
      (fun _ _ => by positivity) (mem_univ i)).trans m
    have t := pow_le_pow_left₀ (by positivity) h 2
    simp only [Pi.zero_apply,Prod.fst_zero,Prod.snd_zero,sub_zero]
    rw [add_sq, sq_abs, sq_abs] at t
    nlinarith [mul_nonneg (abs_nonneg (b i).1) (abs_nonneg (b i).2)]
  let f := AdjoinRoot.mk (WeakDivision.neg q (k+k))
  have rel : f (X^(2^(d+2))+1) = 0 := by
    rw [show 2^(d+2) = k+k by unfold k; rw [pow_succ, Nat.mul_two]]
    exact AdjoinRoot.mk_self
  have u := OrbitProjection.difference mod8 d hn r hr f rel close hnz
  have z : OrbitProjection.encode q (0:OrbitProjection.Pair k) = 0 := by
    simp [OrbitProjection.encode,OrbitProjection.side]
  rw [z,map_zero,sub_zero] at u
  rw [WeakDivision.image,pairing]
  exact u

/--
id: F3240
from: [I0472, F3200, F3236, F3237, F3238, F3239, E03355]
keywords: [Akita, quotient integrality, coefficient packing, secondary modulus, weak extraction]

Divisibility now follows directly from the two original identities on
one decoded source block and verified magnitude constraints.
-/
theorem clear [Fact P.Prime] [Fact q.Prime] (d : ℕ)
    (a b z : Fin (2^(d+1)+2^(d+1)) → ℤ) (u : block P (2^(d+1)+2^(d+1)))
    (K T B : ℤ) (ht : 0 ≤ T)
    (mod8 : ∃ t, q = 5+8*t) (hn : ¬q ∣ 2^(d+3)) (r : ZMod q) (hr : r^2 = -1)
    (ne : a ≠ 0) (ha : ∑ i, |a i| ≤ K) (hb : ∀ i, |b i| ≤ T)
    (hz : ∀ i, |z i| ≤ B) (large : K^2 < (q:ℤ))
    (room : K*T+(q:ℤ)*B < (P:ℤ))
    (weak : WeakDivision.image P a * u = WeakDivision.image P z)
    (scale : (q:block P (2^(d+1)+2^(d+1))) * u = WeakDivision.image P b) :
    ∀ i, (q:ℤ) ∣ b i := by
  exact WeakDivision.clear b (conv a b) z _ (unit d a K mod8 hn r hr ne ha large)
    (multiply q a b) _ _ (cost a b K T ht ha hb) hz room (certificate q a b z u weak scale)

/--
id: F3241
from: [I0472, F3211, F3235, F3236, F3238, E03355]
keywords: [Akita, dyadic scale, low bits, weak product, signed word]

For the enlarged dyadic design the identical convolution argument
yields original-scale divisibility.
-/
theorem dyadic [Fact P.Prime] (d s k : ℕ) (a b z : Fin (2^d) → ℤ) (u : block P (2^d))
    (K T B : ℤ) (ht : 0 ≤ T)
    (j : Fin (2^d)) (short : a j ≠ 0 ∧ |a j| < (2:ℤ)^s)
    (ha : ∑ i, |a i| ≤ K) (hb : ∀ i, |b i| ≤ T) (hz : ∀ i, |z i| ≤ B)
    (room : K*T+(2:ℤ)^(s+k)*B < (P:ℤ))
    (weak : WeakDivision.image P a * u = WeakDivision.image P z)
    (scale : (2:block P (2^d))^(s+k) * u = WeakDivision.image P b) :
    ∀ i, (2:ℤ)^k ∣ b i := by
  have h : (DyadicLift.x (2^d))^(2^d) = -1 := by
    have hh := AdjoinRoot.mk_self (f:=DyadicLift.neg (2^d))
    rw [show DyadicLift.neg (2^d) = X^(2^d) + 1 from rfl, map_add, map_pow,
      map_one, AdjoinRoot.mk_X] at hh
    exact eq_neg_of_add_eq_zero_left hh
  have repr (y : Fin (2^d) → ℤ) : DyadicLift.word y = read (DyadicLift.x (2^d)) y := by
    simp [DyadicLift.word,DyadicLift.poly,read,DyadicLift.x,map_sum, AdjoinRoot.mk_X]
  have prod : DyadicLift.word (conv a b) = DyadicLift.word a * DyadicLift.word b := by
    rw [repr,repr,repr]
    exact product _ h a b
  refine DyadicLift.clear s k a b (conv a b) z j short prod _ _ (cost a b K T ht ha hb)
    hz room ?_
  intro i
  simpa using certificate (2^(s+k)) a b z u weak (by simpa using scale) i

/--
id: F3242
from: [I0472, F3196, E03329, E03356]
keywords: [signed source, response digits, weak extraction, recomposition, radix]

A single multiplier on the aligned digits implies the required product
on the scalar source, with the full absolute mass of the gadget.
-/
theorem compose {J : Type*} (s : Finset J) (w : J → ℤ) (u : J → block P n)
    (z : J → Fin n → ℤ) (alpha : block P n) (B K : ℤ)
    (pos : 0 ≤ B) (massW : ∑ j ∈ s, |w j| ≤ K)
    (hz : ∀ j ∈ s, ∀ i, |z j i| ≤ B)
    (cert : ∀ j ∈ s, alpha*u j = WeakDivision.image P (z j)) :
    let t := fun i => ∑ j ∈ s, w j*z j i
    alpha * (∑ j ∈ s, (w j:block P n)*u j) = WeakDivision.image P t ∧
    ∀ i, |t i| ≤ K*B := by
  dsimp only
  constructor
  · rw [mul_sum,view,read]
    simp only [Int.cast_sum, Int.cast_mul, sum_mul]
    rw [sum_comm (s:=univ)]
    refine sum_congr rfl fun j hj => ?_
    rw [mul_left_comm,cert j hj,view,read,mul_sum]
    apply sum_congr rfl
    intro i _
    ring
  · intro i
    exact mass s w (fun j => z j i) K B pos massW (fun j hj => hz j hj i)

/--
id: F3243
from: [I0472, F3219, F3221, E03357]
keywords: [adjusted numerator, guarded prime, stride, weak certificate, signed schedule]

Tighten the independent adjusted numerators to fit the wider response
alphabet of the standalone normalization schedules.
-/
theorem tight (N M h a b : ℤ) (hn : |N| < 2^47) (hm : |M| < 2^55)
    (hh : |h| ≤ 127) (ha : 0 ≤ a ∧ a < 239*16777216) (hb : 0 ≤ b ∧ b < 4294639621) :
    |239*N - 4009754621*65536*h - a| < 2^56 ∧
    |M - 4294639621*65536*h - b| < 2^56 ∧
    (102:ℤ)*2^56 + 2^32*1108343775 + 6336569215490719685 = 18446744073709551557 := by
  simp only [abs_lt,abs_le] at *
  omega

/--
id: F3244
from: [I0472, F0049, F3222, F3223, F3233, F3240, E03357]
keywords: [single residual, RMSNorm, concrete modulus, source integrality, Akita]

The single-residual parameters work directly from a weak multiplied
source and a checked ring equation.
-/
theorem small (d : ℕ)
    (a b z : Fin (2^(d+1)+2^(d+1)) → ℤ)
    (u : block 18446744073709551557 (2^(d+1)+2^(d+1)))
    (ne : a ≠ 0) (ha : ∑ i, |a i| ≤ 102) (hb : ∀ i, |b i| ≤ 2^40)
    (hz : ∀ i, |z i| ≤ 1108343775)
    (weak : WeakDivision.image 18446744073709551557 a * u = WeakDivision.image 18446744073709551557 z)
    (scale : 65437 * u = WeakDivision.image 18446744073709551557 b) :
    ∀ i, (65437:ℤ) ∣ b i := by
  letI : Fact (Nat.Prime 18446744073709551557) := ⟨Carrier.prime64⟩
  letI : Fact (Nat.Prime 65437) := ⟨SmallNorm.prime⟩
  have hn : ¬65437 ∣ (2:ℕ)^(d+3) := fun h =>
    (by decide : ¬65437 ∣ (2:ℕ)) (SmallNorm.prime.dvd_of_dvd_pow h)
  have h := clear (q:=65437) d a b z u 102 (2^40) 1108343775 (by decide)
    ⟨8179,by decide⟩ hn 572 SmallNorm.widths.1 ne ha hb hz (by decide) (by decide)
    weak (by norm_num; exact scale)
  simpa only [Nat.cast_ofNat] using h

end
end Akita.PackedDivision
