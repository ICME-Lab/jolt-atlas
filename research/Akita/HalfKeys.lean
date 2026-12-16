import Akita.WeakPairs

/-! I0531. Pack a whole coefficient word into matches on opposite halves.
The congruence lives in one polynomial factor. The shortness condition
belongs to the multiplied difference and is checked after matching. -/
namespace Akita.HalfKeys
open Finset Polynomial WeakCheckpoint WeakPairs OrbitProjection
noncomputable section
variable {n m k : ℕ}
local instance : Fact (Nat.Prime P) := ⟨Carrier.prime64⟩

def split (a : Fin (m+m) → ℤ) : Pair m :=
  fun i => (a (Fin.castAdd m i), a (Fin.natAdd m i))

private theorem view (a : Fin (m+m) → ℤ) : side P a = encode P (split a) := by
  simp only [split,side,encode,Fin.sum_univ_add,Fin.val_castAdd,Fin.val_natAdd,pow_add,mul_sum]
  congr 1
  exact sum_congr rfl fun i _ => by ring

/--
id: F3569
from: [I0531, I0296, E03725]
keywords: [opposite halves, polynomial factor, fixed key, coefficient matching]

A scalar equality for each opposite pair is a congruence in a factor ring.
-/
theorem projection (r : F) (a : Fin (m+m) → ℤ)
    (h : ∀ i : Fin m, (a (Fin.castAdd m i):F) + r * (a (Fin.natAdd m i):F) = 0) :
    X^m - C r ∣ side P a := by
  let u := side P (fun i => (split a i).2)
  have zero : side P (fun i => (split a i).1) + C r * u = 0 := by
    simp only [u,side,mul_sum,←sum_add_distrib]
    refine sum_eq_zero fun i _ => ?_
    rw [←mul_assoc,←add_mul,←map_mul,←map_add]
    dsimp only [split]
    rw [h i,map_zero,zero_mul]
  rw [view,encode]
  refine ⟨u, ?_⟩
  change _ + X^m*u = _
  rw [eq_neg_of_add_eq_zero_left zero]
  ring

/--
id: F3570
from: [I0531, F3569, E03725]
keywords: [ideal, negacyclic multiplication, quotient ring, weak opening]

The congruence survives any ring multiplier and reduction by the full modulus.
-/
theorem transfer (r : F) (hr : r^2 = -1) (a e : Fin (m+m) → ℤ)
    (g : WeakDivision.block P (m+m))
    (h : X^m - C r ∣ side P a)
    (eq : g * WeakDivision.image P a = WeakDivision.image P e) :
    X^m - C r ∣ side P e := by
  have factor : X^m - C r ∣ WeakDivision.neg P (m+m) := by
    refine ⟨X^m+C r, ?_⟩
    rw [mul_comm,←sq_sub_sq,←pow_mul,←map_pow,hr,map_neg,map_one,Nat.mul_two]
    simp [WeakDivision.neg]
  obtain ⟨t,rfl⟩ := AdjoinRoot.mk_surjective g
  unfold WeakDivision.image at eq
  rw [← map_mul, AdjoinRoot.mk_eq_mk] at eq
  have s := dvd_sub (dvd_mul_of_dvd_right h t) (factor.trans eq)
  simpa using s

/--
id: F3571
from: [I0531, F2069, F3569, F3570, E03725]
keywords: [Gaussian norm, short pair, half factor, lifted zero]

Zero in one factor forces the full multiplied discrepancy to vanish
when the squared norm at every opposite pair is strictly below the prime.
-/
theorem clear (r : F) (hr : r^2 = -1) (hm : 0 < m)
    (a e : Fin (m+m) → ℤ) (g : WeakDivision.block P (m+m))
    (h : ∀ i : Fin m, (a (Fin.castAdd m i):F) + r * (a (Fin.natAdd m i):F) = 0)
    (eq : g * WeakDivision.image P a = WeakDivision.image P e)
    (short : ∀ i : Fin m, e (Fin.castAdd m i)^2 + e (Fin.natAdd m i)^2 < (P:ℤ)) :
    e = 0 := by
  have t := transfer r hr a e g (projection r a h) eq
  rw [view] at t
  have vanish : split e = 0 := by
    by_contra ne
    apply exclude hm r hr (b:=0) (a:=split e) (by simpa [Close,split] using short) ne
    have z : encode P (0 : Pair m) = 0 := by simp [encode,side]
    rwa [z,sub_zero]
  funext j
  refine Fin.addCases (fun i => ?_) (fun i => ?_) j
  · exact congrArg Prod.fst (congrFun vanish i)
  · exact congrArg Prod.snd (congrFun vanish i)

private theorem mixed (K : ℤ) (a : Fin k → Fin n → ℤ) :
    WeakDivision.image P (mix K a) =
      ∑ j, (K:WeakDivision.block P n)^j.val * WeakDivision.image P (a j) := by
  simp only [WeakDivision.image,side,mix,Int.cast_sum,Int.cast_mul,Int.cast_pow,
    map_sum,map_pow,map_mul,map_intCast,sum_mul,mul_assoc,mul_sum]
  exact sum_comm

/--
id: F3572
from: [I0531, F0049, F3199, F3544, F3545, F3546, F3571, E03725]
keywords: [Akita, Gaussian key, radix, tuple compression, coefficient packing, opposite halves]

One match for twice as many scalar values as there are residues.
Each plane uses the complete carrier word. No shortness of the
unmultiplied field source is assumed.
-/
theorem recover (r : F) (hr : r^2 = -1) (hm : 0 < m)
    (K B : ℤ) (hk : 0 < K) (small : B < K)
    (room : 2*(∑ j : Fin k, K^j.val * B)^2 < (P:ℤ))
    (g : WeakDivision.block P (m+m)) (unit : IsUnit g)
    (v : Fin k → Fin (m+m) → F) (u : Fin k → Fin (m+m) → ℤ)
    (h : ∀ j, Scaled g (v j) (u j) B)
    (eq : ∀ i : Fin m, ∑ j, (K:F)^j.val *
        ((v j (Fin.castAdd m i) - (u j (Fin.castAdd m i):F)) +
        r*(v j (Fin.natAdd m i) - (u j (Fin.natAdd m i):F))) = 0) :
    ∀ j i, v j i = (u j i:F) := by
  choose e he rel using h
  let a := mix K (fun j => WeakCheckpoint.repr (v j) - u j)
  have proj (i : Fin m) : (a (Fin.castAdd m i):F) + r*(a (Fin.natAdd m i):F) = 0 := by
    simpa [a,mix,WeakCheckpoint.repr,mul_add,sum_add_distrib,mul_sum,
      mul_left_comm r] using eq i
  have product : g * WeakDivision.image P a = WeakDivision.image P (mix K e) := by
    unfold a
    rw [mixed,mixed,mul_sum]
    exact sum_congr rfl fun j _ => by rw [mul_left_comm g,rel]
  have bound (i) : (mix K e i)^2 ≤ (∑ j : Fin k, K^j.val * B)^2 := by
    rw [← sq_abs]
    apply pow_le_pow_left₀ (abs_nonneg _)
    apply (abs_sum_le_sum_abs _ _).trans
    refine sum_le_sum fun t _ => ?_
    rw [abs_mul,abs_of_nonneg (pow_nonneg hk.le _)]
    exact mul_le_mul_of_nonneg_left (he t i) (pow_nonneg hk.le _)
  have zero := clear r hr hm a (mix K e) g proj product (fun i => by
    rw [two_mul] at room
    exact lt_of_le_of_lt (add_le_add (bound _) (bound _)) room)
  have z (j) : e j = 0 := by
    funext i
    exact vanish K hk (fun t => e t i) (fun t => (he t i).trans_lt small)
      (congrFun zero i) j
  intro j i
  have image : WeakDivision.image P (WeakCheckpoint.repr (v j) - u j) = 0 := by
    apply unit.mul_right_inj.mp
    rw [rel,z,mul_zero]
    simp [WeakDivision.image,side]
  have d := (CharP.intCast_eq_zero_iff F P _).mpr (WeakDivision.decode _ image i)
  simpa [WeakCheckpoint.repr,sub_eq_zero] using d

/--
id: F3573
from: [I0531, F3572, O0240, E03725]
keywords: [Akita prime, square root, one residue, two residues, four nibbles]

A single residue can carry a pair at the larger signed cap.
Two residues suffice at the four-bit caps in the audited profiles.
-/
theorem prices :
    (2296021864060584341:F)^2 = -1 ∧
    2*(1108343775+255*32768:ℤ)^2 < (P:ℤ) ∧
    (37351:ℤ) < 37352 ∧
    2*(37351+37352*37351:ℤ)^2 < (P:ℤ) := by
  exact ⟨by decide,by decide,by decide,by decide⟩

end
end Akita.HalfKeys
