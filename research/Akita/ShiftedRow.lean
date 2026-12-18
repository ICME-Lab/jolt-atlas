import Akita.FinePrefix

/-! I0646. Signed row offsets for the wide normalized direction. -/
namespace Akita.ShiftedRow
open Finset SquaredRadius
variable {n : ℕ}

abbrev Axis := Option (Fin 12)
def sign (v : ℤ) : ℤ := if v < 0 then -1 else 1
def basis (j : Axis) (i : Fin n) : ℤ :=
  match j with
  | none => 1
  | some k => if i.val.testBit k.val then -1 else 1
def expand (w : Axis → ℤ) (i : Fin n) := ∑ j, w j * basis j i

/--
id: F4430
from: [I0646, F4424]
keywords: [wide normalization, Q10, exact energy, direction coordinate]

Every direction at the 4B energy limit fits within this signed cap.
-/
theorem peak (h : Vec n) (cap : energy h ≤ 2686977279) (i : Fin n) : |h i| ≤ 51836 := by
  have s := (single_le_sum (f:=fun j => (h j)^2) (fun _ _ => sq_nonneg _) (mem_univ i)).trans cap
  by_contra! bad
  have m := pow_le_pow_left₀ (by norm_num : (0:ℤ) ≤ 51837) (show 51837 ≤ |h i| by omega) 2
  rw [sq_abs] at m
  omega

/--
id: F4431
from: [I0646]
keywords: [index bits, binary separation, sign mask]

The constant sign or one index bit matches two prescribed signs up
to one global sign. The two indices need not share the same tile.
-/
theorem separate (hn : n ≤ 4096) (i j : Fin n) (ne : i ≠ j) (x y : ℤ) :
    ∃ k : Axis, ∃ a : ℤ, (a = -1 ∨ a = 1) ∧
      a * basis k i = sign x ∧ a * basis k j = sign y := by
  by_cases same : sign x = sign y
  · exact ⟨none, sign x, by unfold sign; split <;> simp, by simp [basis], by simp [basis,same]⟩
  have sep : ∃ k : Fin 12, i.val.testBit k.val ≠ j.val.testBit k.val := by
    by_contra! h
    apply ne
    apply Fin.ext
    apply Nat.eq_of_testBit_eq
    intro k
    by_cases hk : k < 12
    · exact h ⟨k,hk⟩
    have le : (2:ℕ)^12 ≤ (2:ℕ)^k :=
      Nat.pow_le_pow_right (by decide) (show 12 ≤ k by omega)
    rw [Nat.testBit_lt_two_pow (i.isLt.trans_le (hn.trans le)),
        Nat.testBit_lt_two_pow (j.isLt.trans_le (hn.trans le))]
  obtain ⟨k,hk⟩ := sep
  refine ⟨some k,sign x*basis (some k) i,?_⟩
  unfold sign at same ⊢
  cases a : i.val.testBit k.val <;> cases b : j.val.testBit k.val <;>
    simp [basis,a,b] at hk ⊢ <;> split_ifs at * <;> omega

/--
id: F4432
from: [I0646, F4430]
keywords: [Euclidean ball, large coordinates, affine mask, third entry]

Given a largest magnitude and a second entry beyond twice the
signed radius minus the peak, every remaining entry is below that
threshold. The threshold depends on the largest entry alone.
-/
theorem third (h : Vec n) (cap : energy h ≤ 2686977279) (i j k : Fin n)
    (ij : i ≠ j) (ik : i ≠ k) (jk : j ≠ k)
    (large : 65534 - |h i| < |h j|) : |h k| ≤ 65534 - |h i| := by
  have all : (h i)^2+(h j)^2+(h k)^2 ≤ 2686977279 := by
    have s := (sum_le_sum_of_subset_of_nonneg (f:=fun r => (h r)^2)
      (subset_univ ({i,j,k} : Finset (Fin n))) (fun r _ _ => sq_nonneg _)).trans cap
    simpa [ij,ik,jk,add_assoc] using s
  by_contra! bad
  have nn : 0 ≤ 65534 - |h i| := by have := peak h cap i; omega
  have u := pow_le_pow_left₀ nn large.le 2
  have v := pow_le_pow_left₀ nn bad.le 2
  rw [sq_abs] at u v
  have e : (|h i|)^2 = (h i)^2 := sq_abs _
  linarith only [u,v,e,all,sq_nonneg (3*|h i|-131068)]

/--
id: F4433
from: [I0646]
keywords: [signed residual, row offset, positive and negative extremes]

Subtracting a matching sign works on a large coordinate. Either
sign works on each of the other coordinates.
-/
theorem small (x M a : ℤ) (lo : 32767 ≤ M) (hi : M ≤ 51836) (bound : |x| ≤ M)
    (unit : a = -1 ∨ a = 1) (hit : 65534-M < |x| → a=sign x) :
    |x-(M-32767)*a| ≤ 32767 := by
  rw [abs_le]
  unfold sign at hit
  by_cases neg : x < 0
  · rw [abs_of_neg neg] at bound hit
    rw [if_pos neg] at hit
    rcases unit with rfl|rfl <;> simp only [mul_neg,mul_one] <;> omega
  rw [abs_of_nonneg (le_of_not_gt neg)] at bound hit
  rw [if_neg neg] at hit
  rcases unit with rfl|rfl <;> simp only [mul_neg,mul_one] <;> omega

/--
id: F4434
from: [I0646, F4430, F4431, F4432, F4433]
keywords: [signed word, affine basis, complete row, index bit]

A full Q10 row admits a signed low word per coordinate and thirteen
signed coefficients. An honest encoding needs at most one nonzero
coefficient. The reader need not test sparsity.
-/
theorem encode (h : Vec n) (pos : 0 < n) (hn : n ≤ 4096) (cap : energy h ≤ 2686977279) :
    ∃ w : Axis → ℤ, (∀ j, |w j| ≤ 19069) ∧
      (∀ i : Fin n, |h i-expand w i| ≤ 32767) ∧
      ∃ k, ∀ j, j ≠ k → w j=0 := by
  have nonempty : (univ : Finset (Fin n)).Nonempty := ⟨⟨0,pos⟩,mem_univ _⟩
  obtain ⟨i,_,top⟩ := exists_max_image univ (fun j => |h j|) nonempty
  have bound (j) : |h j| ≤ |h i| := top j (mem_univ _)
  have hi := peak h cap i
  by_cases ok : |h i| ≤ 32767
  · refine ⟨fun _ => 0,by simp,?_,none,by simp⟩
    intro j
    simpa [expand] using (bound j).trans ok
  have choose : ∃ k : Axis, ∃ a : ℤ, (a = -1 ∨ a = 1) ∧
      ∀ j, 65534 - |h i| < |h j| → a*basis k j=sign (h j) := by
    by_cases big : ∃ j, i ≠ j ∧ 65534 - |h i| < |h j|
    · obtain ⟨j,ne,large⟩ := big
      obtain ⟨k,a,unit,l,r⟩ := separate hn i j ne (h i) (h j)
      refine ⟨k,a,unit,?_⟩
      intro t wide
      by_cases it : i=t
      · rwa [← it]
      by_cases jt : j=t
      · rwa [← jt]
      exact False.elim (wide.not_ge (third h cap i j t ne it jt large))
    refine ⟨none,sign (h i),by unfold sign; split <;> simp,?_⟩
    intro t wide
    have eq : i=t := by by_contra ne; exact big ⟨t,ne,wide⟩
    simp [← eq,basis]
  obtain ⟨k,a,unit,hit⟩ := choose
  let w := fun j : Axis => if j=k then (|h i|-32767)*a else 0
  refine ⟨w,?_,?_,k,fun j ne => by simp [w,ne]⟩
  · intro j
    unfold w
    split
    · rw [abs_le]
      rcases unit with rfl|rfl <;> simp only [mul_neg,mul_one] <;> omega
    · norm_num
  intro j
  have eq : expand w j = (|h i|-32767)*(a*basis k j) := by
    simp [expand,w,ite_mul,mul_assoc]
  rw [eq]
  apply small _ _ _ (by omega) hi (bound j) _ (hit j)
  cases k <;> rcases unit with rfl|rfl <;> simp [basis]

/--
id: F4435
from: [I0646, F3197]
keywords: [signed basis, norm lift, arbitrary witness, energy first]

Even a dense choice of signed offsets permits the energy to be
recovered first. Its checked cap then implies the premise for the
local prefix lift, without assuming any bound on the actual update.
-/
theorem decode (h l : Vec n) (w : Axis → ℤ) (hn : n ≤ 2560)
    (hl : ∀ i, |l i| ≤ 32768) (hw : ∀ j, |w j| ≤ 32768)
    (eq : ∀ i, h i=l i+expand w i) (s : ℤ) (hs : 0 ≤ s ∧ s ≤ 2^32)
    (modular : (energy h:WideDirection.Z) = (s:WideDirection.Z)) :
    energy h=s ∧ ∀ i, |h i| ≤ 65536 := by
  have size (i : Fin n) : |h i| ≤ 458752 := by
    have each (k : Axis) : |w k*basis k i| ≤ 32768 := by
      have e : |basis k i|=1 := by
        cases k <;> simp [basis]
        split <;> simp
      rw [abs_mul,e,mul_one]
      exact hw k
    have lim := (abs_sum_le_sum_abs _ _).trans (sum_le_sum (s:=univ) fun k _ => each k)
    have m : |expand w i| ≤ 425984 := by
      simpa [expand,Axis,Fintype.card_option] using lim
    rw [eq i]
    exact (abs_add_le ..).trans (add_le_add (hl i) m)
  have cap : |energy h| ≤ 2^50 := by
    rw [abs_of_nonneg (show 0 ≤ energy h from sum_nonneg fun _ _ => sq_nonneg _)]
    have u := sum_le_sum (s:=univ) fun i _ => pow_le_pow_left₀ (abs_nonneg _) (size i) 2
    simp only [sq_abs,sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul] at u
    unfold energy
    omega
  have e : energy h=s := by
    simpa using (WeakDivision.integer (P:=RoundTie.P) 1 _ _ _ _
      (show |s| ≤ 2^32 by rw [abs_of_nonneg hs.1]; exact hs.2) cap (by norm_num [RoundTie.P]) (by simpa using modular))
  refine ⟨e,?_⟩
  intro i
  have b : (h i)^2 ≤ 2^32 :=
    (single_le_sum (f:=fun j => (h j)^2) (fun _ _ => sq_nonneg _) (mem_univ i)).trans (e.le.trans hs.2)
  by_contra! no
  have big := pow_le_pow_left₀ (by norm_num : (0:ℤ) ≤ 65537) (show 65537 ≤ |h i| by omega) 2
  rw [sq_abs] at big
  omega

/--
id: F4436
from: [I0646]
keywords: [linear projection, offset basis, signed direction, arbitrary weight]

Each coefficient has a public scalar at a fixed read point. Use the
decoded coordinates inside nonlinear terms before projecting them.
-/
theorem read {K : Type} [CommRing K] (p : Fin n → K) (l : Fin n → K)
    (w : Axis → K) (b : Axis → Fin n → K) :
    ∑ i, p i * (l i+∑ j, w j*b j i) =
      ∑ i, p i*l i + ∑ j, w j*(∑ i, p i*b j i) := by
  simp only [mul_add,mul_sum,sum_add_distrib]
  congr 1
  rw [sum_comm]
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

/--
id: F4437
from: [I0646]
keywords: [constant offset, common interval, row span, signed word]

Using the entire signed interval, one common offset works exactly up
to width 65535. The assumed cap also keeps the offset itself short.
-/
theorem constant (a b : ℤ) (lo : -51836 ≤ a) (hi : b ≤ 51836) :
    (∃ t : ℤ, |t| ≤ 19069 ∧ -32768 ≤ a-t ∧ b-t ≤ 32767) ↔ b-a ≤ 65535 := by
  constructor
  · rintro ⟨t,_,u,v⟩
    omega
  intro span
  refine ⟨max (-19069) (b-32767),?_⟩
  rw [abs_le]
  omega

/--
id: F4438
from: [I0646, F4437]
keywords: [span obstruction, index bit, 4B, direction capacity]

Both signs on two different sites are affordable at the 4B budget.
If their magnitudes are 35000, a single active sign needs the
prescribed relative orientation to fit the low word.
-/
theorem pair (a b t : ℤ) (ua : a=1 ∨ a= -1) (ub : b=1 ∨ b= -1) :
    2*(35000:ℤ)^2 ≤ 2686977279 ∧
    (|35000-t*a| ≤ 32768 → |35000-t*b| ≤ 32768 → a=b) ∧
    (|35000-t*a| ≤ 32768 → |-35000-t*b| ≤ 32768 → a≠b) := by
  refine ⟨by norm_num,?_,?_⟩ <;>
    intro l r <;> rw [abs_le] at l r <;>
    rcases ua with rfl|rfl <;> rcases ub with rfl|rfl <;>
    simp only [mul_neg,mul_one] at l r <;> omega

/--
id: F4439
from: [I0646, F4431, F4438]
keywords: [sign dictionary, cardinality, pair separation, one coefficient]

Any dictionary realizing both relative signs on every pair has at
least thirteen members. Quotient the sign profile at each site by
its first bit. Those shortened profiles have to be distinct.
-/
theorem minimum {m : ℕ} (b : Option (Fin m) → Fin 2560 → Bool)
    (sep : ∀ i j, i ≠ j → (∃ k, b k i = b k j) ∧ (∃ k, b k i ≠ b k j)) :
    12 ≤ m := by
  let p := fun (i : Fin 2560) (r : Fin m) => b (some r) i == b none i
  have inj : Function.Injective p := by
    intro i j eq
    by_contra different
    obtain ⟨⟨s,hs⟩,⟨t,ht⟩⟩ := sep i j different
    by_cases first : b none i = b none j
    · cases t with
      | none => contradiction
      | some t =>
        have e := congrFun eq t
        unfold p at e
        rw [first] at e
        cases a : b (some t) i <;> cases c : b (some t) j <;> cases d : b none j <;>
          simp [a,c,d] at e ht
    cases s with
    | none => contradiction
    | some s =>
      have e := congrFun eq s
      unfold p at e
      rw [hs] at e
      cases a : b none i <;> cases c : b none j <;> cases d : b (some s) j <;>
        simp [a,c,d] at e first
  have count : 2560 ≤ (2:ℕ)^m := by
    simpa [Fintype.card_fun] using Fintype.card_le_of_injective p inj
  by_contra! bad
  have low : (2:ℕ)^m ≤ 2^11 := Nat.pow_le_pow_right (by decide) (by omega)
  omega

end Akita.ShiftedRow
