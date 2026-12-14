import Akita.NormRows
import Akita.Winner
import Akita.DigitTree

/-! I0166. One address is used for the centered score, the swapped
diagonal and the restored contribution. The key and query reductions
reuse the same projections of the original two attention tables. -/
namespace Akita.SelectedKeys
open Finset Readback

variable {n : ℕ} {R : Type*} [CommRing R]

/--
id: F0857
from: [I0166, F0702]
keywords: [diagonal swap, causal attention, tied maximum]

On the mirrored strict prefix the correction vanishes when the winner is the diagonal.
-/
theorem diagonal (i p : Fin n) (hp : p ≤ i) (b k : Fin n → R) :
    (∑ j, if j < i then b j * k (Winner.swapKey i p j) else 0) =
    (∑ j, if j < i then b j * k j else 0) + b p * (k i - k p) := by
  rw [Winner.highRow]
  rcases hp.eq_or_lt with h|h
  · subst p
    simp
  · simp [h]

def selected (x y b u v : R) := x * u + y * b * (u - v)

/--
id: F0858
from: [I0166, F0704, F0705, F0857]
keywords: [maximum score, missing diagonal, value restoration]

Subtracting the two ordinary scans leaves two selections with opposite correction signs.
-/
theorem reads (i p : Fin n) (hp : p ≤ i) (k v b c : Fin n → R) (r s w t : R) :
    r*k p - s*(∑ j, if j < i then b j * k (Winner.swapKey i p j) else 0) +
      w*v p + t*(∑ j, if j < i then c j * v (Winner.swapKey i p j) else 0) =
    -s*(∑ j, if j < i then b j*k j else 0) + t*(∑ j, if j < i then c j*v j else 0) +
    selected r s (b p) (k p) (k i) + selected w (-t) (c p) (v p) (v i) := by
  rw [diagonal i p hp b k, diagonal i p hp c v]
  unfold selected
  ring

def table (k b r s z : R) := k*r + b*(k*s-z)

/--
id: F0859
from: [I0166, F0693, F0703, F0858]
keywords: [Shout, scatter add, selected key, weighted read]

Three scatters serve one selection direction, allowing repeated keys.
-/
theorem push (p : Fin n → Fin n) (k b r s : Fin n → R) :
    (∑ i, selected (r i) (s i) (b (p i)) (k (p i)) (k i)) =
    ∑ j, table (k j) (b j) (scatter r p j) (scatter s p j)
      (scatter (fun i => s i*k i) p j) := by
  calc
    _ = (∑ i, r i*k (p i)) + (∑ i, s i*(b (p i)*k (p i))) -
        ∑ i, s i*k i*b (p i) := by
          rw [← sum_add_distrib, ← sum_sub_distrib]
          exact sum_congr rfl fun _ _ => by unfold selected; ring
    _ = _ := by
      rw [gather p r k, gather p s (fun j => b j*k j), gather p (fun i => s i*k i) b]
      rw [← sum_add_distrib, ← sum_sub_distrib]
      exact sum_congr rfl fun _ _ => by unfold table; ring

def atKey (p : Fin n → Fin n) (z r : Fin n → R) := ∑ j, scatter r p j * z j

/--
id: F0860
from: [I0166, F0693, F0859]
keywords: [query reduction, address equality, selected value]

A key terminal needs only the selected query sum once its two table factors are known.
-/
theorem pull (p : Fin n → Fin n) (k r s z : Fin n → R) (u b : R) :
    table u b (atKey p z r) (atKey p z s) (atKey p z (fun i => s i*k i)) =
    ∑ i, z (p i) * selected (r i) (s i) b u (k i) := by
  unfold table atKey
  rw [← gather p r z, ← gather p s z, ← gather p (fun i => s i*k i) z]
  simp only [mul_sum, ← sum_sub_distrib, ← sum_add_distrib]
  exact sum_congr rfl fun _ _ => by unfold selected; ring

/--
id: F0861
from: [I0166, F0860]
keywords: [grouped-query attention, head weights, multilinear extension]

Absorb the head equality weight into row coefficients before multilinear extension.
-/
theorem absorb (a k b r s z : R) :
    a * table k b r s z = table k b (a*r) (a*s) (a*z) ∧
    a * selected r s b k z = selected (a*r) (a*s) b k z := by
  unfold table selected
  constructor <;> ring

def eqBit (p i : R) := (1-p)*(1-i)+p*i
def bit (p : Bool) : R := if p then 1 else 0

/--
id: F0862
from: [I0166, F0133]
keywords: [one-hot encoding, bit, interpolation]

A binary slot interpolates a key equality weight without an allocated one-hot row.
-/
theorem slot (p : Bool) (r : R) : eqBit (bit p) r = if p then r else 1-r := by
  cases p <;> simp [eqBit,bit]

/--
id: F0863
from: [I0166, F0862]
keywords: [one-hot address, equality polynomial, Boolean vector]

At a Boolean address the product of bit factors selects exactly the key weight.
-/
theorem address {I : Type*} [Fintype I] (p : I → Bool) (b : I → R) :
    (∏ i, eqBit (bit (p i)) (b i)) = ∏ i, if p i then b i else 1-b i := by
  simp_rw [slot]

def earlier : List (R × R) → R
  | [] => 0
  | (p,i)::xs => p*(1-i) + eqBit p i * earlier xs

-- Most significant bit first. Both addresses use the same public length.
def number (side : Bool × Bool → Bool) : List (Bool × Bool) → ℕ
  | [] => 0
  | x::xs => (if side x then 2^xs.length else 0) + number side xs

/--
id: F0864
from: [I0166, F0131]
keywords: [binary encoding, width, integer range]

The binary value is strictly below two to the power of its length.
-/
theorem small (side : Bool × Bool → Bool) (xs : List (Bool × Bool)) :
    number side xs < 2^xs.length := by
  induction xs with
  | nil => simp [number]
  | cons x xs ih =>
    rw [number, List.length_cons,pow_succ]
    split <;> omega

/--
id: F0865
from: [I0166, F0864]
keywords: [first difference, binary comparison, causal attention]

The higher differing bit test flags precisely a key beyond the causal prefix.
-/
theorem future (xs : List (Bool × Bool)) :
    earlier (xs.map (fun x => (bit x.1,bit x.2))) =
      (if number Prod.snd xs < number Prod.fst xs then (1:R) else 0) := by
  induction xs with
  | nil => simp [number,earlier]
  | cons x xs ih =>
    have u := small Prod.fst xs
    have v := small Prod.snd xs
    rcases x with ⟨p,i⟩
    rw [List.map_cons, earlier, ih, number, number]
    cases p <;> cases i <;> simp [bit,eqBit] <;> omega

/--
id: F0866
from: [I0166, F0865]
keywords: [causal mask, future key, index order]

A future address cannot satisfy the bitwise order equation over a nontrivial ring.
-/
theorem causal [Nontrivial R] (xs : List (Bool × Bool)) :
    earlier (xs.map (fun x => (bit x.1,bit x.2))) = (0:R) ↔
      number Prod.fst xs ≤ number Prod.snd xs := by
  rw [future]
  split <;> simp_all [not_lt, not_le]

variable {F : Type*} [Field F]

/--
id: F0867
from: [I0166, F0133]
keywords: [bitness, extension field, Boolean address]

A vanishing bitness error gives a Boolean address even in the extension field.
-/
theorem binary (x : F) : x*(x-1) = 0 ↔ ∃ b : Bool, x = bit b := by
  rw [mul_eq_zero, sub_eq_zero]
  constructor
  · rintro (a|a)
    · exact ⟨false,a⟩
    · exact ⟨true,a⟩
  · rintro ⟨b,h⟩
    cases b <;> simp [h,bit]

open Polynomial
noncomputable section
def charge : List (F[X] × F[X]) → ℕ
  | [] => 0
  | (p,i)::xs => p.natDegree+i.natDegree+charge xs

/--
id: F0868
from: [I0166, F0865]
keywords: [order predicate, polynomial degree, sumcheck]

Each order term spends at most the sum of the individual bit degrees.
-/
theorem orderDegree (xs : List (F[X] × F[X])) :
    (earlier xs).natDegree ≤ charge xs := by
  induction xs with
  | nil => simp [earlier,charge]
  | cons x xs ih =>
    rcases x with ⟨p,i⟩
    have u : (1-p).natDegree ≤ p.natDegree := (natDegree_sub_le _ _).trans (by simp)
    have v : (1-i).natDegree ≤ i.natDegree := (natDegree_sub_le _ _).trans (by simp)
    have e : (eqBit p i).natDegree ≤ p.natDegree + i.natDegree :=
      (natDegree_add_le _ _).trans (max_le (natDegree_mul_le.trans (Nat.add_le_add u v))
        natDegree_mul_le)
    rw [earlier,charge]
    exact (natDegree_add_le _ _).trans (max_le
      (natDegree_mul_le.trans ((Nat.add_le_add_left v _).trans (Nat.le_add_right _ _)))
      (natDegree_mul_le.trans (Nat.add_le_add e ih)))

/--
id: F0869
from: [I0166, F0104, F0863]
keywords: [address equality, degree bound, univariate polynomial]

Address factors cost at most one degree each when only the hidden bit varies.
-/
theorem keyDegree (b : Fin n → F) (q : Fin n → F[X]) (h : ∀ i, (q i).natDegree ≤ 1) :
    (∏ i, eqBit (q i) (C (b i))).natDegree ≤ n := by
  refine (natDegree_prod_le _ _).trans ?_
  calc
    _ ≤ ∑ _ : Fin n, 1 := by
      refine sum_le_sum fun i _ => (natDegree_add_le _ _).trans (max_le ?_ ?_)
      · refine natDegree_mul_le.trans ?_
        have u := natDegree_sub_le (1:F[X]) (q i)
        have v := natDegree_sub_le (1:F[X]) (C (b i))
        simp only [natDegree_one, natDegree_C, max_self, Nat.zero_max] at u v
        exact (Nat.add_le_add (u.trans (h i)) v).trans (by simp)
      · exact natDegree_mul_le.trans (by simpa using h i)
    _ = _ := by simp

/--
id: F0870
from: [I0166, F0868, F0869]
keywords: [degree bound, sumcheck, query reduction]

The query sumcheck needs degree at most width plus two for its joint read and guards.
-/
theorem jointDegree (b : Fin n → F) (q : Fin n → F[X]) (h : ∀ i, (q i).natDegree ≤ 1)
    (xs : List (F[X] × F[X])) (order : charge xs ≤ n+1)
    (body mask checks : F[X]) (hb : body.natDegree ≤ 2) (hm : mask.natDegree ≤ 1)
    (hc : checks.natDegree ≤ 2) (hn : 1 ≤ n) :
    ((∏ i, eqBit (q i) (C (b i))) * body + mask * (earlier xs + checks)).natDegree ≤ n+2 := by
  have z : (earlier xs + checks).natDegree ≤ n+1 :=
    (natDegree_add_le _ _).trans (max_le ((orderDegree xs).trans order) (hc.trans (by omega)))
  exact (natDegree_add_le _ _).trans (max_le
    (natDegree_mul_le.trans (Nat.add_le_add (keyDegree b q h) hb))
    (natDegree_mul_le.trans ((Nat.add_le_add hm z).trans (by omega))))

/--
id: F0871
from: [I0166, F0870]
keywords: [evaluation collision, interactive soundness, sumcheck]

A changed univariate endpoint sum can agree at at most width plus two challenges.
-/
theorem badRound (a b : F[X]) (ha : a.natDegree ≤ n+2) (hb : b.natDegree ≤ n+2)
    (bad : a.eval 0 + a.eval 1 ≠ b.eval 0 + b.eval 1)
    (points : Finset F) (agree : ∀ x ∈ points, a.eval x = b.eval x) :
    points.card ≤ n+2 := by
  by_contra! h
  have e := eq_of_natDegree_lt_card_of_eval_eq' a b points agree (lt_of_le_of_lt (max_le ha hb) h)
  exact bad (by rw [e])

end

/--
id: F0872
from: [I0166, F0854]
keywords: [address bits, packed polynomial, odd and even planes]

A state column bit chooses between two adjacent bit planes sharing one time point.
-/
theorem paired (x u v a b : R) :
    (1-x)*(a*u) + x*(b*v) = a*(1-x)*u + b*x*v := by ring

/--
id: F0873
from: [I0166, F0856, F0870, F0872]
keywords: [communication, state planes, key projection, Qwen3-0.6B]

The largest existing time panel uses five 1,024-column planes and four projected reads.
-/
theorem count :
    448 ≤ (512:ℕ) ∧ (2*512 : ℕ) = 1024 ∧ (10*512 : ℕ) = 5*1024 ∧
    (179+5 : ℕ) = 184 ∧ (5*1024*1024*2 : ℕ) = 10485760 ∧
    (28*16*1024*2 : ℕ) = 917504 ∧
    ((1+3*(10+9)+2+(10+2)*(10+9)+2+10)*16 : ℕ) = 4800 := by decide

/--
id: F0874
from: [I0166, F0534, F0617, F0757, F0872]
keywords: [parity challenge, terminal batching, interactive soundness]

Fix the two errors of one bad plane pair and all other pair coins. The parity
coin can erase that pair once, and otherwise its fresh plane coin can cancel the
remaining equation once, even when the other terms depend on parity.
-/
theorem parityRisk [Fintype F] [DecidableEq F] (e o : F) (bad : e ≠ 0 ∨ o ≠ 0)
    (rest : F → F) (accept : Finset (F × F))
    (ok : ∀ r ∈ accept, rest r.1 + r.2*(e + r.1*o) = 0) :
    Suffix.bound (Suffix.Q F) 2 accept := by
  let lost := univ.filter fun a : F => e + a*o = 0
  have h : Suffix.bound (Suffix.Q F) 1 lost :=
    Entry.merge e o bad.symm lost (fun _ h => (mem_filter.mp h).2)
  refine Suffix.join accept lost _ 1 1 h ?_
  intro a ha
  have nz : e + a*o ≠ 0 := fun hh => ha (mem_filter.mpr ⟨mem_univ _,hh⟩)
  exact Entry.merge (rest a) (e+a*o) (.inl nz) _ fun b hb =>
    ok (a,b) (mem_filter.mp hb).2

end Akita.SelectedKeys
