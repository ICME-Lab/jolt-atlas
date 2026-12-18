import Akita.OddTotal
import Akita.SpectrumSize

/-! I0767. Omit the unique odd singleton. Each other label is
a doubled endpoint, so its half-price identifies either a plateau
or the unique drop below that price. -/
namespace Akita.OddCapacity
open Finset
variable {I : Type*}

def tags (a x : ℕ) := if a = x then 0 else 1

/--
id: F5708
from: [I0767, F5701, E05426]
keywords: [monotone label, strict drop, endpoint price, two classes]

At each half-price x the current endpoint is determined by a
single extra bit. A strict drop from x cannot occur twice.
-/
theorem distinguish (v : ℕ → ℕ) (anti : Antitone v) (i j x : ℕ)
    (a : v (i+1) = x ∨ v i = x) (b : v (j+1) = x ∨ v j = x)
    (same : tags (v (i+1)) x = tags (v (j+1)) x) :
    v (i+1) = v (j+1) := by
  unfold tags at same
  have f (h : i < j) : v j ≤ v (i+1) := anti h
  have g (h : j < i) : v i ≤ v (j+1) := anti h
  have r : v (i+1) ≤ v i := anti (Nat.le_succ i)
  have t : v (j+1) ≤ v j := anti (Nat.le_succ j)
  rcases lt_trichotomy i j with h | h | h
  · specialize f h
    split_ifs at same <;> omega
  · rw [h]
  · specialize g h
    split_ifs at same <;> omega

def deficit (c b : ℕ) := ∑ x ∈ range c, (c - (x+1)*2^b)
def allowance (c l : ℕ) := ∑ b ∈ range l, 2*deficit c b
def cost (a : ℕ × ℕ × ℕ) := (a.2.1+1)*2^a.1
def box (c l : ℕ) := range l ×ˢ range c ×ˢ range 2

/--
id: F5709
from: [I0767, I0369, F2545, E05426]
keywords: [dyadic chunk, truncated cost, price deficit, two endpoint tags]

The full deficit of all small binary chunks has a rectangular
enumeration. Coordinates are exponent, half-price minus one and tag.
-/
theorem sum_box (c l : ℕ) :
    (∑ a ∈ box c l, (c - cost a)) = allowance c l := by
  simp only [box,allowance,deficit,sum_product,cost]
  refine sum_congr rfl fun b _ => ?_
  rw [mul_sum]
  refine sum_congr rfl fun x _ => ?_
  simp [two_mul]

/--
id: F5710
from: [I0767, F5709, E05426]
keywords: [linear price, binary multiplicity, finite deficit, sparse support]

Only identifiers cheaper than c can contribute to the shortfall.
The supplied finite box need cover just these identifiers.
-/
theorem price (s : Finset I) (id : I → ℕ × ℕ × ℕ) (c l M : ℕ)
    (inj : Set.InjOn id s)
    (cover : ∀ i ∈ s, cost (id i) < c → id i ∈ box c l)
    (mass : ∑ i ∈ s, cost (id i) ≤ M) :
    s.card*c ≤ M + allowance c l := by
  classical
  let t := s.filter fun i => cost (id i) < c
  have sub : t.image id ⊆ box c l := by
    intro a ha
    obtain ⟨i,hi,rfl⟩ := mem_image.mp ha
    exact cover i (mem_filter.mp hi).1 (mem_filter.mp hi).2
  have short : (∑ i ∈ s, (c - cost (id i))) ≤ allowance c l := by
    rw [← sum_box]
    calc
      _ = ∑ i ∈ t, (c - cost (id i)) := by
        symm
        refine sum_subset (filter_subset _ _) fun i hi ht => ?_
        have h : ¬ cost (id i) < c := fun v => ht (mem_filter.mpr ⟨hi,v⟩)
        omega
      _ = ∑ a ∈ t.image id, (c - cost a) := by
        rw [sum_image (inj.mono (show (↑t : Set I) ⊆ ↑s from filter_subset _ _))]
      _ ≤ _ := sum_le_sum_of_subset_of_nonneg sub fun _ _ _ => Nat.zero_le _
  have h := sum_le_sum (s:=s) fun i _ =>
    show c ≤ cost (id i) + (c - cost (id i)) by omega
  rw [sum_const,smul_eq_mul,sum_add_distrib] at h
  omega

/--
id: F5711
from: [I0767, F5708, F5710, F5701]
keywords: [dyadic chunks, occupancy price, ordered mass, true labels]

Use one distinct triple per current value, selected endpoint and
binary exponent. A run with arbitrary positive multiplicity can
instead be charged once at exponent zero with the same inequality.
-/
theorem charge (s : Finset I) (v : ℕ → ℕ) (anti : Antitone v)
    (g x b : I → ℕ) (c l M : ℕ)
    (endpts : ∀ i ∈ s, v (g i+1) = x i ∨ v (g i) = x i)
    (pos : ∀ i ∈ s, 0 < x i)
    (distinct : ∀ i ∈ s, ∀ j ∈ s, v (g i+1) = v (g j+1) →
      x i = x j → b i = b j → i = j)
    (enough : ∀ i ∈ s, x i*2^b i < c → b i < l)
    (mass : ∑ i ∈ s, x i*2^b i ≤ M) :
    s.card*c ≤ M + allowance c l := by
  let id := fun i => (b i,x i-1,tags (v (g i+1)) (x i))
  have val (i : I) (hi : i ∈ s) : cost (id i) = x i*2^b i := by
    simp [cost,id,Nat.sub_add_cancel (pos i hi)]
  apply price s id c l M
  · intro i hi j hj eq
    simp only [id,Prod.mk.injEq] at eq
    have pi := pos i hi
    have pj := pos j hj
    have e : x i = x j := by omega
    apply distinct i hi j hj _ e eq.1
    apply distinguish v anti (g i) (g j) (x i) (endpts i hi)
    · rw [e]
      exact endpts j hj
    · rw [eq.2.2,e]
  · intro i hi lt
    rw [val i hi] at lt
    have le : x i ≤ x i*2^b i := Nat.le_mul_of_pos_right _ (by positivity)
    have h := enough i hi lt
    simp only [box,id,mem_product,mem_range,tags]
    split_ifs <;> omega
  · exact le_trans (le_of_eq (sum_congr rfl val)) mass

/--
id: F5712
from: [I0767, F5711, E05426]
keywords: [4096 mass, 128 runs, 174 chunks, finite price]

The shortfall at price 64 for runs is 4032. At price 46 for
chunks, six exponent classes cost 3902 in total shortfall.
-/
theorem prices : allowance 64 1 = 4032 ∧ allowance 46 6 = 3902 := by
  decide +kernel

/--
id: F5713
from: [I0767, F5711, F5712]
keywords: [128 runs, odd singleton, row capacity, monotone dictionary]

Charging a single unit of multiplicity for each different even
label leaves at most 128 runs including the odd singleton.
-/
theorem runs (s : Finset I) (v : ℕ → ℕ) (anti : Antitone v)
    (g x : I → ℕ)
    (endpts : ∀ i ∈ s, v (g i+1) = x i ∨ v (g i) = x i)
    (pos : ∀ i ∈ s, 0 < x i)
    (distinct : ∀ i ∈ s, ∀ j ∈ s, v (g i+1) = v (g j+1) → x i = x j → i = j)
    (mass : ∑ i ∈ s, x i ≤ 4096) :
    s.card + 1 ≤ 128 := by
  have h := charge s v anti g x (fun _ => 0) 64 1 4096 endpts pos
    (fun i hi j hj a y _ => distinct i hi j hj a y) (fun _ _ _ => Nat.zero_lt_succ _)
    (by simpa using mass)
  rw [prices.1] at h
  omega

/--
id: F5714
from: [I0767, F5711, F5712]
keywords: [174 binary chunks, sparse attention, length independent, odd singleton]

All selected binary digits of the even-label multiplicities plus
the singleton fit into 174 chunks, independent of the row length.
-/
theorem chunks (s : Finset I) (v : ℕ → ℕ) (anti : Antitone v)
    (g x b : I → ℕ)
    (endpts : ∀ i ∈ s, v (g i+1) = x i ∨ v (g i) = x i)
    (pos : ∀ i ∈ s, 0 < x i)
    (distinct : ∀ i ∈ s, ∀ j ∈ s, v (g i+1) = v (g j+1) →
      x i = x j → b i = b j → i = j)
    (mass : ∑ i ∈ s, x i*2^b i ≤ 4096) :
    s.card + 1 ≤ 174 := by
  have enough (i : I) (hi : i ∈ s) (lt : x i*2^b i < 46) : b i < 6 := by
    by_contra! ge
    have h : 2^6 ≤ (2:ℕ)^b i := Nat.pow_le_pow_right (by decide) ge
    have t := Nat.le_mul_of_pos_left (2^b i) (pos i hi)
    omega
  have h := charge s v anti g x b 46 6 4096 endpts pos distinct enough mass
  rw [prices.2] at h
  omega

/--
id: F5715
from: [I0767, E05423, E05424, E05427]
keywords: [telescoping jumps, dictionary size, odd interior, endpoint choices]

In addition to the current endpoint store one odd alternative for
every unit of decrease and one more endpoint for each strict drop.
-/
theorem dictionary (v : ℕ → ℕ) (anti : Antitone v) (n : ℕ) (tail : v n = 0) :
    (∑ i ∈ range n, (1 + (v i - v (i+1)) + if v (i+1) < v i then 1 else 0)) =
      n + v 0 + ((range n).filter (fun i => v (i+1) < v i)).card := by
  have drop (m : ℕ) : (∑ i ∈ range m, (v i - v (i+1))) + v m = v 0 := by
    induction m with
    | zero => simp
    | succ m ih =>
      have h : v (m+1) ≤ v m := anti (Nat.le_succ m)
      rw [sum_range_succ]
      change (∑ i ∈ range m, (v i - v (i+1))) + (v m - v (m+1)) + v (m+1) = _
      omega
  have h := drop n
  rw [tail,add_zero] at h
  rw [sum_add_distrib,sum_add_distrib,h,← sum_filter]
  simp

end Akita.OddCapacity
