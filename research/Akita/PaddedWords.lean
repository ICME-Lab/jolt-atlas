import Akita.SignedGate

/-! I0663. The candidate interval is the full Cartesian product of
the high alphabet and a complete low digit. Endpoints are inclusive. -/
namespace Akita.PaddedWords

def raw (p : ℕ) (L U C E : ℤ) :=
  ∀ x z : ℤ, L ≤ x ∧ x ≤ U → C ≤ z ∧ z ≤ E →
    (x : ZMod p) = (z : ZMod p) → x = z

/--
id: F4538
from: [I0663, F3138, E04705]
keywords: [sharp asymmetric lift, interval containment, endpoint alias, residue]

For a nonempty covered integer interval the two older inequalities
are jointly necessary as well as sufficient.
-/
theorem precise {p : ℕ} (L U C E : ℤ) (hp : 0 < p) (live : L ≤ U)
    (cover : C ≤ L ∧ U ≤ E) :
    raw p L U C E ↔ U-C < p ∧ E-L < p := by
  refine ⟨fun h => ⟨?_,?_⟩,fun h x z hx hz eq =>
    SignedGate.intervals x z L U C E hx hz h.1 h.2 eq⟩
  · by_contra! bad
    have hit := h U (U-p) (by omega) (by omega) (by simp)
    omega
  · by_contra! bad
    have hit := h L (L+p) (by omega) (by omega) (by simp)
    omega

def start (D b J : ℤ) := J*D-b
def finish (D b J M : ℤ) := (J+M)*D-b-1
def q (D b x : ℤ) := (x+b)/D

/--
id: F4539
from: [I0663, F3139, F3140]
keywords: [high digit domain, low digit, complete interval, floor division]

The set of integers represented by complete buckets has no holes.
-/
theorem buckets (D b J M z : ℤ) (hd : 0 < D) :
    start D b J ≤ z ∧ z ≤ finish D b J M ↔ J ≤ q D b z ∧ q D b z < J+M := by
  rw [q,Int.le_ediv_iff_mul_le hd,Int.ediv_lt_iff_lt_mul hd]
  unfold start finish
  omega

/--
id: F4540
from: [I0663, F4539, E04705]
keywords: [independent digits, reassembly, Euclidean remainder, quotient]

Make the connection to an independently bounded pair explicit.
-/
theorem digits (D b J M z : ℤ) (hd : 0 < D) :
    start D b J ≤ z ∧ z ≤ finish D b J M ↔
      ∃ y l : ℤ, J ≤ y ∧ y < J+M ∧ 0 ≤ l ∧ l < D ∧ z = y*D+l-b := by
  rw [buckets D b J M z hd]
  constructor
  · rintro ⟨hy,hy'⟩
    refine ⟨q D b z,(z+b)%D,hy,hy',Int.emod_nonneg _ hd.ne',Int.emod_lt_of_pos _ hd,?_⟩
    unfold q
    linarith only [Int.emod_add_mul_ediv (z+b) D]
  · rintro ⟨y,l,hj,hm,hl,hu,rfl⟩
    rw [q,sub_add_cancel,add_comm,Int.add_mul_ediv_right _ _ hd.ne',
      Int.ediv_eq_zero_of_lt hl hu,zero_add]
    exact ⟨hj,hm⟩

def high (p : ℕ) (L U D b J M : ℤ) :=
  ∀ x z : ℤ, L ≤ x ∧ x ≤ U → start D b J ≤ z ∧ z ≤ finish D b J M →
    (x : ZMod p) = (z : ZMod p) → q D b x = q D b z

/--
id: F4541
from: [I0663, F3138, F4539, E04718]
keywords: [large period, quotient observation, no wrap, raw recovery]

At period at least D, knowing the quotient and residue determines
the complete integer, even if the remainder is unused.
-/
theorem period {p : ℕ} (L U D b J M : ℤ) (hd : 0 < D) (wide : D ≤ p)
    (valid : high p L U D b J M) : raw p L U (start D b J) (finish D b J M) := by
  intro x z hx hz eq
  have same := valid x z hx hz eq
  let k := q D b x
  have xx := (buckets D b k 1 x hd).mpr (by dsimp [k];omega)
  have zz := (buckets D b k 1 z hd).mpr (by dsimp [k];omega)
  exact SignedGate.intervals _ _ _ _ _ _ xx zz (by unfold start finish;linarith)
    (by unfold start finish;linarith) eq

/--
id: F4542
from: [I0663, F4539, E04718]
keywords: [small period, full bucket, residue coverage, digit ambiguity]

When the period fits inside one bucket, every residue has a
representative in every bucket.
-/
theorem full {p : ℕ} (x D b j : ℤ) (hp : 0 < p) (small : (p:ℤ) ≤ D) :
    ∃ z : ℤ, (x : ZMod p) = (z : ZMod p) ∧ q D b z = j := by
  let t := x-start D b j
  let z := start D b j + t%p
  refine ⟨z,?_,?_⟩
  · rw [ZMod.intCast_eq_intCast_iff_dvd_sub]
    refine ⟨-(t/p),?_⟩
    dsimp [z]
    have k := Int.emod_add_mul_ediv t p
    have h : t = x-start D b j := rfl
    linarith only [k,h]
  · have a := Int.emod_nonneg t (by omega : (p:ℤ) ≠ 0)
    have c := Int.emod_lt_of_pos t (by omega : (0:ℤ) < p)
    have lim := (buckets D b j 1 z (by omega)).mp (by
      dsimp [z,start,finish]
      constructor <;> linarith)
    omega

/--
id: F4543
from: [I0663, F4538, F4539, F4541, F4542, E04718]
keywords: [quotient only, full low alphabet, exact criterion, endpoint padding]

For the whole interval model, ignoring the remainder gives extra
freedom only with one allowed high digit.
-/
theorem high_iff {p : ℕ} (L U D b J M : ℤ) (hp : 0 < p) (hd : 0 < D) (live : L ≤ U)
    (cover : start D b J ≤ L ∧ U ≤ finish D b J M) :
    high p L U D b J M ↔ M=1 ∨
      (U-start D b J < p ∧ finish D b J M-L < p) := by
  rw [← precise L U _ _ hp live cover]
  have one (z : ℤ) (hz : start D b J ≤ z ∧ z ≤ finish D b J M) :=
    (buckets D b J M z hd).mp hz
  constructor
  · intro valid
    rcases le_total D (p:ℤ) with wide|small
    · exact Or.inr (period _ _ _ _ _ _ hd wide valid)
    left
    have available := one L (by omega)
    by_contra! bad
    have collide (j : ℤ) (lo : J ≤ j) (hi : j < J+M) : q D b L = j := by
      obtain ⟨z,eq,hz⟩ := full L D b j hp small
      have fit := (buckets D b J M z hd).mpr (by omega)
      exact (valid L z (by omega) fit eq).trans hz
    have a := collide J (by omega) (by omega)
    have c := collide (J+1) (by omega) (by omega)
    omega
  · rintro (hm|ok) x z hx hz eq
    · have a := one x (by omega)
      have c := one z hz
      omega
    · exact congrArg (q D b) (ok x z hx hz eq)

/--
id: F4544
from: [I0663, F4538, F4539, E04718]
keywords: [registered origin, shifted high digit, capacity, power of two table]

Every feasible origin of a full reconstruction table belongs to
one explicit integer interval. The width M can include padding.
-/
theorem origin {p : ℕ} (L U D b J M : ℤ) (hp : 0 < p) (hd : 0 < D) (live : L ≤ U) :
    ((start D b J ≤ L ∧ U ≤ finish D b J M) ∧
      raw p L U (start D b J) (finish D b J M)) ↔
    max ((U+b)/D+1-M) ((U+b-p)/D+1) ≤ J ∧
      J ≤ min ((L+b)/D) ((L+b+p)/D-M) := by
  rw [show max ((U+b)/D+1-M) ((U+b-p)/D+1) ≤ J ∧
        J ≤ min ((L+b)/D) ((L+b+p)/D-M) ↔
        ((J ≤ (L+b)/D ∧ (U+b)/D < J+M) ∧ ((U+b-p)/D < J ∧ J+M ≤ (L+b+p)/D)) by
      rw [max_le_iff,le_min_iff]
      omega]
  rw [Int.le_ediv_iff_mul_le hd,Int.ediv_lt_iff_lt_mul hd,Int.ediv_lt_iff_lt_mul hd,
    Int.le_ediv_iff_mul_le hd]
  constructor
  · rintro ⟨cover,ok⟩
    have space := (precise L U _ _ hp live cover).mp ok
    unfold start finish at *
    omega
  · rintro ok
    have cover : start D b J ≤ L ∧ U ≤ finish D b J M := by
      unfold start finish
      omega
    exact ⟨cover,(precise L U _ _ hp live cover).mpr (by unfold start finish;omega)⟩

end Akita.PaddedWords
