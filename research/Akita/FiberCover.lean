import Akita.TaggedProducts

/-! I0323. Exact coverage by translated residual alphabets on the
constant runs of an integer table. -/
namespace Akita.FiberCover
open Finset
variable {I A : Type*} {n c b x : ℕ}

def need (n b : ℕ) := (n-1)/b+1
def start (n b i : ℕ) := min (i*b) (n-b)
def row (n b i : ℕ) := Ico (start n b i) (start n b i+b)

/--
id: F2290
from: [I0323, E02530]
keywords: [integer ceiling, interval capacity, multiplicity]

Exact inverse relationship between address count and residual size.
-/
theorem cap (hn : 0 < n) (hb : 0 < b) : need n b ≤ c ↔ n ≤ c*b := by
  unfold need
  rw [Nat.succ_le_iff,Nat.div_lt_iff_lt_mul hb]
  omega

/--
id: F2291
from: [I0323, F2290, E02530]
keywords: [width candidate, integer ceiling, address count, partition]

The least feasible width when one fiber gets c addresses.
-/
theorem dual (hn : 0 < n) (hb : 0 < b) (hc : 0 < c) :
    need n b ≤ c ↔ need n c ≤ b := by
  rw [cap hn hb,cap hn hc,mul_comm]

/--
id: F2292
from: [I0323, E02530]
keywords: [translated residual, arbitrary alphabet, union bound, exact coverage]

The lower bound does not assume intervals, disjointness or regular
translations. Every set offered by an address must fit in the fiber.
-/
theorem lower [DecidableEq A] (D : Finset A) (s : Finset I)
    (R : I → Finset A) (S : Finset ℕ) (ne : D.Nonempty)
    (full : D ⊆ s.biUnion R) (valid : ∀ i ∈ s, R i ⊆ D)
    (size : ∀ i ∈ s, (R i).card ∈ S) :
    ∃ b ∈ S, 0 < b ∧ b ≤ D.card ∧ D.card ≤ s.card*b := by
  obtain ⟨a,ha⟩ := ne
  obtain ⟨j,hj,_⟩ := mem_biUnion.mp (full ha)
  let T := S.filter fun k => k ≤ D.card
  have fit (i) (hi : i ∈ s) : (R i).card ∈ T :=
    mem_filter.mpr ⟨size i hi,card_le_card (valid i hi)⟩
  have t : T.Nonempty := ⟨_,fit j hj⟩
  let b := T.max' t
  obtain ⟨bs,bd⟩ := mem_filter.mp (T.max'_mem t)
  have lim : D.card ≤ s.card*b := by
    calc
      _ ≤ ∑ i ∈ s, (R i).card := (card_le_card full).trans card_biUnion_le
      _ ≤ ∑ _ ∈ s, b := sum_le_sum fun i hi => le_max' T _ (fit i hi)
      _ = _ := by simp
  have h : 0 < D.card := card_pos.mpr ⟨a,ha⟩
  exact ⟨b,bs,Nat.pos_of_ne_zero fun z => by rw [z,mul_zero] at lim; omega,bd,lim⟩

/--
id: F2293
from: [I0323, E02530]
keywords: [overlap, variable width, residual interval, endpoint]

Clamping the last start preserves its full width inside the run.
-/
theorem fits (i : ℕ) (hb : b ≤ n) :
    row n b i ⊆ range n ∧ (row n b i).card = b := by
  constructor
  · intro j h
    have u := (mem_Ico.mp h).2
    have z : start n b i ≤ n-b := min_le_right _ _
    rw [mem_range]
    omega
  · simp [row]

/--
id: F2294
from: [I0323, F2293, E02530]
keywords: [cover, integer interval, translated residual, last partial window]

For every target value the ordinary quotient still names a
covering address, even when that window was shifted backwards.
-/
theorem choose (hb : 0 < b) (cover : n ≤ c*b) (hx : x < n) :
    x/b < c ∧ x ∈ row n b (x/b) := by
  refine ⟨(Nat.div_lt_iff_lt_mul hb).mpr (hx.trans_le cover),?_⟩
  rw [row,mem_Ico]
  have h := Nat.div_mul_le_self x b
  have z := Nat.mod_add_div x b
  rw [mul_comm b] at z
  have m := Nat.mod_lt x hb
  unfold start
  omega

/--
id: F2295
from: [I0323, F2290, F2292, F2293, F2294, E02530]
keywords: [optimal interval cover, label fiber, address budget, histogram alphabet]

The best arbitrary in-fiber subsets of the allowed cardinalities
can be replaced by translates of a single interval per fiber.
-/
theorem optimal (S : Finset ℕ) (hn : 0 < n) :
    (∃ R : ℕ → Finset ℕ, range n ⊆ (range c).biUnion R ∧
      (∀ i ∈ range c, R i ⊆ range n) ∧ (∀ i ∈ range c, (R i).card ∈ S)) ↔
    ∃ b ∈ S, 0 < b ∧ b ≤ n ∧ need n b ≤ c := by
  constructor
  · rintro ⟨R,full,valid,size⟩
    obtain ⟨b,bs,hb,le,h⟩ := lower _ _ _ S (nonempty_range_iff.mpr hn.ne') full valid size
    rw [card_range] at le
    rw [card_range,card_range] at h
    exact ⟨b,bs,hb,le,(cap hn hb).mpr h⟩
  · rintro ⟨b,bs,hb,le,h⟩
    refine ⟨row n b,?_,fun i _ => (fits i le).1,fun i _ => by rwa [(fits i le).2]⟩
    intro j hj
    obtain ⟨u,v⟩ := choose hb ((cap hn hb).mp h) (mem_range.mp hj)
    exact mem_biUnion.mpr ⟨_,mem_range.mpr u,v⟩

/--
id: F2296
from: [I0323, F2291, E02530]
keywords: [finite candidate widths, dynamic programming, interval breakpoint]

Within a nonempty class of same-width fibers, shrink the width
to a breakpoint from one of the class members without losing any fit.
-/
theorem shrink (s : Finset I) (len count : I → ℕ) (hs : s.Nonempty)
    (hb : 0 < b) (pos : ∀ i ∈ s, 0 < len i ∧ 0 < count i)
    (ok : ∀ i ∈ s, b ≤ len i ∧ need (len i) b ≤ count i) :
    ∃ j ∈ s, ∃ k, k=need (len j) (count j) ∧ 0 < k ∧ k ≤ b ∧
      ∀ i ∈ s, k ≤ len i ∧ need (len i) k ≤ count i := by
  let z (i) := need (len i) (count i)
  let T := s.image z
  have ht : T.Nonempty := hs.image z
  let k := T.max' ht
  obtain ⟨j,hj,hz⟩ := mem_image.mp (T.max'_mem ht)
  have kp : 0 < k := by change 0 < T.max' ht; rw [← hz]; exact Nat.succ_pos _
  have h : k ≤ b := by
    change T.max' ht ≤ b
    rw [← hz]
    exact (dual (pos j hj).1 hb (pos j hj).2).mp (ok j hj).2
  refine ⟨j,hj,k,hz.symm,kp,h,fun i hi => ⟨h.trans (ok i hi).1,?_⟩⟩
  exact (dual (pos i hi).1 kp (pos i hi).2).mpr
    (le_max' T _ (mem_image_of_mem z hi))

/--
id: F2297
from: [I0323, F2290, E02530]
keywords: [sorted fiber size, widest eligible, monotone cost]

Use the largest selected width fitting in the current fiber.
Available widths only grow as the lengths increase.
-/
theorem widest {d : ℕ} (hn : 0 < n) (hb : 0 < b) (hd : b ≤ d) :
    need n d ≤ need n b := by
  rw [cap hn (hb.trans_le hd)]
  exact ((cap hn hb).mp le_rfl).trans (Nat.mul_le_mul_left _ hd)

/--
id: F2298
from: [I0323, F2292, E02532]
keywords: [tuple address, label count, Cartesian product, bit capacity]

Two independently specified labels with 967 choices each cannot
be recovered from a single 16-bit code by any deterministic decoder.
-/
theorem labels (f : Fin (2^16) → Fin 967 × Fin 967) : ¬ Function.Surjective f := by
  intro sur
  have h := Fintype.card_le_of_surjective f sur
  rw [Fintype.card_prod,Fintype.card_fin,Fintype.card_fin] at h
  omega

end Akita.FiberCover
