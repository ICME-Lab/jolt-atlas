import Akita.SlotAxes
import Akita.ChannelCut

/-! I0189. Rank occupied windows before any read. Missing windows
have literal value zero. The scale and carry vectors use all W parts. -/
namespace Akita.SlotWindows
open Finset QuotientReads LowProjection
variable {F : Type*} [Field F] {I J : Type*}

def rank (s : Finset ℕ) (j : ℕ) := (s.filter (· < j)).card

/--
id: F1170
from: [I0189]
keywords: [sparse directory, rank, occupied window]

The number of preceding occupied indices increases strictly after every occupied index.
-/
theorem ordered (s : Finset ℕ) (i j : ℕ) (hi : i ∈ s) (lt : i < j) :
    rank s i < rank s j := by
  refine card_lt_card ⟨?_, ?_⟩
  · intro k h
    exact mem_filter.mpr ⟨(mem_filter.mp h).1,lt_trans (mem_filter.mp h).2 lt⟩
  intro sub
  exact (lt_irrefl i) (mem_filter.mp (sub (mem_filter.mpr ⟨hi,lt⟩))).2

/--
id: F1171
from: [I0189, F1170]
keywords: [sparse directory, rank, injectivity]

Two occupied indices with the same rank coincide.
-/
theorem unique (s : Finset ℕ) (i j : ℕ) (hi : i ∈ s) (hj : j ∈ s) :
    rank s i = rank s j ↔ i = j := by
  constructor
  · intro h
    rcases lt_trichotomy i j with l | e | r
    · exact False.elim ((ordered s i j hi l).ne h)
    · exact e
    · exact False.elim ((ordered s j i hj r).ne h.symm)
  · exact congrArg (rank s)

/--
id: F1172
from: [I0189]
keywords: [sparse directory, rank, bitmap]

Advancing the rank cursor adds one exactly on the occupied addresses.
-/
theorem consecutive (s : Finset ℕ) (i : ℕ) :
    rank s (i+1) = rank s i + if i ∈ s then 1 else 0 := by
  have split : s.filter (· < i+1) = s.filter (· < i) ∪ s.filter (i = ·) := by
    ext x
    simp only [mem_filter,mem_union]
    grind
  have apart : Disjoint (s.filter (· < i)) (s.filter (i = ·)) := by
    simp only [disjoint_left,mem_filter]
    grind
  unfold rank
  rw [split, card_union_of_disjoint apart, filter_eq]
  split <;> simp

def fragment (L j : ℕ) (B : ℕ → F) (i : ℕ) := B (j*L+i)

/--
id: F1173
from: [I0189, F1167]
keywords: [time windows, linear projection, separable coefficients]

A time projection over the original channels is the sum of the channel projections of the sliced windows.
-/
theorem denseWindows (C : Finset I) (W L : ℕ) (H : I → ℕ → F) (A : I → F) (B : ℕ → F) :
    (∑ c ∈ C, ∑ t ∈ range (W*L), H c t * A c * B t) =
      ∑ j ∈ range W, ∑ c ∈ C, ∑ i ∈ range L,
        fragment L j (H c) i * A c * fragment L j B i := by
  simp_rw [SlotAxes.blocks W L]
  exact sum_comm

/--
id: F1174
from: [I0189, F0907, F1173]
keywords: [sparse directory, window projection, zero vector]

For a layout with literal zero in each absent window, every original weighted read is the sum of the requested physical slot reads.
-/
theorem sparse (C : Finset I) (W L : ℕ) (H : I → ℕ → F) (A : I → F) (B : ℕ → F)
    (m : ℕ → I → Bool) (p : ℕ → I → J) (a : J → ℕ → F)
    (layout : ∀ j ∈ range W, ∀ c ∈ C, ∀ i ∈ range L,
      fragment L j (H c) i = if m j c then a (p j c) i else 0) :
    (∑ c ∈ C, ∑ t ∈ range (W*L), H c t * A c * B t) =
    ∑ j ∈ range W, ∑ c ∈ C with m j c,
      A c * (∑ i ∈ range L, a (p j c) i * fragment L j B i) := by
  rw [denseWindows]
  refine sum_congr rfl fun j hj => ?_
  rw [← ChannelSlots.project C (range L) (m j) (p j) a A (fragment L j B)]
  refine sum_congr rfl fun c hc => sum_congr rfl fun i hi => ?_
  rw [layout j hj c hc i hi]

/--
id: F1175
from: [I0189, F1167]
keywords: [scale digits, carry digits, time windows]

A complete vector stored as consecutive short slots has the original dot product when the reader is sliced identically.
-/
theorem scale (W L n : ℕ) (v : ℕ → F) (B : ℕ → F) :
    (∑ t ∈ range (W*L), B t * v (n*(W*L)+t)) =
    ∑ j ∈ range W, ∑ i ∈ range L, fragment L j B i * v ((n*W+j)*L+i) := by
  rw [SlotAxes.blocks]
  refine sum_congr rfl fun j _ => sum_congr rfl fun i _ => ?_
  rw [show n*(W*L)+(j*L+i) = (n*W+j)*L+i by ring]
  rfl

/--
id: F1176
from: [I0189, F0784]
keywords: [multilinear evaluation, time windows, slot coefficient]

A projected coefficient for one window uses just the low coordinates and the time vector of that window.
-/
theorem coefficient (x : List F) (j : ℕ) (B : ℕ → F) :
    QuotientReads.bind x B j =
      ∑ i ∈ range (2^x.length), weight x i * fragment (2^x.length) j B i := by
  rw [dense]
  simp [fragment,Nat.mul_comm j]

/--
id: F1177
from: [I0189, F0784, F0794]
keywords: [Akita, multilinear evaluation, little-endian ordering]

Binding shorter lanes first and then the longer slot index yields the same terminal read in the original physical polynomial order.
-/
theorem terminal (x y : List F) (H : ℕ → F) (k : ℕ) :
    QuotientReads.bind (x++y) H k =
      ∑ s ∈ range (2^y.length), weight y s *
        ∑ i ∈ range (2^x.length), weight x i *
          H (2^x.length*(2^y.length*k+s)+i) := by
  rw [ChannelCut.append]
  simp only [dense]

/--
id: F1178
from: [I0189, F0785]
keywords: [sumcheck, partial projection, affine commutation]

Before the slot draw one time projection per term and window implements the whole sum over its channels.
-/
theorem oneTerm (s : Finset I) (A : I → F) (H : I → ℕ → F) (B : ℕ → F) (r : List F) (k : ℕ) :
    (∑ i ∈ s, QuotientReads.bind r (H i) k * (A i * QuotientReads.bind r B k)) =
    QuotientReads.bind r (fun j => project s A (fun i => H i j)) k * QuotientReads.bind r B k := by
  rw [early,project,sum_mul]
  exact sum_congr rfl fun i _ => by ring

omit [Field F] in
/--
id: F1179
from: [I0189]
keywords: [address packing, time windows, aligned vector]

For valid local indices a vector split into consecutive slots reads the original entry at a valid original position.
-/
theorem physical (s W L : ℕ) (a : ℕ → F) (j i : ℕ) (hj : j < W) (hi : i < L) :
    fragment L j (fun t => a (s*(W*L)+t)) i = a ((s*W+j)*L+i) ∧ (j*L+i < W*L) := by
  have h := Nat.mul_le_mul_right L (show j+1 ≤ W from hj)
  rw [Nat.succ_mul] at h
  exact ⟨congrArg a (by ring : s*(W*L)+(j*L+i) = (s*W+j)*L+i), by omega⟩

/--
id: F1180
from: [I0189]
keywords: [Qwen3-0.6B, capacity, range table, sparse high words]

The given occupied counts imply these physical widths and powers of two for the high-word table and the overlap checks.
-/
theorem capacity :
    30057 * 256 = 7694592 ∧ (30057+6207)*256 = 9283584 ∧
    (44285+4*171)*256 ≤ 11*2^20 ∧ (44285+4*171)*256 > 10*2^20 ∧
    (44285+9579)*256 ≤ 2^24 ∧ (44285+9579)*256 > 2^23 ∧
    (30057+6207)*256 > 2^23 ∧ (12758+3565)*1024 ≤ 2^24 := by decide

end Akita.SlotWindows
