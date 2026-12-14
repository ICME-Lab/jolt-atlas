import Akita.Resident
import Akita.Clients

/-! Native equal-point batches for a fixed model. The sumcheck already
uses a common row and column point. Its last four tile axes can therefore
be assigned after the 84 provisional down values have been bound. -/
namespace Akita.Columns
open Finset

/-- Non-chunked body. z is the response and u is the E and T cost of one claim. -/
def body (n z u : ℕ) := z + n*u

/--
id: F0356
from: [I0111, I0077]
keywords: [column batching, opening cost, fixed parameters]

Combining two batches with fixed parameters removes one response.
-/
theorem merged (m n z u : ℕ) :
    body m z u + body n z u = body (m+n) z u + z := by
  simp only [body, Nat.add_mul]
  omega

/--
id: F0357
from: [I0111, F0356]
keywords: [column batching, opening cost, parameter change]

New parameters can also change both terms in the cost.
-/
theorem repriced (m z z' u u' : ℕ) :
    body m z' u' ≤ m * body 1 z u ↔ z' + m*u' ≤ m*z + m*u := by
  simp [body,Nat.mul_add]

/--
id: F0358
from: [I0111, F0356]
keywords: [column batching, opening cost, position doubling]

Doubling positions and halving blocks at fixed digit widths.
-/
theorem double (z u : ℕ) :
    2*z + u ≤ z + 2*u ↔ z ≤ u := by omega

/--
id: F0359
from: [I0111, F0358]
keywords: [column batching, opening cost, dyadic scaling]

If the two terms are within a factor of two, scaling either axis\nby any integer factor of at least two cannot improve this model.
-/
theorem dyadic (z u k : ℕ) (hk : 2 ≤ k)
    (lo : z ≤ 2*u) (hi : u ≤ 2*z) :
    k*(z+u) ≤ k*k*z+u ∧ k*(z+u) ≤ z+k*k*u := by
  have a : u ≤ k*z := hi.trans (Nat.mul_le_mul_right z hk)
  have b : z ≤ k*u := lo.trans (Nat.mul_le_mul_right u hk)
  constructor
  · obtain ⟨j,hj⟩ := Nat.exists_eq_add_of_le (show 1 ≤ k by omega)
    rw [hj] at a ⊢
    nlinarith [Nat.mul_le_mul_left j a]
  · obtain ⟨j,hj⟩ := Nat.exists_eq_add_of_le (show 1 ≤ k by omega)
    rw [hj] at b ⊢
    nlinarith [Nat.mul_le_mul_left j b]

def realTile (i : ℕ) : Prop := (i < 448 ∧ i%16 < 15) ∨ (448 ≤ i ∧ i < 597)

instance (i : ℕ) : Decidable (realTile i) := by unfold realTile; infer_instance

def pack (i : ℕ) := if i < 448 then 15*(i/16)+i%16 else i-28
def unpack (t : ℕ) := if t < 420 then 16*(t/15)+t%15 else t+28

/--
id: F0360
from: [I0111, F0294]
keywords: [compact columns, tile layout, compact index]

Every real tile in the padded proof has a unique compact position.
-/
theorem into (i : ℕ) (hi : realTile i) : pack i < 569 ∧ unpack (pack i) = i := by
  unfold realTile at hi
  unfold unpack pack
  split_ifs <;> omega

/--
id: F0361
from: [I0111, F0360]
keywords: [compact columns, tile layout, prefix coverage]

All positions of the compact prefix are covered.
-/
theorem back (t : ℕ) (ht : t < 569) :
    unpack t < 608 ∧ realTile (unpack t) ∧ pack (unpack t) = t := by
  unfold realTile pack unpack
  split_ifs <;> omega

/--
id: F0362
from: [I0111, F0360]
keywords: [compact columns, tile layout, down projection]

All three provisional down projections of each layer are retained.
-/
theorem down (l j : ℕ) (hl : l < 28) (hj : j < 3) :
    realTile (16*l+12+j) ∧ pack (16*l+12+j) = 15*l+12+j := by
  unfold realTile pack
  split_ifs <;> omega

/--
id: F0363
from: [I0111, F0360]
keywords: [compact columns, tile layout, vocabulary tail]

The last vocabulary tile has only 384 live rows.
-/
theorem embedding (id : ℕ) (h : id < 151936) :
    realTile (448+id/1024) ∧ pack (448+id/1024) = 420+id/1024 ∧
    (pack (448+id/1024) = 568 → id%1024 < 384) := by
  unfold realTile pack
  split_ifs <;> omega

variable {A : Type*} [CommRing A]

/--
id: F0364
from: [I0111, F0360, F0361]
keywords: [compact columns, tile layout, column fold]

After the tenth column round, the padded inner product and the\ncompact one agree when unused tiles have weight zero.
-/
theorem reindex (w a : ℕ → A) (h : ∀ i < 608, ¬ realTile i → w i = 0) :
    (∑ i ∈ range 608, w i * a i) =
      ∑ t ∈ range 569, w (unpack t) * a (unpack t) := by
  let s := (range 608).filter realTile
  have cut : (∑ i ∈ range 608, w i * a i) = ∑ i ∈ s, w i * a i := by
    symm
    refine sum_subset (filter_subset _ _) ?_
    intro i hi he
    have bad : ¬realTile i := fun h' => he (mem_filter.mpr ⟨hi,h'⟩)
    simp [h i (mem_range.mp hi) bad]
  rw [cut]
  apply sum_bij' (fun i _ => pack i) (fun t _ => unpack t)
  · exact fun i hi => mem_range.mpr (into i (mem_filter.mp hi).2).1
  · intro t ht
    obtain ⟨a,b,_⟩ := back t (mem_range.mp ht)
    exact mem_filter.mpr ⟨mem_range.mpr a,b⟩
  · exact fun i hi => (into i (mem_filter.mp hi).2).2
  · exact fun t ht => (back t (mem_range.mp ht)).2.2
  · intro i hi
    rw [(into i (mem_filter.mp hi).2).2]

/--
id: F0365
from: [I0111, F0364]
keywords: [compact columns, tile layout, zero extension]

Give the seven unused tile slots in the last polynomial zero weight.
-/
theorem extend (f : ℕ → A) (h : ∀ t, 569 ≤ t → t < 576 → f t = 0) :
    (∑ t ∈ range 569, f t) = ∑ t ∈ range 576, f t := by
  refine sum_subset (range_mono (by decide)) ?_
  intro t ht hl
  exact h t (by simpa using hl) (mem_range.mp ht)

-- Two consecutive dense tiles form one block. The final block has no
-- second tile and is zero-extended after row 383.
def offset (t r c : ℕ) := (t/2)*2097152 + 2048*r + 1024*(t%2) + c

/--
id: F0366
from: [I0111, F0363]
keywords: [compact columns, tile layout, physical address]

Within the physical prefix, the row, column and compact tile\ncan all be recovered from the interleaved address.
-/
theorem address (t r c : ℕ) (ht : t < 569) (hr : r < 1024) (hc : c < 1024)
    (last : t = 568 → r < 384) :
    let z := offset t r c
    z < 568*1048576 + 384*2048 ∧
    z / 2097152 * 2 + z / 1024 % 2 = t ∧ z / 2048 % 1024 = r ∧ z % 1024 = c := by
  let z := offset t r c
  have q : z/2048 = (t/2)*1024 + r := by unfold z offset; omega
  have b : z/2097152 = t/2 := by
    rw [show 2097152 = 2048*1024 by decide, ← Nat.div_div_eq_div_mul, q]
    omega
  have v : z/1024 = (t/2)*2048+2*r+t%2 := by unfold z offset; omega
  change z < _ ∧ z / _ * _ + z / _ % _ = _ ∧ z / _ % _ = _ ∧ z % _ = _
  unfold z offset at *
  omega

/--
id: F0367
from: [I0111, F0288, F0290]
keywords: [compact columns, tile layout, retained coordinates]

Keep each tail coordinate. Contracting rows then columns gives\nthe same value as contracting inside the A ring first.
-/
theorem retained {R C : Type*} [Fintype R] [Fintype C]
    (w : R → C → A) (a : R → A) (p : C → A) :
    (∑ c, p c * ∑ r, a r * w r c) = ∑ r, a r * ∑ c, p c * w r c := by
  simp only [mul_sum]
  rw [sum_comm]
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

/--
id: F0368
from: [I0111, F0292]
keywords: [compact columns, tile layout, order binding]

A sum of two values alone does not bind their order.
-/
theorem ordered (x y : A) (h : x ≠ y) :
    x + y = y + x ∧ ([x,y] : List A) ≠ [y,x] := by
  simp [add_comm,h]

/--
id: F0369
from: [I0111, F0293, F0365, F0366]
keywords: [compact columns, tile layout, catalog counts]

Counts for the chosen catalog, independent of its security validation.
-/
theorem widths :
    (15*28 + 149:ℕ) = 569 ∧ 35*16 < (569:ℕ) ∧ (569:ℕ) ≤ 36*16 ∧
    (568*1048576 + 384*2048:ℕ)*2 = 1137*2^20 + 2^19 ∧
    (36*2^10 + 7*2^10:ℕ) = 44032 ∧
    (22020096+1937408+15499264+217088:ℕ) = 39673856 ∧
    (39673856:ℕ)*5 < 207122432 := by decide

end Akita.Columns
