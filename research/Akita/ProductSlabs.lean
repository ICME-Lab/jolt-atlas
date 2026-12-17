import Akita.ExactStrips
import Akita.MultipleRoots
import Akita.TreeLedger

/-! I0573. Adapt the unequal-width forest to a two-pole scalar descent.
Within a slab all calls use parts of one point. Other slabs are independent. -/
namespace Akita.ProductSlabs
open Finset PackedForest
variable {F : Type*}

def spanOf (ds : List ℕ) := (ds.map (fun n => (2:ℕ)^n)).sum

def calls (x : List F) (pos : ℕ) : List ℕ → List (Call F)
  | [] => []
  | d::ds => ⟨x.take d,x.drop d,pos / 2^d⟩ :: calls x (pos + 2^d) ds

/--
id: F3847
from: [I0573, F0918, F0922, F0923]
keywords: [dyadic partition, mixed depths, packed forest, terminal address]

For each complete slab the cumulative offsets and the actual widths
construct the layout required by the previous mixed terminal results.
-/
theorem cover (x : List F) (ds : List ℕ)
    (order : ds.Pairwise (fun a b => b ≤ a)) (total : spanOf ds = 2^x.length) :
    layout x 0 (calls x 0 ds) ∧ (calls x 0 ds).map (fun c => c.lo.length) = ds := by
  suffices aux : ∀ us pre : List ℕ, us.Pairwise (fun a b => b ≤ a) →
      (∀ m ∈ us, ∀ n ∈ pre, m ≤ n) → spanOf pre + spanOf us = 2^x.length →
      layout x (spanOf pre) (calls x (spanOf pre) us) ∧
        (calls x (spanOf pre) us).map (fun c => c.lo.length) = us by
    simpa [spanOf] using aux ds [] order (by simp) (by simpa [spanOf] using total)
  intro us
  induction us with
  | nil =>
    intro pre _ _ h
    simpa [layout,calls,spanOf] using h
  | cons m us ih =>
    intro pre ordered earlier full
    obtain ⟨large,rest⟩ := List.pairwise_cons.mp ordered
    change spanOf pre + (2^m + spanOf us) = 2^x.length at full
    have dm : 2^m ∣ spanOf pre := aligned m pre (earlier m (by simp))
    have hm : m ≤ x.length :=
      (Nat.pow_le_pow_iff_right (by decide : 1 < 2)).mp (by omega)
    have next : spanOf (m::pre) = spanOf pre + 2^m := Nat.add_comm _ _
    obtain ⟨tail,widths⟩ := ih (m::pre) rest (by
      intro a ha n hn
      rcases List.mem_cons.mp hn with rfl|h
      · exact large a ha
      · exact earlier a (by simp [ha]) n h) (by rw [next]; omega)
    rw [next] at tail widths
    simp only [calls,layout,List.map_cons,List.length_take,min_eq_left hm]
    exact ⟨⟨(List.take_append_drop m x).symm,(Nat.mul_div_cancel' dm).symm,tail⟩,
      congrArg (List.cons m) widths⟩

/--
id: F3848
from: [I0573, F0922, F0923, F3847]
keywords: [two poles, shared word, GKR terminal, dyadic forest]

Use the same words at any two shifts and at the new point of this slab.
This identity requires a fresh evaluation of every component at that point.
-/
theorem repack [Field F] (a : ℕ → F) (x : List F) (ds : List ℕ)
    (order : ds.Pairwise (fun i j => j ≤ i)) (total : spanOf ds = 2^x.length) :
    (∀ z : F, (∏ i ∈ range (2^x.length), (z-a i)) =
      ((calls x 0 ds).map (root z a)).prod) ∧
    QuotientReads.bind x a 0 = ((calls x 0 ds).map (read a)).sum := by
  have h := (cover x ds order total).1
  exact ⟨fun z => roots a z x _ h,stitch a x _ h⟩

/--
id: F3849
from: [I0573, F2990]
keywords: [capped forest, tile alignment, residual length, greedy packing]

The earlier greedy choice preserves the low tile in both parts of the
padded stream. The same step can be repeated on a nonempty remainder.
-/
theorem tile (cap a n : ℕ) (h : a ≤ cap) (aligned : 2^a ∣ n) (pos : 0 < n) :
    let m := (2:ℕ)^min cap n.log2
    2^a ∣ m ∧ 2^a ∣ n-m ∧ n-m < n ∧ m+(n-m)=n := by
  obtain ⟨dv,le⟩ := ExactStrips.next cap a n h (Nat.le_of_dvd pos aligned)
  have hp : 0 < (2:ℕ)^min cap n.log2 := by positivity
  exact ⟨dv,Nat.dvd_sub aligned dv,by omega,Nat.add_sub_of_le le⟩

def rounds (b : ℕ) := ∑ d ∈ Ico 1 b, d
def draws (b : ℕ) := 1+b+rounds b+(b-1)
def sent (b : ℕ) := MultipleRoots.joined 1 b + (2*(b-1)+1)
def visits (b : ℕ) := rounds (b-11)+(b-12)

/--
id: F3850
from: [I0573, F1242]
keywords: [scalar sumcheck, triangular sum, GKR rounds]

The scalar ledger counts two units per weighted variable before the
extra corrected descent. Only the round count is used here.
-/
theorem twice (b : ℕ) (h : 1 ≤ b) : 2 * rounds b = (b-1)*b := by
  have c := TreeLedger.cost false 1 b h
  simpa [TreeLedger.charge,TreeLedger.units,rounds,sum_mul,mul_comm 2] using c

/--
id: F3851
from: [I0573, F0989, F3850]
keywords: [two poles, application challenge, field count, device readback]

After the two roots the copy bit is removed before the last level.
The depth b−1 occurs twice. With the inclusive 8192 cutoff, depths
from 12 through b−1 need 1 through b−12 reads, then b−12 again.
-/
theorem counts (b : ℕ) (h : 14 ≤ b) :
    2*draws b = b*(b+3) ∧ sent b = b*(b+2) ∧ 2*visits b = (b-12)*(b-9) := by
  have t := twice b (by omega)
  have u := twice (b-11) (by omega)
  have w := (MultipleRoots.length 1 b (by decide) (by omega)).1
  obtain ⟨k,rfl⟩ := Nat.exists_eq_add_of_le h
  simp only [draws,sent,visits,show 14+k-1=13+k by omega,
    show 14+k-11=3+k by omega,show 3+k-1=2+k by omega,
    show 14+k-12=2+k by omega,show 14+k-9=5+k by omega] at *
  norm_num at w
  constructor
  · nlinarith only [t]
  constructor
  · nlinarith only [w]
  · nlinarith only [u]

end Akita.ProductSlabs
