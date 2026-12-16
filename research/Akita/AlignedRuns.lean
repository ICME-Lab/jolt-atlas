import Akita.RepeatBlocks

/-! I0371. One aligned run of identical copies per physical row chunk.
Addresses use little-endian bits. -/
namespace Akita.AlignedRuns
open Finset QuotientReads RepeatBlocks
variable {F A B : Type*} [Field F]

/--
id: F2556
from: [I0371, F0918, E02697]
keywords: [alignment, repeated chunks, dyadic layout, weighted lengths]

Sorting by decreasing exponent preserves alignment for arbitrary
nonnegative copy counts, including zero.
-/
theorem aligned (a : ℕ) (runs : List (ℕ × ℕ)) (h : ∀ v ∈ runs, a ≤ v.1) :
    2^a ∣ (runs.map (fun v => (2:ℕ)^v.1*v.2)).sum := by
  induction runs with
  | nil => simp
  | cons v vs ih =>
    simp only [List.map_cons, List.sum_cons]
    exact dvd_add (dvd_mul_of_dvd_left (pow_dvd_pow 2 (h v (by simp))) _)
      (ih fun u hu => h u (by simp [hu]))

/--
id: F2557
from: [I0371, F0919, E02697, E02698]
keywords: [mixed cells, crossing count, dyadic cut, block quotient]

The number of cells containing an interior cut never exceeds
the number of cut addresses, including coincident quotients.
-/
theorem crossing (cuts cells : Finset ℕ) (n : ℕ)
    (h : ∀ i ∈ cells, ∃ k ∈ cuts, i*n < k ∧ k < (i+1)*n) :
    cells.card ≤ cuts.card := by
  refine le_trans (card_le_card ?_) (card_image_le (f := fun k => k/n) (s := cuts))
  intro i hi
  obtain ⟨k,hk,l,r⟩ := h i hi
  exact mem_image.mpr ⟨k,hk,Nat.div_eq_of_lt_le (le_of_lt l) r⟩

/--
id: F2558
from: [I0371, F2553, E02697, E02698]
keywords: [periodic array, sibling reduction, repeated factors, multilinear fold]

On any run of complete rows, folding adjacent pairs by any map
requires only the reduced copy of the low row array.
-/
theorem periodic (p : ℕ) (hp : 0<p) (v : ℕ → A) (g : A → A → B) (i : ℕ) :
    liftPair g (fun j => v (j%(2*p))) i = liftPair g v (i%p) := by
  have e (b : ℕ) (hb : b<2) : (2*i+b)%(2*p) = 2*(i%p)+b := by
    have h := Nat.mod_lt i hp
    have eq : 2*i+b = (2*p)*(i/p) + (2*(i%p)+b) := by
      calc
        _ = 2*(i%p+p*(i/p))+b := by rw [Nat.mod_add_div]
        _ = _ := by ring
    rw [eq,Nat.mul_add_mod,Nat.mod_eq_of_lt (by omega)]
  have h := e 0 (by decide)
  simp only [add_zero] at h
  simp only [liftPair,h,e 1 (by decide)]

def pref (x : List F) (k : ℕ) := (masses x k).1

/--
id: F2559
from: [I0371, F0784, F2554, E02698]
keywords: [prefix sum, equality weights, strict left mass, interval mask]

The first cached coordinate is the exact weight of the strict
prefix, including an empty prefix or the full capacity.
-/
theorem leftMass (x : List F) (k : ℕ) (ok : k ≤ 2^x.length) :
    pref x k = ∑ i ∈ range k, weight x i := by
  have e := RepeatBlocks.eval x k 1 0 0
  obtain ⟨l,m,n,h⟩ : ∃ l m n, masses x k = (l,m,n) := ⟨_,_,_,rfl⟩
  simp [dense,cut,h] at e
  rw [pref,h,← e,← Nat.add_sub_of_le ok,sum_range_add]
  have high : (∑ j ∈ range (2^x.length-k), if k+j<k then weight x (k+j) else 0) = 0 :=
    sum_eq_zero fun _ _ => if_neg (by omega)
  rw [high,add_zero]
  exact sum_congr rfl fun _ hi => if_pos (mem_range.mp hi)

/--
id: F2560
from: [I0371, F0784, F0920, F2559, E02697]
keywords: [repeated reads, consecutive copies, high interval, aligned terminal, low coordinates]

One high interval weight times a single low read accounts for
all copies, with no need to align the repeat count itself.
-/
theorem run (x y : List F) (k n : ℕ) (fit : k+n ≤ 2^y.length) (v : ℕ → F) :
    (∑ j ∈ range n, ∑ i ∈ range (2^x.length),
      weight (x++y) (2^x.length*(k+j)+i) * v i) =
      (pref y (k+n)-pref y k)*QuotientReads.bind x v 0 := by
  rw [leftMass _ _ fit,leftMass _ _ (by omega),sum_range_add,add_sub_cancel_left,
    dense,sum_mul]
  apply sum_congr rfl
  intro j hj
  rw [mul_sum]
  apply sum_congr rfl
  intro i hi
  rw [PackedForest.factorWeight _ _ _ _ (mem_range.mp hi),mul_zero,zero_add]
  ring

def overlap : List F → List F → F
  | x::xs, y::ys => ((1-x)*(1-y)+x*y)*overlap xs ys
  | _, _ => 1

/--
id: F2561
from: [I0371, F0784, F0920, E02698]
keywords: [equality polynomial, overlap, physical point, coefficient extension]

Evaluate the low-coordinate coefficient extension without scanning the rows.
-/
theorem pair (x y : List F) (len : y.length = x.length) :
    (∑ i ∈ range (2^x.length), weight x i * weight y i) = overlap x y := by
  induction x generalizing y with
  | nil =>
    simp only [List.length_nil,List.length_eq_zero_iff] at len
    simp [len,weight,overlap]
  | cons a xs ih =>
    cases y with
    | nil => simp at len
    | cons b ys =>
      simp only [List.length_cons,Nat.succ.injEq] at len
      have evens (n : ℕ) (f : ℕ → F) :
          ∑ i ∈ range (2*n), f i = ∑ j ∈ range n, (f (2*j)+f (2*j+1)) := by
        induction n with
        | zero => simp
        | succ n hp => rw [Nat.mul_succ,sum_range_succ,sum_range_succ,hp,sum_range_succ,add_assoc]
      rw [List.length_cons,pow_succ',evens,overlap,← ih ys len,mul_sum]
      apply sum_congr rfl
      intro j hj
      simp only [weight,show 2*j%2=0 by omega, show (2*j+1)%2=1 by omega,
        show (2*j+1)/2=j by omega, show 2*j/2=j by omega, if_true, one_ne_zero, if_false]
      ring

/--
id: F2562
from: [I0371, F0920, F2560, F2561, E02698]
keywords: [physical read, virtual expansion, verifier reduction, coefficient mask, high address]

Contract one physical interval against its public virtual coefficient.
The physical index p can differ from the virtual start k.
-/
theorem terminal (x y r s : List F) (len : r.length = x.length) (p k n : ℕ) :
    (∑ i ∈ range (2^x.length), weight (r++s) (2^x.length*p+i) *
      ((pref y (k+n)-pref y k)*weight x i)) =
      weight s p * (pref y (k+n)-pref y k) * overlap x r := by
  rw [← pair x r len,mul_sum]
  apply sum_congr rfl
  intro i hi
  rw [← len] at hi ⊢
  rw [PackedForest.factorWeight _ _ _ _ (mem_range.mp hi)]
  ring

/--
id: F2563
from: [I0371, E02697, E02698]
keywords: [geometric series, integer halving, row work, product layer]

Integer halving costs at most twice the initial length in total.
-/
theorem halves (n d : ℕ) : (∑ h ∈ range d, n/2^h) ≤ 2*n := by
  induction d generalizing n with
  | zero => simp
  | succ d ih =>
    rw [sum_range_succ',pow_zero,Nat.div_one]
    simp_rw [pow_succ',← Nat.div_div_eq_div_mul]
    have := ih (n/2)
    omega

/--
id: F2564
from: [I0371, F2557, F2558, F2563, E02698]
keywords: [row cost, sumcheck round, product layer, geometric series, boundary allowance]

Across two nested depths, row work decays geometrically twice.
One fixed allowance per pair of depths suffices for the cuts.
-/
theorem visits (m c d : ℕ) :
    (∑ h ∈ range d, ∑ i ∈ range d, (m/2^h/2^i+c)) ≤ 4*m+d*(d*c) := by
  simp only [sum_add_distrib,sum_const,card_range,smul_eq_mul]
  apply Nat.add_le_add_right
  calc
    _ ≤ ∑ h ∈ range d, 2*(m/2^h) := sum_le_sum fun _ _ => halves _ _
    _ = 2*∑ h ∈ range d, m/2^h := (mul_sum ..).symm
    _ ≤ 2*(2*m) := Nat.mul_le_mul_left _ (halves m d)
    _ = _ := by ring

end Akita.AlignedRuns
