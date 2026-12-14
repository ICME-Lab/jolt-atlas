import Akita.Checkpoint

/-! I0186. Four root products stay distinct. Only the upper levels
are kept at once. Both local endpoints are sent before a fresh fold. -/
namespace Akita.CutForest
open Finset LowProjection QuotientReads
variable {F I : Type*} [Field F]

def cell (n : ℕ) (x : ℕ → F) (i : ℕ) := ∏ j ∈ range n, x (n*i+j)

/--
id: F1137
from: [I0186]
keywords: [product tree, cut, aligned cells]

The product of contiguous cell products equals the original product with the same leaf order.
-/
theorem cells (n m : ℕ) (x : ℕ → F) :
    (∏ i ∈ range m, cell n x i) = ∏ j ∈ range (n*m), x j := by
  induction m with
  | zero => simp
  | succ m ih =>
    rw [prod_range_succ,ih,Nat.mul_succ,prod_range_add]
    rfl

/--
id: F1138
from: [I0186, F1137]
keywords: [product tree, padding, identity element]

Additional constant-one cells preserve every root independently of the unused length.
-/
theorem unitTail (n m p : ℕ) (x : ℕ → F) :
    (∏ i ∈ range (m+p), if i < m then cell n x i else 1) =
      ∏ j ∈ range (n*m), x j := by
  rw [prod_range_add,← cells]
  have one : (∏ j ∈ range p, if m+j < m then cell n x (m+j) else 1) = 1 :=
    prod_eq_one (fun i _ => if_neg (by omega))
  rw [one,mul_one]
  exact prod_congr rfl fun i hi => if_pos (mem_range.mp hi)

/--
id: F1139
from: [I0186]
keywords: [padding, counterexample, product comparison]

A zero pad can erase any discrepancy in a scalar product. A unit pad preserves equality in both directions.
-/
theorem padZero : (∃ x y : ℚ, x ≠ y ∧ x*(0-0) = y*(0-0)) ∧
    ∀ x y : ℚ, x*1 = y*1 → x = y := by
  exact ⟨⟨0,1,by norm_num⟩,by simp⟩

/--
id: F1140
from: [I0186, F0784]
keywords: [multilinear evaluation, partition of unity]

The equality weights on a complete cube sum to one at every field point.
-/
theorem mass (x : List F) : (∑ i ∈ range (2^x.length), weight x i) = 1 := by
  have one (y : List F) (k : ℕ) : QuotientReads.bind y (fun _ => 1) k = 1 := by
    induction y with
    | nil => rfl
    | cons a y ih => simpa [QuotientReads.bind,mix] using ih
  simpa [dense] using one x 0

/--
id: F1141
from: [I0186, F0784]
keywords: [product tree, low bits, endpoint]

A leading Boolean coordinate exposes one endpoint after a low-bit projection, including when no low coordinates remain.
-/
theorem tap (x : List F) (a : ℕ → F) (k : ℕ) (b : ℕ) (hb : b < 2) :
    QuotientReads.bind ((b : F) :: x) a k =
      ∑ i ∈ range (2^x.length), weight x i * a (2*(2^x.length*k+i)+b) := by
  rw [QuotientReads.bind,dense]
  rcases (show b = 0 ∨ b = 1 by omega) with rfl|rfl <;> simp [mix]

def idx (x u r : List F) (i d j h : ℕ) :=
  2^x.length * (2^u.length*(2^r.length*h+j)+d)+i

/--
id: F1142
from: [I0186, F0920]
keywords: [tensor product, little-endian ordering, mixed depth]

In the four aligned bit intervals, the address and group weights factor from the two free coordinates.
-/
theorem scatter (x u r v : List F) (i d j h : ℕ)
    (hi : i < 2^x.length) (hd : d < 2^u.length) (hj : j < 2^r.length) :
    weight (x ++ (u ++ (r ++ v))) (idx x u r i d j h) =
      (weight u d * weight v h) * (weight r j * weight x i) := by
  rw [idx, PackedForest.factorWeight _ _ _ _ hi, PackedForest.factorWeight _ _ _ _ hd,
    PackedForest.factorWeight _ _ _ _ hj]
  ring

def endpoint (x u r : List F) (a : ℕ → F) (b d h : ℕ) :=
  ∑ j ∈ range (2^r.length), weight r j *
    QuotientReads.bind ((b : F) :: x) a (2^u.length*(2^r.length*h+j)+d)

/--
id: F1143
from: [I0186, F1141, F1142]
keywords: [product tree, mixed depth, sparse evaluation]

Every aligned local endpoint contributes its fixed-address weight times a local projection to the corresponding global side.
-/
theorem tile (x u r v : List F) (a : ℕ → F) (b d h : ℕ)
    (hb : b < 2) (hd : d < 2^u.length) :
    (∑ j ∈ range (2^r.length), ∑ i ∈ range (2^x.length),
      weight (x ++ (u ++ (r ++ v))) (idx x u r i d j h) *
        a (2 * idx x u r i d j h + b)) =
      weight u d * weight v h * endpoint x u r a b d h := by
  rw [endpoint,mul_sum]
  refine sum_congr rfl fun j hj => ?_
  rw [tap _ _ _ _ hb,mul_sum,mul_sum]
  refine sum_congr rfl fun i hi => ?_
  rw [scatter _ _ _ _ _ _ _ _ (mem_range.mp hi) hd (mem_range.mp hj)]
  unfold idx
  ring

/--
id: F1144
from: [I0186]
keywords: [padding, sparse evaluation, partition of unity]

A constant-one complement can be added using just the real weights and no inverse.
-/
theorem fill (s : Finset I) (w a : I → F) (p : Finset ℕ) (v : ℕ → F)
    (partition : (∑ i ∈ s, w i) + (∑ j ∈ p, v j) = 1) :
    (∑ i ∈ s, w i * a i) + (∑ j ∈ p, v j * 1) =
      1 + ∑ i ∈ s, w i * (a i - 1) := by
  simp only [mul_sub,mul_one,sum_sub_distrib]
  linear_combination partition

def joined (s : Finset I) (w a : I → F) := 1 + ∑ i ∈ s, w i*(a i-1)

/--
id: F1145
from: [I0186, F0978]
keywords: [affine interpolation, product tree, padding]

The expression with the implied one padding commutes with an affine fold of its endpoints.
-/
theorem exchange (s : Finset I) (w a b : I → F) (t : F) :
    mix t (joined s w a) (joined s w b) = joined s w (fun i => mix t (a i) (b i)) := by
  have sub (i : I) : mix t (a i) (b i) - 1 = mix t (a i-1) (b i-1) := by unfold mix; ring
  unfold joined
  simp only [sub]
  rw [MultipleRoots.endpoints]
  unfold mix
  ring

/--
id: F1146
from: [I0186, F0931]
keywords: [sumcheck, shared challenge, affine error]

One bad endpoint before the draw costs at most one field root if all local claims are checked at the same fresh challenge.
-/
theorem localRisk [Fintype F] [DecidableEq F] (x y l r : I → F) (s : Finset I)
    (bad : ∃ i ∈ s, x i ≠ l i ∨ y i ≠ r i)
    (ok : Finset F) (check : ∀ t ∈ ok, ∀ i ∈ s, mix t (x i) (y i) = mix t (l i) (r i)) :
    Suffix.bound (Suffix.Q F) 1 ok := by
  obtain ⟨i,hi,ne⟩ := bad
  refine PackedForest.errors (x i-l i) (y i-r i)
    (ne.imp sub_ne_zero.mpr sub_ne_zero.mpr) ok ?_
  intro t ht
  have eq := check t ht i hi
  unfold mix at eq
  linear_combination eq

/--
id: F1147
from: [I0186]
keywords: [adaptive endpoint, counterexample, sumcheck]

Two opposite endpoint discrepancies can cancel on both global sides and pass both local interpolations when the draw is already known.
-/
theorem lost (t : F) :
    ∃ a b : F, (a ≠ 0 ∨ b ≠ 0) ∧ mix t a b = 0 ∧
      mix t (-a) (-b) = 0 ∧ a+(-a) = 0 ∧ b+(-b) = 0 := by
  refine ⟨t,t-1,?_,by unfold mix; ring,by unfold mix; ring,add_neg_cancel _,add_neg_cancel _⟩
  by_cases z : t = 0
  · right
    simp [z]
  exact .inl z

/--
id: F1148
from: [I0186]
keywords: [range histogram, mixed depth, Qwen3-0.6B]

The four distinct comparisons contain the indicated real words in ten local trees and fit with the stated unit padding.
-/
theorem units :
    let real := 3*2^26 + 2^25 + 2^22 + 2^21 + 2^20
    real = 7*(200*128*1024 + 8*1024^2) ∧
    4*real = 968884224 ∧ real + 25*2^20 = 2^28 ∧
    6*2^27 + 2^27 + 2^24 + 2^23 + 2^22 = 4*real := by decide

def suffixFields (d n : ℕ) := 2 + ∑ j ∈ Ico d n, (2*j+1)

/--
id: F1149
from: [I0186, F0989]
keywords: [sumcheck, product tree, proof size]

The local suffix costs two endpoints plus the difference of squared depths.
-/
theorem tailSize (n d : ℕ) (lo : 1 ≤ d) (hi : d ≤ n) :
    suffixFields d n + d^2 = 2+n^2 := by
  have h := (MultipleRoots.length d n lo hi).1
  unfold MultipleRoots.joined at h
  unfold suffixFields
  omega

def original := 6*MultipleRoots.joined 1 27 + MultipleRoots.joined 2 27 +
  MultipleRoots.joined 2 24 + MultipleRoots.joined 2 23 + MultipleRoots.joined 2 22

def cut (c : ℕ) := MultipleRoots.joined 2 (30-c) +
  7*suffixFields (27-c) 27 + suffixFields (24-c) 24 + suffixFields (23-c) 23 + suffixFields (22-c) 22

/--
id: F1150
from: [I0186, F0989, F1149]
keywords: [sumcheck, product tree, communication, Qwen3-0.6B]

The two proposed cut depths save 59,568 and 53,856 application bytes at 16 bytes per field element.
-/
theorem costs :
    original = 6698 ∧ cut 5 = 2975 ∧ cut 6 = 3332 ∧
    16*(original-cut 5) = 59568 ∧ 16*(original-cut 6) = 53856 := by
  have main (d n : ℕ) (lo : 1 ≤ d) (hi : d ≤ n) :
      MultipleRoots.joined d n = 2^d+n^2-d^2 := by
    have := (MultipleRoots.length d n lo hi).1
    omega
  have rest (d n : ℕ) (lo : 1 ≤ d) (hi : d ≤ n) :
      suffixFields d n = 2+n^2-d^2 := by
    have := tailSize n d lo hi
    omega
  have a : original = 6698 := by
    unfold original
    rw [main 1 27 (by decide) (by decide), main 2 27 (by decide) (by decide),
      main 2 24 (by decide) (by decide), main 2 23 (by decide) (by decide), main 2 22 (by decide) (by decide)]
    decide
  have b (k : ℕ) (hk : k = 5 ∨ k = 6) :
      cut k = 2^2+(30-k)^2-2^2 + 7*(2+27^2-(27-k)^2) +
        (2+24^2-(24-k)^2) + (2+23^2-(23-k)^2) + (2+22^2-(22-k)^2) := by
    unfold cut
    rw [main,rest,rest,rest,rest] <;> omega
  rw [a,b 5 (.inl rfl),b 6 (.inr rfl)]
  decide

/--
id: F1151
from: [I0186, F1023]
keywords: [product tree, peak memory, upper levels]

These upper-level storage counts and a lower-stage buffer bound are smaller than a full 27-level field tree.
-/
theorem upperSpace :
    Checkpoint.slots 25 * 16 = 1073741792 ∧ Checkpoint.slots 24 * 16 = 536870880 ∧
    16*2^25 + 2*2^27 < 1073741792 ∧ 1073741792 < 16*(2^27-2) := by
  have a := Checkpoint.layers 25
  have b := Checkpoint.layers 24
  omega

end Akita.CutForest
