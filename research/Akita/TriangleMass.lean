import Akita.PublicPages
import Akita.CutForest

/-! I0762. Rows and columns each use low bits first. A tie after
processing a prefix carries its previous value to the next bit. -/
namespace Akita.TriangleMass
open Finset QuotientReads
variable {F : Type*} [Field F]

def cmp (d : F) (i j : ℕ) : F := if i < j then 1 else if i = j then d else 0
def step (r c d : F) := (1-r)*c + ((1-r)*(1-c) + r*c)*d
def walk : List F → List F → F → F
  | r::rs, c::cs, d => walk rs cs (step r c d)
  | _, _, d => d

/--
id: F5696
from: [I0762, I0363, F1003, E05413]
keywords: [strict triangle, little endian, comparator, arbitrary tie weight]

Two new low bits move the tie weight. Different higher addresses
already determine the result and are unaffected by these bits.
-/
theorem cell (r c d a b : F) (i j : ℕ) :
    ((1-r)*a*((1-c)*b)*cmp d (2*i) (2*j) +
      (1-r)*a*(c*b)*cmp d (2*i) (2*j+1)) +
    (r*a*((1-c)*b)*cmp d (2*i+1) (2*j) +
      r*a*(c*b)*cmp d (2*i+1) (2*j+1)) =
    a*b*cmp (step r c d) i j := by
  rcases lt_trichotomy i j with h | h | h <;>
    unfold cmp step <;> split_ifs <;> first | omega | ring

/--
id: F5697
from: [I0762, F0784, F0991, F2561, F5696]
keywords: [triangle mass, strict upper triangle, multilinear extension, low bits]

For equal widths the two-dimensional equality-weighted comparison
is a scan with one field element of state. Use zero for strict order
and one for inclusive order.
-/
theorem scan (rs cs : List F) (len : cs.length = rs.length) (d : F) :
    (∑ i ∈ range (2^rs.length), ∑ j ∈ range (2^cs.length),
      weight rs i * weight cs j * cmp d i j) = walk rs cs d := by
  induction rs generalizing cs d with
  | nil =>
    simp only [List.length_nil,List.length_eq_zero_iff] at len
    simp [len,weight,cmp,walk]
  | cons r rs ih =>
    cases cs with
    | nil => simp at len
    | cons c cs =>
      simp only [List.length_cons,Nat.succ.injEq] at len
      rw [walk,← ih cs len,List.length_cons,List.length_cons,pow_succ,pow_succ,
          PublicPages.rectangle]
      refine sum_congr rfl fun i _ => ?_
      simp_rw [PublicPages.rectangle (2^cs.length) 2]
      rw [sum_comm]
      refine sum_congr rfl fun j _ => ?_
      simp only [sum_range_succ,sum_range_zero,zero_add,Nat.add_zero,
        weight,show 2*i%2=0 by omega,show (2*i+1)%2=1 by omega,
        show 2*j%2=0 by omega,show (2*j+1)%2=1 by omega,
        show 2*i/2=i by omega,show (2*i+1)/2=i by omega,
        show 2*j/2=j by omega,show (2*j+1)/2=j by omega,
        if_true,one_ne_zero,if_false]
      exact cell r c d (weight rs i) (weight cs j) i j

/--
id: F5698
from: [I0762, F1140, F5666, F5697, E05413]
keywords: [public orientation, triangle mass, conditional reference, independent heads]

Replacing the unit marker by u on the reversed side changes only
the strict triangle. Any independent high head bits sum out.
-/
theorem square (rs cs hs : List F) (len : cs.length = rs.length)
    (x : ℕ → ℕ → ℕ → F) (s u : F) :
    (∑ h ∈ range (2^hs.length), weight hs h *
      ∑ i ∈ range (2^rs.length), ∑ j ∈ range (2^cs.length),
        weight rs i * weight cs j *
          ((x h i j + s*u*cmp 0 i j) - (x h i j + s*cmp 0 i j))) =
    s*(u-1)*walk rs cs 0 := by
  have total (v : F) : (∑ h ∈ range (2^hs.length), weight hs h) * v = v := by
    rw [CutForest.mass,one_mul]
  rw [← scan rs cs len,← total (s*(u-1)*_),sum_mul]
  refine sum_congr rfl fun h _ => ?_
  rw [mul_assoc]
  congr 1
  simp only [mul_sum]
  refine sum_congr rfl fun i _ => sum_congr rfl fun j _ => ?_
  ring

/--
id: F5699
from: [I0762, F1140, F5666, E05413]
keywords: [public orientation, extra column, conditional reference, equality mass]

Every entry of the extra column is reversed. Both row and head
bits therefore disappear from the reference difference.
-/
theorem column (ys : List F) (x : ℕ → F) (s u : F) :
    (∑ i ∈ range (2^ys.length), weight ys i * ((x i + s*u) - (x i + s))) =
    s*(u-1) := by
  calc
    _ = (∑ i ∈ range (2^ys.length), weight ys i) * (s*(u-1)) := by
      rw [sum_mul]
      refine sum_congr rfl fun i _ => ?_
      ring
    _ = _ := by rw [CutForest.mass,one_mul]

end Akita.TriangleMass
