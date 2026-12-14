import Akita.PublicPages
import Akita.PackedForest

/-! I0177. Read the public coefficient of a paired octal run by a
carry on its affine address and a borrow on its absolute time. -/
namespace Akita.TerminalDigits
open Finset
open QuotientReads (weight)
variable {F : Type*} [Field F]

def gate (x : F) (b : ℕ) := if b%2=0 then 1-x else x

def read (ys : List F) (t : ℕ → F) (v : ℕ) := weight ys v * t (v / 2^ys.length)

def total (h l c b : ℕ) := h%2 + l*b + c
def next (h l n : ℕ) (s : ℕ × ℕ) (b : ℕ) :=
  (total h l s.1 b / 2, if b < n%2 + s.2 then 1 else 0)
def states (l : ℕ) := range (l+1) ×ˢ range 2

/--
id: F1001
from: [I0177, F0784]
keywords: [multilinear evaluation, plane address, little-endian equality]

Read one bit of a plane without losing the polynomial index above the equality bits.
-/
theorem readBit (y : F) (ys : List F) (t : ℕ → F) (v : ℕ) :
    read (y::ys) t v = gate y v * read ys t (v/2) := by
  rw [read,read,weight,gate,List.length_cons,pow_succ',Nat.div_div_eq_div_mul,mul_assoc]

/--
id: F1002
from: [I0177]
keywords: [affine index, carry, digit stride]

The low output bit and the remaining affine address follow from the current input bit and carry.
-/
theorem address (h l i c b : ℕ) :
    (h+l*(2*i+b)+c)%2 = total h l c b % 2 ∧
    (h+l*(2*i+b)+c)/2 = h/2 + l*i + total h l c b / 2 := by
  rw [show l*(2*i+b)=2*(l*i)+l*b by ring]
  unfold total
  omega

/--
id: F1003
from: [I0177]
keywords: [prefix bound, borrow, binary comparison]

The low time bit propagates one borrow for the strict upper bound.
-/
theorem borrow (n i d b : ℕ) (hd : d < 2) (hb : b < 2) :
    2*i+b < n+d ↔ i < n/2 + (if b < n%2+d then 1 else 0) := by
  split <;> omega

/--
id: F1004
from: [I0177]
keywords: [bounded state, binary addition, selector, carry]

One bit preserves the state space of two borrow values and L+1 carry values for stride L.
-/
theorem bounded (h l n : ℕ) (s : ℕ × ℕ) (hs : s ∈ states l) (b : ℕ) (hb : b ∈ range 2) :
    next h l n s b ∈ states l := by
  simp only [states,mem_product,mem_range] at hs hb ⊢
  have m : l*b ≤ l := by
    have : b=0 ∨ b=1 := by omega
    rcases this with e|e <;> simp [e]
  unfold next total
  simp only
  split <;> omega

def val (xs ys : List F) (t : ℕ → F) (h l n : ℕ) (s : ℕ × ℕ) :=
  ∑ i ∈ range (2^xs.length), if i < n+s.2 then
    weight xs i * read ys t (h+l*i+s.1) else 0

/--
id: F1005
from: [I0177, F0991, F1001, F1002, F1003]
keywords: [digit plane, binary transition, time weight, carry]

Splitting the time sum at its first bit gives two outgoing transitions with their time and plane weights.
-/
theorem step (x y : F) (xs ys : List F) (t : ℕ → F)
    (h l n : ℕ) (s : ℕ × ℕ) (hd : s.2 < 2) :
    val (x::xs) (y::ys) t h l n s =
      ∑ b ∈ range 2, gate x b * gate y (total h l s.1 b) *
        val xs ys t (h/2) l (n/2) (next h l n s b) := by
  unfold val
  rw [List.length_cons,pow_succ,PublicPages.rectangle,sum_comm]
  refine sum_congr rfl fun b hb => ?_
  rw [mul_sum]
  refine sum_congr rfl fun i _ => ?_
  have e := address h l i s.1 b
  simp only [next,borrow n i s.2 b hd (mem_range.mp hb),mul_ite,mul_zero]
  rw [readBit,weight,Nat.mul_add_div (by decide : 0<2),
        Nat.div_eq_of_lt (mem_range.mp hb),Nat.add_zero,e.2]
  simp only [gate,Nat.mul_add_mod,e.1]
  refine ite_congr rfl (fun _ => ?_) (fun _ => rfl)
  ring

def move (x y : F) (h l n : ℕ) (m : ℕ × ℕ → F) (r : ℕ × ℕ) :=
  ∑ s ∈ states l, ∑ b ∈ range 2, if next h l n s b = r then
    m s * (gate x b * gate y (total h l s.1 b)) else 0

def calculate (xs ys : List F) (t : ℕ → F) (h l n : ℕ) (m : ℕ × ℕ → F) :=
  ∑ s ∈ states l, m s * val xs ys t h l n s

/--
id: F1006
from: [I0177, F1004, F1005]
keywords: [dynamic programming, carry propagation, state aggregation]

Masses reaching the same carry and borrow can be combined before computing any remaining bit.
-/
theorem transfer (x y : F) (xs ys : List F) (t : ℕ → F) (h l n : ℕ)
    (m : ℕ × ℕ → F) :
    calculate (x::xs) (y::ys) t h l n m =
      calculate xs ys t (h/2) l (n/2) (move x y h l n m) := by
  unfold calculate move
  simp only [sum_mul]
  conv_rhs => rw [sum_comm]
  refine sum_congr rfl fun s hs => ?_
  rw [step x y xs ys t h l n s (mem_range.mp (mem_product.mp hs).2),mul_sum]
  conv_rhs => rw [sum_comm]
  refine sum_congr rfl fun b hb => ?_
  have e := bounded h l n s hs b hb
  simp only [ite_mul,zero_mul]
  rw [sum_eq_single_of_mem _ e]
  · simp [mul_assoc]
  · intro i _ ne
    simp [Ne.symm ne]

/--
id: F1007
from: [I0177]
keywords: [terminal state, partial interval, polynomial index]

When no time bits remain, a live borrow or a positive remaining bound permits the high address read.
-/
theorem finish (ys : List F) (t : ℕ → F) (h l n : ℕ) (m : ℕ × ℕ → F) :
    calculate [] ys t h l n m =
    ∑ s ∈ states l, if 0 < n + s.2 then m s * read ys t (h+s.1) else 0 := by
  simp [calculate,val,weight,mul_ite]

def init (l : ℕ) (s : ℕ × ℕ) : F :=
  if s.1<l ∧ s.2=0 then 8^s.1 else 0

/--
id: F1008
from: [I0177]
keywords: [octal reconstruction, digit initialization, tagged projection]

Initialize the carry with the digit number and zero borrow, weighted by its octal place value.
-/
theorem start (xs ys : List F) (t : ℕ → F) (h l n : ℕ) :
    calculate xs ys t h l n (init l) =
      ∑ k ∈ range l, (8:F)^k * val xs ys t h l n (k,0) := by
  rw [calculate,states,sum_product,sum_range_succ]
  have last : ∀ j, init (F:=F) l (l,j)=0 := fun j => by simp [init]
  simp only [last,zero_mul,sum_const_zero,add_zero]
  refine sum_congr rfl fun i hi => ?_
  rw [sum_range_succ,sum_range_one]
  simp [init,mem_range.mp hi]

/--
id: F1009
from: [I0177, F1008]
keywords: [prefix difference, time interval, global tags]

Subtracting the two prefix calculations selects exactly the absolute times in the requested interval.
-/
theorem interval (xs ys : List F) (t : ℕ → F) (h l a b : ℕ) (hab : a ≤ b) :
    calculate xs ys t h l b (init l) - calculate xs ys t h l a (init l) =
     ∑ i ∈ range (2^xs.length), if a ≤ i ∧ i < b then
       weight xs i * ∑ k ∈ range l, (8:F)^k * read ys t (h+l*i+k) else 0 := by
  rw [start,start,← sum_sub_distrib]
  simp only [val,Nat.add_zero,mul_sum,← sum_sub_distrib]
  rw [sum_comm]
  refine sum_congr rfl fun i _ => ?_
  by_cases e : i<a
  · simp [e,lt_of_lt_of_le e hab,not_le.mpr e]
  by_cases f : i<b
  · simp only [e,f,le_of_not_gt e,and_self,ite_false,ite_true,mul_zero,sub_zero]
    exact sum_congr rfl fun k _ => by ring
  · simp [e,f]

/--
id: F1010
from: [I0177]
keywords: [affine address, absolute origin, prompt offset]

A constant origin adjustment preserves the digit offset relative to the first active time.
-/
theorem origin (h l a i k : ℕ) (ok : l*a ≤ h) (hi : a ≤ i) :
    h-l*a + l*i + k = h + l*(i-a) + k := by
  rw [Nat.mul_sub]
  have := Nat.mul_le_mul_left l hi
  omega

/--
id: F1011
from: [I0177]
keywords: [polynomial boundary, digit split, counterexample]

Even adjacent digits of one word can land in different polynomials.
-/
theorem splitWord :
    (16383+0 : ℕ)/16384 = 0 ∧ (16383+1 : ℕ)/16384 = 1 ∧ (16383+1 : ℕ)%16384 = 0 := by decide

/--
id: F1012
from: [I0177, F0920]
keywords: [winner coefficient, sparse update, high address]

For a labelled winner the correction factors into channel and plane weights.
-/
theorem sparse (row plane : List F) (r p : ℕ) (hr : r < 2^row.length) :
    weight (row++plane) (2^row.length*p+r) = weight row r * weight plane p :=
  PackedForest.factorWeight row plane p r hr

def run : List F → List F → (ℕ → F) → ℕ → ℕ → ℕ → (ℕ × ℕ → F) → F
  | [], ys, t, h, l, n, m =>
    ∑ s ∈ states l, if 0 < n + s.2 then m s * read ys t (h+s.1) else 0
  | _::_, [], _, _, _, _, _ => 0
  | x::xs, y::ys, t, h, l, n, m => run xs ys t (h/2) l (n/2) (move x y h l n m)

/--
id: F1013
from: [I0177, F1006, F1007]
keywords: [dynamic programming, complete recurrence, carry propagation]

Evaluating the bounded transition once per time bit yields the same value as summing directly from the initial state.
-/
theorem runValue (xs ys : List F) (t : ℕ → F) (h l n : ℕ) (m : ℕ × ℕ → F)
    (bits : xs.length ≤ ys.length) :
    run xs ys t h l n m = calculate xs ys t h l n m := by
  induction xs generalizing ys h n m with
  | nil => exact (finish ys t h l n m).symm
  | cons x xs ih =>
    cases ys with
    | nil => simp at bits
    | cons y ys =>
      rw [run,transfer]
      exact ih ys _ _ _ (by simpa using bits)

/--
id: F1014
from: [I0177, F1009, F1010, F1013]
keywords: [octal digit, terminal verification, equality polynomial, affine index]

Two bounded passes on an absolute time interval give the low digit coefficient for an arbitrary polynomial selector, including words that cross a boundary.
-/
theorem sweep (xs ys : List F) (t : ℕ → F) (h l a b : ℕ)
    (bits : xs.length ≤ ys.length) (hab : a ≤ b) (ok : l*a ≤ h) :
    run xs ys t (h-l*a) l b (init l) - run xs ys t (h-l*a) l a (init l) =
    ∑ i ∈ range (2^xs.length), if a ≤ i ∧ i < b then
       weight xs i * ∑ k ∈ range l, (8:F)^k * read ys t (h+l*(i-a)+k) else 0 := by
  rw [runValue _ _ _ _ _ _ _ bits,runValue _ _ _ _ _ _ _ bits,interval _ _ _ _ _ _ _ hab]
  refine sum_congr rfl fun i _ => ?_
  split
  · rename_i e
    apply congrArg (weight xs i * ·)
    exact sum_congr rfl fun k _ => by rw [origin h l a i k ok e.1]
  · rfl

/--
id: F1015
from: [I0177]
keywords: [carry cache, low bits, shift invariance]

Only the low bit of the origin enters a single mass update.
-/
theorem reuse (x y : F) (h l n j : ℕ) (m : ℕ × ℕ → F) :
    move x y (h+2*j) l n m = move x y h l n m := by
  funext r
  simp [move,next,total]

/--
id: F1016
from: [I0177]
keywords: [padding constraint, quadratic coefficient, partial polynomial]

The quadratic selector on a polynomial uses the suffix starting at the first unused absolute plane, also for wholly padded or wholly occupied polynomials.
-/
theorem padding (u p k : ℕ) (g : F) (w : ℕ → F) :
    (∑ i ∈ range p, (if u ≤ p*k+i then g else 0) * w i) =
    g * ∑ i ∈ range p with u-p*k ≤ i, w i := by
  rw [sum_filter,mul_sum]
  refine sum_congr rfl fun i _ => ?_
  by_cases e : u ≤ p*k+i
  · simp [e,show u-p*k ≤ i by omega]
  · simp [e,show ¬ u-p*k ≤ i by omega]

end Akita.TerminalDigits
