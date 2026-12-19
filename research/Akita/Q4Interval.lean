import Akita.Q4Finish

/-! I0797. Complete ordered trees, without enumerating their
possibly very large labels. -/
namespace Akita.Q4Interval
open Finset Q4Path Q4Rational Q4Bits Q4Scatter RowCheck
open PairedTrees (Tree)

noncomputable section
variable {I : Type} {n : ℕ}

def nat (x : Row n) := ((cube n).symm x).val
def num (b : Bool) := if b then 1 else 0

/--
id: F6266
from: [I0797, F6050, F6161]
keywords: [numeric address, Boolean cube, little endian, inverse]

The index of a row really is the inverse of the reader's bit order.
-/
theorem index (i : ℕ) (h : i<2^n) : nat (bits n i)=i :=
  congrArg Fin.val ((cube n).symm_apply_apply ⟨i,h⟩)

/--
id: F6267
from: [I0797, F6160, F6266]
keywords: [sibling, low bit, tree walk, child index]

Inserting a bit at the start of a point gives the two adjacent
children of a node in increasing order.
-/
theorem prepend (x : Row n) (b : Bool) :
    nat (Fin.cons b x)=2*nat x+num b := by
  have lt : nat x<2^n := ((cube n).symm x).isLt
  have d : num b<2^1 := by cases b <;> decide
  have e : Fin.cons b x=bits (n+1) (2^1*nat x+num b) := by
    funext i
    refine Fin.cases ?_ (fun j => ?_) i
    · rw [bits,Fin.cons_zero,Nat.testBit_two_pow_mul_add _ d,Fin.val_zero,if_pos (by decide)]
      cases b <;> decide
    rw [bits,Fin.cons_succ,Fin.val_succ,Nat.testBit_two_pow_mul_add _ d,if_neg (by omega)]
    rw [show j.val+1-1=j.val by omega]
    exact (congrFun ((cube n).apply_symm_apply x) j).symm
  rw [e,index _ (by rw [pow_succ]; omega),pow_one]

def window (p : ℕ → I) : ℕ → ℕ → PairedTrees.Tree I
  | 0, i => .leaf (p i)
  | k+1, i => .node (window p k (2*i)) (window p k (2*i+1))
def forest (n k : ℕ) (p : ℕ → I) : Forest I n :=
  fun x => window p k (nat x)

/--
id: F6268
from: [I0797, F5984, F6267]
keywords: [grow, complete forest, consecutive nodes, adjacent windows]

Growing the forest once converts an address bit into one more
level of the tree. The remaining bits keep their original order.
-/
theorem growOne (p : ℕ → I) (k : ℕ) :
    grow (forest (n+1) k p)=forest n (k+1) p := by
  funext i
  rw [grow,forest,forest,forest,prepend,prepend,window]
  simp only [num,Bool.false_eq_true,if_false,if_true,add_zero]

/--
id: F6269
from: [I0797, F6266, F6268]
keywords: [final siblings, root, linear enumeration, no omissions]

The root contains one more pair of subtrees. The terminal forest
uses exactly the posted physical array.
-/
theorem first (p : ℕ → I) (k : ℕ) :
    Q4Path.root (forest 1 k p)=window p (k+1) 0 ∧
    forest n 0 p=single (p ∘ nat) := by
  unfold Q4Path.root
  rw [growOne,forest]
  have z : nat (fun _ : Fin 0 => false)=0 :=
    Nat.eq_zero_of_le_zero (Nat.le_of_lt_succ ((cube 0).symm _).isLt)
  rw [z]
  exact ⟨rfl,rfl⟩

/--
id: F6270
from: [I0797, F6010, F6268]
keywords: [binary window, multiset, duplicate leaves, powers of two]

Every subtree covers a contiguous interval, with full multiplicity
even if p is not injective.
-/
theorem block (p : ℕ → I) (k i : ℕ) :
    leaves (window p k i)=∑ j ∈ range (2^k), ({p (2^k*i+j)} : Multiset I) := by
  induction k generalizing i with
  | zero => simp [window,leaves]
  | succ k ih =>
    rw [window,leaves,ih,ih,pow_succ,show 2^k*2=2^k+2^k by omega,sum_range_add]
    apply congrArg₂ (· + ·)
    · exact sum_congr rfl fun _ _ => by ring_nf
    exact sum_congr rfl fun _ _ => by ring_nf

/--
id: F6271
from: [I0797, F6269, F6270]
keywords: [root multiplicity, binary forest, finite domain]

Root coverage is the full array with its original order forgotten.
-/
theorem all (p : ℕ → I) (k : ℕ) :
    leaves (Q4Path.root (forest 1 k p))=∑ j : Fin (2^(k+1)), ({p j.val} : Multiset I) := by
  rw [(first (n:=0) p k).1,block,Fin.sum_univ_eq_sum_range (fun i => ({p i} : Multiset I))]
  simp only [mul_zero,zero_add]

end
end Akita.Q4Interval
