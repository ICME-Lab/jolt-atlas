import Akita.PublicPages

/-! I0768. Exact forward evaluations. The inverse, prime selection,
matrix products and CRT reconstruction are unchanged. -/
namespace Akita.FoldedTwist
open Finset
variable {F : Type*} [Field F]

def rev : ℕ → ℕ → ℕ
  | 0, _ => 0
  | s+1, b => rev s (b/2) + b%2 * 2^s

def node (x : ℕ → F) (ψ : F) (m h k j : ℕ) :=
  ∑ a ∈ range m, x (j+h*a) * (ψ^((2*k+1)*h))^a

def walk (x : ℕ → F) (ψ : F) : ℕ → ℕ → ℕ → ℕ → F
  | 0, _, _, j => x j
  | s+1, h, b, j =>
    let a := walk x ψ s (2*h) (b/2) j
    let t := ψ^((2*rev s (b/2)+1)*h) * walk x ψ s (2*h) (b/2) (j+h)
    if b%2=0 then a+t else a-t

/--
id: F5716
from: [I0768, E05430]
keywords: [bit reversal, twiddle address, transform depth]

The multiplier at any nonterminal step fits the twist table.
-/
theorem address (s b h : ℕ) (pos : 0 < h) :
    rev s b < 2^s ∧ (2*rev s b+1)*h < 2^(s+1)*h := by
  have bound (n i : ℕ) : rev n i < 2^n := by
    induction n generalizing i with
    | zero => simp [rev]
    | succ n ih =>
      have a := ih (i/2)
      rw [rev,pow_succ]
      rcases show i%2=0 ∨ i%2=1 by omega with h0|h1
      · rw [h0,zero_mul]; omega
      · rw [h1,one_mul]; omega
  have h0 := bound s b
  refine ⟨h0,Nat.mul_lt_mul_of_pos_right ?_ pos⟩
  rw [pow_succ]
  omega

/--
id: F5717
from: [I0768, F0991, E05430]
keywords: [negacyclic transform, strided polynomial, even odd decomposition]

A doubled evaluation splits into its two old strided evaluations
at the square of the new point. The odd part has a single multiplier.
-/
theorem split (x : ℕ → F) (r : F) (m h j : ℕ) :
    (∑ a ∈ range (m*2), x (j+h*a)*r^a) =
      (∑ i ∈ range m, x (j+2*h*i)*(r^2)^i) +
        r*(∑ i ∈ range m, x (j+h+2*h*i)*(r^2)^i) := by
  rw [PublicPages.rectangle,mul_sum,← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  rw [sum_range_succ,sum_range_succ,sum_range_zero,zero_add,Nat.add_zero,
    show j+h*(2*i)=j+2*h*i by ring,
    show j+h*(2*i+1)=j+h+2*h*i by ring,pow_succ,pow_mul]
  ring

/--
id: F5718
from: [I0768, F5717]
keywords: [twist fusion, negative root, butterfly, paired frequencies]

The branch with frequency k+m has the opposite multiplier and
identical child points. This is the only root property needed here.
-/
theorem branches (x : ℕ → F) (ψ : F) (m h k j : ℕ) (root : ψ^(m*2*h) = -1) :
    let a := node x ψ m (2*h) k j
    let t := ψ^((2*k+1)*h) * node x ψ m (2*h) k (j+h)
    node x ψ (m*2) h k j = a+t ∧ node x ψ (m*2) h (k+m) j = a-t := by
  have squ : (ψ^((2*k+1)*h))^2 = ψ^((2*k+1)*(2*h)) := by
    rw [← pow_mul]
    congr 1
    ring
  have opp : ψ^((2*(k+m)+1)*h) = -ψ^((2*k+1)*h) := by
    rw [show (2*(k+m)+1)*h=(2*k+1)*h+m*2*h by ring,pow_add,root,mul_neg_one]
  dsimp [node]
  constructor
  · rw [split,squ]
  · rw [opp,split,neg_sq,squ,neg_mul,sub_eq_add_neg]

/--
id: F5719
from: [I0768, F5718]
keywords: [bit reversal, register transform, strided partial sums, fused transform]

After each high-bit split the remaining offset indexes the
untouched low digits. No initial coefficient twist is needed.
-/
theorem state (x : ℕ → F) (ψ : F) (s h b j : ℕ) (root : ψ^(2^s*h) = -1) :
    walk x ψ s h b j = node x ψ (2^s) h (rev s b) j := by
  induction s generalizing h b j with
  | zero => simp [walk,node]
  | succ s ih =>
    rw [pow_succ] at root
    have old : ψ^(2^s*(2*h)) = -1 := by rwa [← mul_assoc]
    have a := branches x ψ (2^s) h (rev s (b/2)) j root
    rw [walk,ih _ _ _ old,ih _ _ _ old,pow_succ,rev]
    rcases show b%2=0 ∨ b%2=1 by omega with even|odd
    · simpa [even] using a.1.symm
    · simpa [odd] using a.2.symm

/--
id: F5720
from: [I0768, F5719]
keywords: [twisted DFT, canonical frequency order, negacyclic convolution]

The terminal equals a twist followed by ordinary evaluation
at the bit-reversed power of the squared root.
-/
theorem terminal (x : ℕ → F) (ψ : F) (d b : ℕ) (root : ψ^(2^d) = -1) :
    walk x ψ d 1 b 0 =
    ∑ i ∈ range (2^d), (x i*ψ^i) * ((ψ^2)^(rev d b))^i := by
  rw [state x ψ d 1 b 0 (by simpa using root),node]
  refine sum_congr rfl fun i _ => ?_
  rw [one_mul,zero_add,mul_one,pow_succ,pow_mul,mul_pow]
  ring

end Akita.FoldedTwist
