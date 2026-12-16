import Akita.QuadraticState

/-! I0376. Quadratic response with two independently sampled axes.
The second message is chosen after the first axis. -/
namespace Akita.NestedGram
open Fold Finset QuadraticForks
noncomputable section
variable {I J R X Y C : Type*} [CommRing R] [AddCommGroup X] [Module R X]
  [AddCommGroup Y] [Module R Y] [Fintype I] [Fintype J]

def form (g : I → I → R) : Form R (I → R) :=
  LinearMap.mk₂ R (fun x y => ∑ i, ∑ j, x i * y j * g i j)
    (by intros; simp [add_mul,sum_add_distrib])
    (by intros; simp [mul_sum,mul_assoc])
    (by intros; simp [mul_add,add_mul,sum_add_distrib])
    (by intros; simp [mul_sum,mul_assoc,mul_left_comm])

def read (g : I → I → R) (a : I → R) := ∑ i, ∑ j, a i * a j * g i j

/--
id: F2581
from: [I0376, F2503, F2506, E02716]
keywords: [quadratic Fold, diagonal, mixed coefficient, special soundness, unit vectors]

For every possibly dishonest matrix fixed before its draw the
leading coefficient along a coordinate is the prescribed diagonal.
-/
theorem lines (a : C → R) (g : I → I → R) :
    Lines a (fun t => read g (a ∘ t)) (fun i => g i i) := by
  classical
  let e : I → I → R := fun i j => if i=j then 1 else 0
  have unit (r : I → R) : response r e = r := by
    funext i
    simp [response,Finset.sum_apply,e]
  have diag (i : I) : form g (e i) (e i) = g i i := by
    change (∑ u, ∑ v, e i u * e i v * g u v) = _
    simp [e,ite_mul]
  have h := QuadraticState.lines a (form g) e
  simp_rw [QuadraticState.value,unit,diag] at h
  exact h

def gram (B : Form R X) (x : I → X) (i j : I) := B (x i) (x j)

/--
id: F2582
from: [I0376, F0005, F2504, F2581, E02716]
keywords: [Gram matrix, quadratic Fold, bilinear evaluation, honest response]

The ordered Gram read is the requested form evaluated on one response.
-/
theorem genuine (B : Form R X) (x : I → X) (a : I → R) :
    read (gram B x) a = B (response a x) (response a x) := by
  simp only [read,gram,response,map_sum,map_smul,LinearMap.sum_apply,
    LinearMap.smul_apply,smul_eq_mul,mul_sum,mul_assoc]
  rw [sum_comm]
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

def pack [LinearOrder I] (g : I → I → R) (i j : I) :=
  if i<j then g i j + g j i else if i=j then g i i else 0

/--
id: F2583
from: [I0376, F2504, F2582, E02716]
keywords: [upper triangle, symmetrized cross term, diagonal values, no division]

One value per unordered pair suffices in addition to the diagonals.
The packed matrix works even when two is not a unit.
-/
theorem packed [LinearOrder I] (g : I → I → R) (a : I → R) :
    read (pack g) a = read g a := by
  let f := fun (i j : I) => if j < i then a i*a j*g i j else 0
  have step (i j : I) :
      a i*a j*pack g i j = a i*a j*g i j - f i j + f j i := by
    rcases lt_trichotomy i j with h|h|h
    · simp [pack,f,h,h.not_gt]; ring
    · subst j; simp [pack,f]
    · simp [pack,f,h,h.not_gt,h.ne']
  simp only [read,step,sum_add_distrib,sum_sub_distrib]
  have e : (∑ i, ∑ j, f j i) = ∑ i, ∑ j, f i j := sum_comm
  rw [e,sub_add_cancel]

def first (x : I → J → X) (a : I → R) (j : J) :=
  response a (fun i => x i j)

def two (x : I → J → X) (a : I → R) (b : J → R) := response b (first x a)

/--
id: F2584
from: [I0376, F0005, F0006, E02716]
keywords: [two axes, tensor challenge, linear image, Fold response]

A verifier can derive every intermediate linear image without
receiving the intermediate source vectors.
-/
theorem linear (H : X →ₗ[R] Y) (x : I → J → X) (a : I → R) (b : J → R) :
    H (two x a b) = two (fun i j => H (x i j)) a b := by
  simp only [two,first,map_response,Function.comp_def]
  rfl

/--
id: F2585
from: [I0376, F2582, F2583, F2584, E02716]
keywords: [two axes, mixed Gram data, sequential challenges, diagonal claims]

The first matrices set the diagonals for the second matrix.
The second mixed terms may depend on a, before seeing b.
-/
theorem nested [LinearOrder I] [LinearOrder J] (B : Form R X)
    (x : I → J → X) (a : I → R) (b : J → R) :
    (∀ j, pack (gram B (first x a)) j j =
      read (pack (gram B (fun i => x i j))) a) ∧
    read (pack (gram B (first x a))) b = B (two x a b) (two x a b) := by
  constructor
  · intro j
    rw [packed,genuine]
    simp [pack,gram,first]
  · rw [packed,genuine]
    rfl

def pool (w : J → R) (g : J → I → I → R) (i k : I) := ∑ j, w j * g j i k

/--
id: F2586
from: [I0376, F2582, F2585, E02718]
keywords: [weighted Gram, projection, adaptive diagonal, nested Fold]

For public column weights a single pooled first matrix constrains
one combination of the n intermediate diagonal values.
-/
theorem pooled (B : Form R X) (x : I → J → X) (w : J → R) (a : I → R) :
    read (pool w (fun j => gram B (fun i => x i j))) a =
      ∑ j, w j * B (first x a j) (first x a j) := by
  simp only [first,← genuine,read,pool,mul_sum]
  rw [show (∑ i, ∑ k, ∑ j, a i*a k*(w j*gram B (fun l => x l j) i k)) =
    ∑ i, ∑ j, ∑ k, a i*a k*(w j*gram B (fun l => x l j) i k) from
      sum_congr rfl fun _ _ => sum_comm,sum_comm]
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

def pairs (m : ℕ) := m*(m-1)/2

/--
id: F2587
from: [I0376, F2510, F2583, F2585, F2586, E02716, E02718]
keywords: [mixed terms, unweighted, weighted, concrete costs, block count]

For 846 blocks these are counts in the bilinear target ring.
The three shapes have different message orders and challenges.
-/
theorem sizes :
    pairs 846 = 357435 ∧ 94*pairs 9+pairs 94 = 7755 ∧
    pairs 47+18+pairs 18 = 1252 ∧ pairs 29+30+pairs 30 = 871 := by
  decide +kernel

end
end Akita.NestedGram
