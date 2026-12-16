import Akita.DeltaProjection
import Akita.TreeEndpoints

/-! I0395. A virtual suffix with a scalar affine transition. -/
namespace Akita.DeltaScan
open Finset Readback DeltaAdjoint
noncomputable section
variable {I F : Type*} [Fintype I] [Field F]

structure Node (F : Type*) where
  A : F
  B : F
  C : F
  D : F

def run (p : Node F) (x z : F) := (p.A*x + p.B, z + p.C*x + p.D)
def mul (p q : Node F) : Node F :=
  ⟨p.A*q.A, p.A*q.B+p.B, p.C*q.A+q.C, p.C*q.B+p.D+q.D⟩
def unit : Node F := ⟨1,0,0,0⟩
def leaf (a f w : F) : Node F := ⟨a,a*f,w,0⟩

/--
id: F2663
from: [I0395, F0692, E02775, E02777]
keywords: [reverse scan, affine transition, weighted carry, ordered composition]

A right segment runs before the left segment. -/
theorem compose (p q : Node F) (x z : F) :
    run (mul p q) x z = run p (run q x z).1 (run q x z).2 := by
  apply Prod.ext <;> simp only [mul,run] <;> ring

def segment (u : ℕ → Node F) (i : ℕ) : ℕ → Node F
  | 0 => unit
  | n+1 => mul (segment u i n) (u (i+n))

/--
id: F2664
from: [I0395, F2663, E02777]
keywords: [binary tree, affine monoid, padding, interval split]

Any split, including an empty segment, computes the same tuple. -/
theorem split (u : ℕ → Node F) (i m n : ℕ) :
    segment u i (m+n) = mul (segment u i m) (segment u (i+m) n) := by
  have assoc (x y z : Node F) : mul (mul x y) z = mul x (mul y z) := by
    simp only [mul,Node.mk.injEq]
    exact ⟨by ring,by ring,by ring,by ring⟩
  induction n with
  | zero => simp [segment,unit,mul]
  | succ n ih => rw [← Nat.add_assoc,segment,segment,ih,assoc,Nat.add_assoc]

/--
id: F2665
from: [I0395, F2663, F2664, E02777]
keywords: [virtual carry, weighted suffix, scalar decay, product tree]

One tuple supplies the initial carry and a weighted read of all
successor carries. No reciprocal is used, even at a zero gate. -/
theorem applySegment (a f w y : ℕ → F) (T : ℕ)
    (h : ∀ i < T, y i = a i * (f i + y (i+1))) :
    run (segment (fun i => leaf (a i) (f i) (w i)) 0 T) (y T) 0 =
      (y 0, ∑ i ∈ range T, w i * y (i+1)) := by
  induction T with
  | zero => simp [segment,unit,run]
  | succ n ih =>
    rw [segment,Nat.zero_add,compose,sum_range_succ]
    have first : (run (leaf (a n) (f n) (w n)) (y (n+1)) 0).1 = y n := by
      rw [h n (by omega)]
      simp only [run,leaf]
      ring
    rw [first]
    have prev := ih (fun i hi => h i (by omega))
    apply Prod.ext
    · simpa only [run] using congrArg Prod.fst prev
    · have snd := congrArg Prod.snd prev
      simp only [run,leaf] at snd ⊢
      linear_combination snd

/--
id: F2666
from: [I0395, F2656, F2659, F2665, E02775]
keywords: [rank-one read, Gated DeltaNet, matrix-free projection, feedback]

A common feature projection moves through every scalar gate.
Only the projected q and k rows enter the leaves. No feedback
identity is assumed for the supplied scalars. -/
theorem virtualRead (a l w : ℕ → F) (k q : ℕ → I → F) (r : I → F)
    {T : ℕ} {e : I → F} {h : ℕ → I → F} {t : ℕ → F}
    (last : h T = e)
    (scan : ∀ i < T, h i = send (a i) (t i) (k i) (request (l i) (q i) (h (i+1)))) :
    let f := fun i => l i * dot r (q i) - t i * dot r (k i)
    run (segment (fun i => leaf (a i) (f i) (w i)) 0 T) (dot r e) 0 =
      (dot r (h 0), ∑ i ∈ range T, w i * dot r (h (i+1))) := by
  intro f
  rw [← last]
  apply applySegment a f w (fun i => dot r (h i))
  intro i hi
  rw [scan i hi]
  simp only [dot,f,send,request,mul_sum,← sum_sub_distrib,← sum_add_distrib]
  exact sum_congr rfl fun _ _ => by ring

def line (t : F) (p q : Node F) : Node F :=
  ⟨LowProjection.mix t p.A q.A, LowProjection.mix t p.B q.B,
   LowProjection.mix t p.C q.C, LowProjection.mix t p.D q.D⟩
def read (x y : Node F) := x.A*y.A+x.B*y.B+x.C*y.C+x.D*y.D
def top (p q r s : Node F) : Node F :=
  ⟨(r.A-p.A)*(s.A-q.A), (r.A-p.A)*(s.B-q.B),
   (r.C-p.C)*(s.A-q.A), (r.C-p.C)*(s.B-q.B)⟩

/--
id: F2667
from: [I0395, F0719, F2663, E02777]
keywords: [sumcheck, GKR, mixed claims, quadratic interpolation, affine bypass]

An arbitrary weighted gate uses the same quadratic interpolation
as the Q10 product tree. Linear summands have zero curvature. -/
theorem quadratic (p q r s x : Node F) (t : F) :
    read x (mul (line t p r) (line t q s)) =
      TreeEndpoints.quad t (read x (mul p q)) (read x (mul r s)) (read x (top p q r s)) := by
  unfold read mul line top TreeEndpoints.quad LowProjection.mix
  ring

end
end Akita.DeltaScan
