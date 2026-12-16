import Akita.CausalBands
import Akita.WeightedRound
import Akita.CommonSquares

/-! I0365. Keep both physical time points identical in an ordered pairing.
The block-diagonal pairing and two pending totals recur on the suffix. -/
namespace Akita.CommonTriangle
open Finset Polynomial
noncomputable section
variable {F V : Type*} [Field F] [AddCommGroup V] [Module F V]

def blend (t : F) (x y : V) := (1-t) • x + t • y
def line (a b : F) := (1-X)*C a+X*C b
def box (a b c d : F) := (1-X)*line a b+X*line c d
def wire (d e u v w z a b c f x y l r : F) :=
  line d e * box a b c f + line u v * line x y + line w z * line l r
def read (p q s : F) (H : F[X]) := p*H.eval 0+q*H.eval 1+s

/--
id: F2520
from: [I0365, F0730, F2512, E02668]
keywords: [causal attention, common time, polynomial degree, zero mask]

Equal triangular multipliers leave a quadratic. Otherwise a
cubic suffices, even at zero mask entries.
-/
theorem degree (d e u v w z a b c f x y l r : F) [DecidableEq F] :
    (wire d e u v w z a b c f x y l r).natDegree ≤ if d=e then 2 else 3 := by
  have one : (1-X : F[X]).natDegree ≤ 1 :=
    (natDegree_sub_le ..).trans (max_le (by simp) (by simp))
  have lin (i j : F) : (line i j).natDegree ≤ 1 := by
    apply (natDegree_add_le ..).trans
    exact max_le (natDegree_mul_le.trans (by simpa using one)) (natDegree_mul_le.trans (by simp))
  have quad (i j h g : F) : (line i j * line h g).natDegree ≤ 2 :=
    natDegree_mul_le.trans (Nat.add_le_add (lin i j) (lin h g))
  have sq : (box a b c f).natDegree ≤ 2 := by
    apply (natDegree_add_le ..).trans
    exact max_le (natDegree_mul_le.trans (Nat.add_le_add one (lin _ _)))
      (natDegree_mul_le.trans (Nat.add_le_add (by simp : (X : F[X]).natDegree ≤ 1) (lin _ _)))
  have two : 2 ≤ if d=e then 2 else 3 := by split <;> decide
  unfold wire
  apply (natDegree_add_le ..).trans
  refine max_le ((natDegree_add_le ..).trans (max_le ?_ ((quad _ _ _ _).trans two)))
    ((quad _ _ _ _).trans two)
  split
  · next eq =>
      rw [eq,show line e e = C e by unfold line; ring]
      exact natDegree_mul_le.trans (by simpa using sq)
  · exact natDegree_mul_le.trans (Nat.add_le_add (lin d e) sq)

variable (M : V →ₗ[F] V →ₗ[F] F) (L R : V →ₗ[F] F)
  (x y : Bool → V) (a b : Bool → F) (c u v : F)

def state (s t : V) := c * M s t + u * L s + v * R t

def root :=
  c*(a false*b false*M (x false) (y false) + a true*b true*M (x true) (y true)
    + a true*b false*L (x true)*R (y false)) +
  u*(a false*L (x false)+a true*L (x true)) +
  v*(b false*R (y false)+b true*R (y true))

def packet (p q h ρ : F) :=
  wire (c*a false*b false/p) (c*a true*b true/q)
    (u*a false/p) (ρ/q) ((v+c*a true*h)*b false/p) (v*b true/q)
    (M (x false) (y false)) (M (x false) (y true)) (M (x true) (y false)) (M (x true) (y true))
    (L (x false)) (L (x true)) (R (y false)) (R (y true))

/--
id: F2521
from: [I0365, F0731, F2513, E02667, E02668]
keywords: [causal attention, cross term, partial sum, weighted sumcheck, fresh challenge]

The entire change in the decoded claim is the discrepancy of
the high total times a scalar affine in the fresh challenge.
-/
theorem defect (p q h ρ : F) (pn : p≠0) (qn : q≠0) :
    read p q ((u*a true-ρ)*h) (packet M L R x y a b c u v p q h ρ) =
      root M L R x y a b c u v +
        (h-L (x true))*(u*a true-ρ+c*a true*b false*R (y false)) := by
  simp [read,packet,wire,line,box,root]
  field_simp
  ring

/--
id: F2522
from: [I0365, F2521]
keywords: [causal attention, completeness, zero mask]

The honest high total works for every challenge and every
choice of nonzero decoder weights.
-/
theorem honest (p q ρ : F) (pn : p≠0) (qn : q≠0) :
    read p q ((u*a true-ρ)*L (x true))
      (packet M L R x y a b c u v p q (L (x true)) ρ) = root M L R x y a b c u v := by
  rw [defect M L R x y a b c u v _ _ _ _ pn qn, sub_self,zero_mul,add_zero]

/--
id: F2523
from: [I0365, F1484, F2493, F2514, E02668]
keywords: [common time, multilinear extension, recursive pairing, linear terms]

Both original arrays are folded with precisely the same
coordinate. Only the three scalar multipliers are updated.
-/
theorem continuation (p q h ρ t : F) :
    (packet M L R x y a b c u v p q h ρ).eval t =
      state M L R (blend t (c*a false*b false/p) (c*a true*b true/q))
        (blend t (u*a false/p) (ρ/q)) (blend t ((v+c*a true*h)*b false/p) (v*b true/q))
        (blend t (x false) (x true)) (blend t (y false) (y true)) := by
  simp [packet,wire,line,box,state,blend,smul_eq_mul,mul_comm t]

/--
id: F2524
from: [I0365, F1131, F2521, E02668]
keywords: [causal attention, challenge timing, adaptive total, one root]

Fix the proposed high total before the new mixing challenge.
A false target can become the true weighted read at most once.
-/
theorem first (p q h s : F) (pn : p≠0) (qn : q≠0)
    (ne : s ≠ root M L R x y a b c u v) (A : Finset F)
    (ok : ∀ ρ ∈ A, read p q ((u*a true-ρ)*h)
      (packet M L R x y a b c u v p q h ρ) = s) :
    A.card ≤ 1 := by
  apply card_le_one.mpr
  intro i hi j hj
  have ei := ok i hi
  have ej := ok j hj
  rw [defect M L R x y a b c u v _ _ _ _ pn qn] at ei ej
  have hn : h - L (x true) ≠ 0 := by
    intro z
    rw [z,zero_mul,add_zero] at ei
    exact ne ei.symm
  have e := mul_left_cancel₀ hn (add_left_cancel (ei.trans ej.symm))
  linear_combination -e

/--
id: F2525
from: [I0365, F0738, F2515, F2520, F2524]
keywords: [causal attention, conditional soundness, polynomial roots, continuation]

Outside that first exceptional set, a fixed message satisfying
the claimed read has at most the stated degree many correct continuations.
-/
theorem second (p q s : F) (P H : F[X]) (d : ℕ) (pd : P.natDegree ≤ d)
    (hd : H.natDegree ≤ d) (bad : read p q s P ≠ read p q s H)
    (A : Finset F) (ok : ∀ t ∈ A, P.eval t = H.eval t) : A.card ≤ d := by
  classical
  have ne : P - H ≠ 0 := fun e => bad (congrArg (read p q s) (sub_eq_zero.mp e))
  refine le_trans (b := (P-H).roots.toFinset.card) (card_le_card ?_)
    ((Multiset.toFinset_card_le _).trans ((card_roots' _).trans
      ((natDegree_sub_le P H).trans (max_le pd hd))))
  intro t ht
  rw [Multiset.mem_toFinset,mem_roots ne]
  change (P-H).eval t = 0
  rw [eval_sub,ok _ ht,sub_self]

end
end Akita.CommonTriangle
