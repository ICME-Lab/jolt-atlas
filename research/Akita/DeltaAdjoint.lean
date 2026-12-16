import Akita.Readback
import Akita.Reciprocals

/-! I0393. Eliminate the time history of Gated DeltaNet matrices
from a weighted read. Work over an exact commutative ring. -/
namespace Akita.DeltaAdjoint
open Finset Readback
noncomputable section
variable {I J R : Type*} [CommRing R] [Fintype I]

def update (a b v : R) (k s : I → R) : I → R :=
  fun i => a*s i + k i*(b*(v-a*dot k s))

def request (l : R) (q h : I → R) : I → R := fun i => l*q i + h i
def send (a t : R) (k r : I → R) : I → R := fun i => a*(r i-t*k i)

/--
id: F2656
from: [I0393, F0692, F1605, E02767, E02770]
keywords: [Gated DeltaNet, adjoint, rank-one update, decay, weighted query]

One column uses a scalar feedback coefficient independent of
the value and the previous state. The query reads the updated state. -/
theorem localRead (a b v l : R) (k q s h : I → R) (t : R)
    (eq : t = b * dot k (request l q h)) :
    l * dot q (update a b v k s) + dot h (update a b v k s) =
      dot (send a t k (request l q h)) s + t*v := by
  let r := request l q h
  have add (z : I → R) : l * dot q z + dot h z = dot r z := by
    simp only [r,request,dot,add_mul,mul_sum,mul_assoc,sum_add_distrib]
  have lhs : dot r (update a b v k s) = a*dot r s + dot k r * (b*(v-a*dot k s)) := by
    unfold update dot
    rw [mul_sum _ (fun i => r i*s i) a,sum_mul,← sum_add_distrib]
    exact sum_congr rfl fun i _ => by ring
  have rhs : dot (send a t k r) s = a*(dot r s-t*dot k s) := by
    simp only [dot,send,mul_assoc,sub_mul,sum_sub_distrib,← mul_sum]
  rw [add,lhs,rhs,eq]
  change _ = a*(dot r s-b*dot k r*dot k s)+b*dot k r*v
  ring

variable (a b l : ℕ → R) (k q : ℕ → I → R)

def Valid (T : ℕ) (e : I → R) (h : ℕ → I → R) (t : ℕ → R) :=
  h T = e ∧ ∀ i < T,
    t i = b i * dot (k i) (request (l i) (q i) (h (i+1))) ∧
    h i = send (a i) (t i) (k i) (request (l i) (q i) (h (i+1)))

def back (e : I → R) (i : ℕ) : ℕ → I → R
  | 0 => e
  | n+1 =>
    let r := request (l i) (q i) (back e (i+1) n)
    send (a i) (b i * dot (k i) r) (k i) r

/--
id: F2657
from: [I0393, F2656, E02770]
keywords: [reverse recurrence, finite horizon, Gated DeltaNet, zero decay]

Every terminal covector gives a valid certificate without division. -/
theorem existsValid (T : ℕ) (e : I → R) : ∃ h t, Valid a b l k q T e h t := by
  let h := fun i => back a b l k q e i (T-i)
  refine ⟨h,fun i => b i * dot (k i) (request (l i) (q i) (h (i+1))), ?_,
    fun i hi => ⟨rfl,?_⟩⟩
  · simp [h,back]
  · unfold h
    rw [show T-i = T-(i+1)+1 by omega,back]

/--
id: F2658
from: [I0393, F2657, E02770]
keywords: [uniqueness, triangular system, feedback, Gated DeltaNet]

All carries and feedback scalars used in the certificate are forced.
This includes the case of a reset inside the sequence. -/
theorem unique {T : ℕ} {e : I → R} {h h' : ℕ → I → R} {t t' : ℕ → R}
    (v : Valid a b l k q T e h t) (v' : Valid a b l k q T e h' t') :
    (∀ i ≤ T, h i = h' i) ∧ (∀ i < T, t i = t' i) := by
  have same (i) (hi : i < T) (eq : h (i+1) = h' (i+1)) : t i = t' i ∧ h i = h' i := by
    obtain ⟨xt,xh⟩ := v.2 i hi
    obtain ⟨yt,yh⟩ := v'.2 i hi
    rw [eq,← yt] at xt
    exact ⟨xt,by rw [xh,yh,eq,xt]⟩
  have all (n : ℕ) (hn : n ≤ T) : h (T-n) = h' (T-n) := by
    induction n with
    | zero => exact v.1.trans v'.1.symm
    | succ n ih =>
      apply (same (T-(n+1)) (by omega) ?_).2
      rw [show T-(n+1)+1 = T-n by omega]
      exact ih (by omega)
  have H (i : ℕ) (hi : i ≤ T) : h i = h' i := by
    simpa [Nat.sub_sub_self hi] using all (T-i) (by omega)
  exact ⟨H, fun i hi => (same i hi (H _ hi)).1⟩

/--
id: F2659
from: [I0393, F2656, F2657, F2658, E02770]
keywords: [telescoping, gated delta rule, state elimination, activation projection]

A single scalar per time serves every value column. The history
of matrices disappears from the right side, including at nonzero
initial and final boundaries. -/
theorem eliminate {T : ℕ} {e : I → R} {h : ℕ → I → R} {t : ℕ → R}
    (ok : Valid a b l k q T e h t)
    (v : ℕ → J → R) (s : ℕ → J → I → R)
    (step : ∀ i < T, ∀ j, s (i+1) j = update (a i) (b i) (v i j) (k i) (s i j)) (j : J) :
    (∑ i ∈ range T, l i * dot (q i) (s (i+1) j)) + dot e (s T j) =
      dot (h 0) (s 0 j) + ∑ i ∈ range T, t i * v i j := by
  have aux (n : ℕ) (hn : n ≤ T) :
      (∑ i ∈ range n, l i * dot (q i) (s (i+1) j)) + dot (h n) (s n j) =
        dot (h 0) (s 0 j) + ∑ i ∈ range n, t i * v i j := by
    induction n with
    | zero => simp
    | succ n ih =>
      obtain ⟨ht,hh⟩ := ok.2 n hn
      have r := localRead (a n) (b n) (v n j) (l n) (k n) (q n) (s n j) (h (n+1)) (t n) ht
      rw [← step n hn,← hh] at r
      rw [sum_range_succ,sum_range_succ,add_assoc,r,← add_assoc,ih (by omega),add_assoc]
  rw [← ok.1]
  exact aux T le_rfl

end
end Akita.DeltaAdjoint
