import Akita.QuotientReads
import Akita.RepeatBlocks

/-! I0754. Arbitrary base digits define a private coefficient vector.
Honest digits give the ordinary strict prefix. -/
namespace Akita.PrivateCuts
open Finset LowProjection
local notation "foldAt" => QuotientReads.bind
variable {B F J : Type*} [Field B] [Field F]

def step (b r : F) (z : F × F) :=
  (z.1 + (1-r)*b*z.2, ((1-r)*(1-b)+r*b)*z.2)

def mask (t : B) : List B → ℕ → B × B
  | [], _ => (t,1-t)
  | b::bs, i => step b (if i%2=0 then 0 else 1) (mask t bs (i/2))

def read (e : B →+* F) (t : B) : List B → List F → F × F
  | b::bs, r::rs => step (e b) r (read e t bs rs)
  | _, _ => (e t,1-e t)

/--
id: F5610
from: [I0754, F0784]
keywords: [two state variables, affine linearity, coefficient vector]

Each next state component is a linear combination of the previous
two. These combinations commute with the remaining bindings.
-/
theorem combine (r : List F) (x y : ℕ → F) (a b : F) :
    foldAt r (fun i => a*x i+b*y i) 0 = a*foldAt r x 0 + b*foldAt r y 0 := by
  simp only [QuotientReads.dense, mul_sum, ← sum_add_distrib]
  exact sum_congr rfl fun _ _ => by ring

/--
id: F5611
from: [I0754, F5610, F2554]
keywords: [untrusted boundary, extension evaluation, multilinear vector, prefix recurrence]

Running the recurrence at extension coordinates gives precisely the
two folded base vectors, with no digit or range hypotheses.
-/
theorem replay (e : B →+* F) (t : B) (bits : List B) (r : List F)
    (len : bits.length = r.length) :
    (read e t bits r).1 = foldAt r (fun j => e (mask t bits j).1) 0 ∧
    (read e t bits r).2 = foldAt r (fun j => e (mask t bits j).2) 0 := by
  induction bits generalizing r with
  | nil =>
    cases r with
    | nil => simp [read,mask,QuotientReads.bind]
    | cons => simp at len
  | cons b bs ih =>
    cases r with
    | nil => simp at len
    | cons x xs =>
      obtain ⟨lo,hi⟩ := ih xs (by simpa using len)
      let u := fun i => e (mask t bs i).1
      let v := fun i => e (mask t bs i).2
      have left (i : ℕ) :
          mix x (e (mask t (b::bs) (2*i)).1) (e (mask t (b::bs) (2*i+1)).1) =
            1*u i + ((1-x)*e b)*v i := by
        simp [mask,step,u,v,mix,show (2*i+1)%2=1 by omega,
          show (2*i+1)/2=i by omega]
        ring
      have right (i : ℕ) :
          mix x (e (mask t (b::bs) (2*i)).2) (e (mask t (b::bs) (2*i+1)).2) =
            0*u i + ((1-x)*(1-e b)+x*e b)*v i := by
        simp [mask,step,u,v,mix,show (2*i+1)%2=1 by omega,
          show (2*i+1)/2=i by omega]
        ring
      simp only [read,step,QuotientReads.bind,left,right,lo,hi]
      rw [combine xs u v 1,combine xs u v 0]
      simp only [zero_mul,one_mul,zero_add,u,v,and_self]

def digits : ℕ → ℕ → List B
  | 0, _ => []
  | n+1, k => (if k%2=0 then 0 else 1) :: digits n (k/2)

def top : ℕ → ℕ → B
  | 0, k => if k=0 then 0 else 1
  | n+1, k => top n (k/2)

/--
id: F5612
from: [I0754]
keywords: [prefix, cut at capacity, saturated vector, completeness]

With honest digits both the strict prefix and the equality flag
are exact. A cut at or above capacity returns a full prefix.
-/
theorem honest (n k i : ℕ) (hi : i < 2^n) :
    mask (top n k : B) (digits n k) i =
      (if i<k then 1 else 0, if i=k then 1 else 0) := by
  induction n generalizing i k with
  | zero =>
    have : i=0 := by norm_num at hi; omega
    subst i
    by_cases h : k=0
    · simp [digits,mask,top,h]
    · simp [digits,mask,top,h,Ne.symm h,Nat.pos_of_ne_zero h]
  | succ n ih =>
    rw [pow_succ] at hi
    rw [top,digits,mask,ih (k/2) (i/2) (by omega)]
    unfold step
    split_ifs <;> first | omega | simp

/--
id: F5613
from: [I0754, F5611, F0785]
keywords: [weighted run, prefix differences, private cuts, joint projection]

The public differences of consecutive class values can be used
as coefficients of these prefixes. No sorting condition enters
the terminal projection.
-/
theorem runs (e : B →+* F) (s : Finset J) (w t : J → B)
    (bits : J → List B) (r : List F) (len : ∀ j ∈ s, (bits j).length = r.length) :
    foldAt r (fun i => e (∑ j ∈ s, w j * (mask (t j) (bits j) i).1)) 0 =
      ∑ j ∈ s, e (w j) * (read e (t j) (bits j) r).1 := by
  simp only [map_sum,map_mul]
  have q := QuotientReads.early s (fun j => e (w j))
    (fun j i => e (mask (t j) (bits j) i).1) r 0
  simp only [project] at q
  exact q.trans (sum_congr rfl fun j hj =>
    congrArg (fun x => e (w j)*x) (replay _ _ _ _ (len j hj)).1.symm)

/--
id: F5614
from: [I0754]
keywords: [duplicated address, current mass, increment, radix, decomposition]

For any integer radix the high part with the full increment plus
the low part gives the true pair of labels.
-/
theorem parts (m d K : ℕ) :
    (K*(m/K),K*(m/K)+d) + (m%K,m%K) = (m,m+d) := by
  have a := Nat.div_add_mod m K
  apply Prod.ext <;> simp only [Prod.fst_add,Prod.snd_add] <;> omega

/--
id: F5615
from: [I0754, F5614]
keywords: [additional record count, fixed mass, support cap]

An extra record requires a positive quotient and a nonzero remainder.
Bound the excess separately for each query.
-/
theorem extra (s : Finset J) (m : J → ℕ) (K M : ℕ)
    (total : ∑ j ∈ s, m j ≤ M) :
    #{j ∈ s | K ≤ m j ∧ m j%K ≠ 0} ≤ M/(K+1) := by
  rw [Nat.le_div_iff_mul_le (Nat.succ_pos _)]
  let h := {j ∈ s | K ≤ m j ∧ m j%K ≠ 0}
  calc
    _ = ∑ _j ∈ h, (K+1) := by rw [sum_const,smul_eq_mul]
    _ ≤ ∑ j ∈ h, m j := by
      apply sum_le_sum
      intro j hj
      obtain ⟨_,lo,nz⟩ := mem_filter.mp hj
      exact lt_of_le_of_ne lo (fun eq => nz (by rw [← eq,Nat.mod_self]))
    _ ≤ _ := (sum_le_sum_of_subset (filter_subset _ _)).trans total

end Akita.PrivateCuts
