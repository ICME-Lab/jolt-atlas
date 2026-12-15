import Akita.VisibleComponent

/-! I0317. Exact minimum support after changing the numbers of
signed shifts applied to original and Walsh-transformed words. -/
namespace Akita.WalshDistance
open Finset Function VisibleComponent
noncomputable section
variable {n r s : ℕ} {R L J : Type}

abbrev Cube (n : ℕ) := Fin n → Bool
abbrev head (n : ℕ) : Bool × Cube n ≃ Cube (n+1) := Fin.consEquiv (fun _ => Bool)
def part (x : Cube (n+1) → R) (b : Bool) (i : Cube n) := x (head n (b,i))

def sign (i j : Cube n) : ℤ := ∏ k, if i k && j k then -1 else 1
def H [CommRing R] (x : Cube n → R) := code sign x

private theorem two [AddCommMonoid R] (x : Cube (n+1) → R) :
    (∑ i, x i) = (∑ i, part x false i) + ∑ i, part x true i := by
  rw [← (head n).sum_comp x,Fintype.sum_prod_type,Fintype.sum_bool,add_comm]
  rfl

/--
id: F2253
from: [I0317, E02511]
keywords: [Walsh matrix, Boolean cube, signed entries, butterfly]

The leading bit alone changes the sign of the second block.
-/
theorem block (b c : Bool) (i j : Cube n) :
    sign (head n (b,i)) (head n (c,j)) = (if b && c then -1 else 1) * sign i j := by
  simp [sign,head,Fin.prod_univ_succ]

/--
id: F2254
from: [I0317, F2253, E02511]
keywords: [Walsh transform, butterfly, integer code, field extension]

The integer matrix acts by the same addition and subtraction
circuit in every commutative ring.
-/
theorem halves [CommRing R] (x : Cube (n+1) → R) :
    part (H x) false = H (part x false) + H (part x true) ∧
    part (H x) true = H (part x false) - H (part x true) := by
  constructor <;> funext i <;> unfold part H code <;> rw [two] <;>
    simp [part,block,sub_eq_add_neg]

/--
id: F2255
from: [I0317, F2254, E02508]
keywords: [Walsh transform, energy, sum of squares, Parseval]

The sum of squares scales by the block size before drawing any shifts.
-/
theorem energy [CommRing R] (x : Cube n → R) :
    (∑ i, (H x i)^2) = 2^n * ∑ i, (x i)^2 := by
  induction n with
  | zero => simp [H,code,sign]
  | succ n ih =>
    have split (z : Cube (n+1) → R) : (∑ i, (z i)^2) =
        (∑ i, (part z false i)^2) + ∑ i, (part z true i)^2 := two _
    rw [split,split x,(halves x).1,(halves x).2]
    let a := part x false
    let b := part x true
    calc
      _ = 2*((∑ i, H a i ^ 2) + ∑ i, H b i ^ 2) := by
        rw [← sum_add_distrib,← sum_add_distrib,mul_sum]
        exact sum_congr rfl fun i _ => by simp only [Pi.add_apply,Pi.sub_apply,a,b]; ring
      _ = _ := by rw [ih,ih,pow_succ]; dsimp [a,b]; ring

variable [Field L] [DecidableEq L]
def wt [Fintype J] (x : J → L) := ∑ i, if x i ≠ 0 then 1 else (0:ℕ)

private theorem w0 [Fintype J] : wt (0 : J → L) = 0 := by simp [wt]
private theorem wn [Fintype J] (x : J → L) : wt (-x) = wt x := by simp [wt]
omit [DecidableEq L] in
private theorem H0 : H (0 : Cube n → L) = 0 := by ext; simp [H,code]

private theorem splitWt (x : Cube (n+1) → L) :
    wt x = wt (part x false) + wt (part x true) := two _

private theorem oneWt (x : Cube 0 → L) (ne : x ≠ 0) : wt x = 1 ∧ wt (H x) = 1 := by
  have h : ∀ j, x j ≠ 0 := fun j e => ne (funext fun i => by
    rw [Subsingleton.elim i j]; exact e)
  simp [wt,H,code,sign]
  exact h _

omit [DecidableEq L] in
private theorem see (two : (2:L) ≠ 0) (a b : L) (h : a+b=0) (g : a-b=0) :
    a=0 ∧ b=0 := by
  have e := sub_eq_zero.mp g
  rw [← e,← two_mul] at h
  exact ⟨(mul_eq_zero.mp h).resolve_left two,e ▸ (mul_eq_zero.mp h).resolve_left two⟩

/--
id: F2256
from: [I0317, E02511]
keywords: [support, odd characteristic, sum and difference, transform]

The combined support of sum and difference dominates that of each
child, even when one side cancels completely at certain coordinates.
-/
theorem survives [Fintype J] (odd : (2:L) ≠ 0) (a b : J → L) :
    wt a ≤ wt (a+b) + wt (a-b) ∧ wt b ≤ wt (a+b) + wt (a-b) := by
  simp only [wt,Pi.add_apply,Pi.sub_apply,← sum_add_distrib]
  constructor <;> refine sum_le_sum fun i _ => ?_ <;>
    have h := see odd (a i) (b i) <;> split_ifs <;> first | omega | tauto

def cost : ℕ → ℕ → ℕ → ℕ
  | 0,r,s => r+s
  | m+1,r,s => min (cost m r (2*s)) (cost m (2*r) s)

/--
id: F2257
from: [I0317, F2254, F2256, E02511]
keywords: [weighted support, minimum distance, Walsh code, repeated shifts]

Any nonzero input pays at least the recursive cost. If neither half
is zero, take the one of smaller input support.
-/
theorem lower (odd : (2:L) ≠ 0) (r s : ℕ) (x : Cube n → L) (ne : x ≠ 0) :
    cost n r s ≤ r*wt x + s*wt (H x) := by
  induction n generalizing r s with
  | zero => rw [cost,(oneWt x ne).1,(oneWt x ne).2]; simp
  | succ n ih =>
    let a := part x false
    let b := part x true
    have pair : a ≠ 0 ∨ b ≠ 0 := by
      by_contra! h
      apply ne
      funext j
      obtain ⟨⟨c,i⟩,rfl⟩ := (head n).surjective j
      cases c
      · exact congrFun h.1 i
      · exact congrFun h.2 i
    rw [cost,splitWt,splitWt (H x),(halves x).1,(halves x).2]
    change min _ _ ≤ r*(wt a+wt b) + s*(wt (H a+H b)+wt (H a-H b))
    by_cases ha : a = 0
    · apply (min_le_left _ _).trans
      refine (ih r (2*s) b (pair.resolve_left (not_not.mpr ha))).trans ?_
      simp only [ha,w0,H0,zero_add,zero_sub,wn]
      exact le_of_eq (by ring)
    by_cases hb : b = 0
    · apply (min_le_left _ _).trans
      refine (ih r (2*s) a ha).trans ?_
      simp only [hb,w0,H0,add_zero,sub_zero]
      exact le_of_eq (by ring)
    have hv := survives odd (H a) (H b)
    apply (min_le_right _ _).trans
    rcases le_total (wt a) (wt b) with h|h
    · refine (ih (2*r) s a ha).trans (Nat.add_le_add ?_ (Nat.mul_le_mul_left _ hv.1))
      rw [mul_comm 2, mul_assoc]
      exact Nat.mul_le_mul_left _ (by omega)
    · refine (ih (2*r) s b hb).trans (Nat.add_le_add ?_ (Nat.mul_le_mul_left _ hv.2))
      rw [mul_comm 2, mul_assoc]
      exact Nat.mul_le_mul_left _ (by omega)

private def join (x y : Cube n → L) (i : Cube (n+1)) :=
  let p := (head n).symm i
  if p.1 then y p.2 else x p.2

omit [Field L] [DecidableEq L] in
private theorem joined (x y : Cube n → L) :
    part (join x y) false = x ∧ part (join x y) true = y := by
  constructor <;> funext i <;> simp [part,join]

omit [DecidableEq L] in
private theorem live (x y : Cube n → L) (ne : x ≠ 0) : join x y ≠ 0 := by
  intro e
  have h := (joined x y).1
  rw [e] at h
  exact ne h.symm

/--
id: F2258
from: [I0317, F2254, F2257, E02511]
keywords: [exact distance, Walsh support, zero extension, duplication]

Both branches of the lower bound are attainable recursively.
The result holds for all nonnegative integer repetition weights.
-/
theorem tight (L : Type) [Field L] [DecidableEq L] (odd : (2:L) ≠ 0) (n r s : ℕ) :
    ∃ x : Cube n → L, x ≠ 0 ∧ r*wt x + s*wt (H x) = cost n r s := by
  induction n generalizing r s with
  | zero =>
    have h : (1 : Cube 0 → L) ≠ 0 := one_ne_zero
    refine ⟨1,h,?_⟩
    rw [cost,(oneWt _ h).1,(oneWt _ h).2]
    simp
  | succ n ih =>
    rw [cost]
    rcases le_total (cost n r (2*s)) (cost n (2*r) s) with h|h
    · obtain ⟨x,ne,he⟩ := ih r (2*s)
      refine ⟨join x 0,live _ _ ne,?_⟩
      rw [splitWt,splitWt (H _),(halves _).1,(halves _).2,(joined x 0).1,
        (joined x 0).2,min_eq_left h,← he,H0,add_zero,sub_zero,w0]
      ring
    · obtain ⟨x,ne,he⟩ := ih (2*r) s
      refine ⟨join x x,live _ _ ne,?_⟩
      have twice : wt (H x + H x) = wt (H x) := by
        simp [wt,← two_mul,odd]
      rw [splitWt,splitWt (H _),(halves _).1,(halves _).2,(joined x x).1,
        (joined x x).2,min_eq_right h,← he,twice,sub_self,w0]
      ring

abbrev Rows (n r s : ℕ) := (Fin r × Cube n) ⊕ (Fin s × Cube n)
def matrix (n r s : ℕ) : Rows n r s → Cube n → ℤ
  | .inl (_,j),i => if j=i then 1 else 0
  | .inr (_,j),i => sign j i

/--
id: F2259
from: [I0317, F2254, F2249]
keywords: [systematic rows, Walsh rows, repeated code, support weight]

Repeating rows in the integer code realizes the two weighted costs.
Each row will receive its own independent signed monomial.
-/
theorem repeats (x : Cube n → L) (r s : ℕ) :
    #{j | code (matrix n r s) x j ≠ 0} = r*wt x + s*wt (H x) := by
  have e (t : Fin r) (j : Cube n) : code (matrix n r s) x (.inl (t,j)) = x j := by
    simp [code,matrix]
  have h (t : Fin s) (j : Cube n) : code (matrix n r s) x (.inr (t,j)) = H x j := rfl
  have b : ∀ p : Rows n r s → Prop, ∀ [DecidablePred p],
      #{j | p j} = ∑ j, if p j then 1 else (0:ℕ) := by
    intro p d
    simp
  rw [b,Fintype.sum_sum_type,Fintype.sum_prod_type,Fintype.sum_prod_type]
  simp [e,h,wt]

/--
id: F2260
from: [I0317, F2251, F2257, F2259, F0049]
keywords: [field-independent distance, signed projection, prime64]

This exact support guarantee supplies the distance hypothesis for
every coefficient field and its splitting field in the application.
-/
theorem guarantee (n r s d : ℕ) (h : d ≤ cost n r s) : Distance (matrix n r s) d := by
  intro K f c e u ne
  have odd : (2:K) ≠ 0 := by
    have a := (CharP.cast_eq_zero_iff K OrbitProjection.prime 2).not.mpr
      (by decide : ¬ OrbitProjection.prime ∣ 2)
    simpa using a
  rw [repeats]
  exact h.trans (lower odd r s u ne)

/--
id: F2261
from: [I0317, F2260, E02511]
keywords: [Walsh code, 128 positions, distance 88, eight shifts]

Five direct and three transformed copies per position give distance 88.
-/
theorem eight : cost 7 5 3 = 88 ∧ Distance (matrix 7 5 3) 88 :=
  ⟨by decide,guarantee _ _ _ _ (by decide)⟩

end
end Akita.WalshDistance
