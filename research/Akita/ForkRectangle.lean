import Akita.QuadraticForks

/-! I0377. Count outer symbols admitting a common pair of
inner forks. The other inner coordinates may depend on the row. -/
namespace Akita.ForkRectangle
open Finset
variable {A B : Type*} [Fintype B] [DecidableEq B]

def mass (s : Finset A) (u : A → Finset B) := ∑ i ∈ s, (u i).card
def both (s : Finset A) (u : A → Finset B) (x y : B) :=
  s.filter fun i => x ∈ u i ∧ y ∈ u i

/--
id: F2588
from: [I0377, F2499, E02717, E02719]
keywords: [incidence counting, rectangle, special soundness, inner pair]

A row of size k contributes precisely k² ordered pairs including
the diagonal. No independence of the accepting sets is assumed.
-/
theorem squares (s : Finset A) (u : A → Finset B) :
    (∑ i ∈ s, (u i).card^2) = ∑ x, ∑ y, (both s u x y).card := by
  simp only [both,card_filter]
  conv_rhs =>
    arg 2
    ext x
    rw [sum_comm]
  rw [sum_comm]
  refine sum_congr rfl fun i _ => ?_
  simp [ite_and,sq]

/--
id: F2589
from: [I0377, F2588, E02717, E02719]
keywords: [Cauchy-Schwarz, incidence bound, common denominators, nested challenges]

When every distinct inner pair belongs to at most t rows the
sum of row sizes obeys a quadratic upper bound.
-/
theorem thin (s : Finset A) (u : A → Finset B) (t : ℕ)
    (cap : ∀ x y, x≠y → (both s u x y).card ≤ t) :
    mass s u ^ 2 ≤ s.card*(mass s u+Fintype.card B^2*t) := by
  have c : mass s u ^ 2 ≤ s.card*∑ i ∈ s, (u i).card^2 := by
    simpa [mass] using sum_mul_sq_le_sq_mul_sq s (fun _ => (1:ℕ)) (fun i => (u i).card)
  apply c.trans
  apply Nat.mul_le_mul_left
  rw [squares]
  have d : ∑ x, (both s u x x).card = mass s u := by
    simp only [both,card_filter,and_self]
    rw [sum_comm]
    simp [mass]
  calc
    _ ≤ ∑ x, ∑ y, ((if x=y then (both s u x x).card else 0)+t) := by
      refine sum_le_sum fun x _ => sum_le_sum fun y _ => ?_
      by_cases h : x=y
      · subst y; simp
      · simpa [h] using cap x y h
    _ = _ := by simp [sum_add_distrib,d,sq,Nat.mul_assoc]

/--
id: F2590
from: [I0377, F2589, E02717, E02719]
keywords: [rectangle extraction, shared gap, alphabet size, accepted density]

Density at least 1/D on the retained lines suffices if there
are at least 2D inner symbols and more than 2tD² outer slots.
The denominator for the density can include discarded rows.
-/
theorem rectangle (s : Finset A) (u : A → Finset B) (t D L : ℕ)
    (dp : 0<D) (len : s.card ≤ L) (inner : 2*D ≤ Fintype.card B)
    (outer : 2*t*D^2 < L) (many : L*Fintype.card B ≤ mass s u*D) :
    ∃ x y, x≠y ∧ t < (both s u x y).card := by
  by_contra! h
  have p := (thin s u t h).trans (Nat.mul_le_mul_right _ len)
  let M := mass s u
  let N := Fintype.card B
  have lp : 0<L := by omega
  have np : 0<N := by unfold N; omega
  have m : 2*L ≤ M := by
    apply Nat.le_of_mul_le_mul_right _ dp
    calc
      _ = L*(2*D) := by ring
      _ ≤ _ := (Nat.mul_le_mul_left L inner).trans many
  have a : 2*(L*M) ≤ M^2 := by
    rw [← mul_assoc,sq]
    exact Nat.mul_le_mul_right _ m
  have b : 2*(L*(N^2*t)) < M^2 := by
    suffices w : 2*(L*(N^2*t))*D^2 < M^2*D^2 from Nat.lt_of_mul_lt_mul_right w
    calc
      _ = L*N^2*(2*t*D^2) := by ring
      _ < L*N^2*L := Nat.mul_lt_mul_of_pos_left outer (by positivity)
      _ = (L*N)^2 := by ring
      _ ≤ (M*D)^2 := Nat.pow_le_pow_left many _
      _ = _ := mul_pow ..
  change M^2 ≤ L*(M+N^2*t) at p
  rw [mul_add] at p
  omega

/--
id: F2591
from: [I0377, F2499, F2590, E02717]
keywords: [three by two rectangle, line density, discarded fibers, quadratic secants]

Starting with all outer symbols, removing rows with fewer than
three inner completions costs at most two entries per row.
-/
theorem retained [DecidableEq A] (s : Finset A) (u : A → Finset B) (D : ℕ) (dp : 0<D)
    (inner : 2*D ≤ Fintype.card B) (outer : 4*D^2 < s.card)
    (many : s.card*Fintype.card B + 2*s.card*D ≤ mass s u*D) :
    ∃ x y, x≠y ∧ ∃ i ∈ s, ∃ j ∈ s, ∃ k ∈ s,
      i≠j ∧ i≠k ∧ j≠k ∧ ∀ z ∈ ({i,j,k} : Finset A),
        2<(u z).card ∧ x ∈ u z ∧ y ∈ u z := by
  classical
  let w := s.filter fun i => 2<(u i).card
  have drop : mass s u ≤ mass w u + 2*s.card := by
    have h : (∑ i ∈ s.filter (fun i => ¬2<(u i).card), (u i).card) ≤ 2*s.card := by
      calc
        _ ≤ ∑ _i ∈ s.filter (fun i => ¬2<(u i).card), 2 :=
          sum_le_sum fun i hi => le_of_not_gt (mem_filter.mp hi).2
        _ ≤ _ := by
          rw [sum_const,smul_eq_mul,mul_comm]
          exact Nat.mul_le_mul_left _ (card_filter_le ..)
    unfold w mass
    exact (sum_filter_add_sum_filter_not s (fun i => 2<(u i).card)
      (fun i => (u i).card)).symm.le.trans (Nat.add_le_add_left h _)
  have cap : s.card*Fintype.card B ≤ mass w u*D := by
    have z := many.trans (Nat.mul_le_mul_right D drop)
    rw [add_mul] at z
    omega
  obtain ⟨x,y,d,e⟩ := rectangle w u 2 D s.card dp (card_filter_le ..) inner outer cap
  obtain ⟨i,hi,j,hj,k,hk,ij,ik,jk⟩ := two_lt_card.mp e
  have f (z : A) (hz : z ∈ both w u x y) :
      z ∈ s ∧ 2<(u z).card ∧ x ∈ u z ∧ y ∈ u z := by
    simpa only [both,w,mem_filter,and_assoc] using hz
  refine ⟨x,y,d,i,(f i hi).1,j,(f j hj).1,k,(f k hk).1,ij,ik,jk,?_⟩
  intro z hz
  simp only [mem_insert,mem_singleton] at hz
  rcases hz with rfl|rfl|rfl
  · exact (f _ hi).2
  · exact (f _ hj).2
  · exact (f _ hk).2

end Akita.ForkRectangle
