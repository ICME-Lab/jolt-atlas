import Akita.CappedMass

/-! I0683. An affine remainder shared on an interior slice of a
box is shared on the whole integer hyperplane of that mass. -/
namespace Akita.CappedCongruence
open Finset AxisGrid CappedMass
variable {I : Type} [Fintype I]

/--
id: F4745
from: [I0667, I0673, I0683, F4564, F4617, E04823]
keywords: [unit exchange, positive capacities, capped simplex, interior mass, integer move]

Every exchange between two distinct coordinates can be realized
inside the box. The common part fills all but one unit after
reserving a space at each of the two coordinates.
-/
theorem move (u : I → ℤ) (M : ℤ) (caps : ∀ i, 0 < u i)
    (lo : 0 < M) (hi : M < ∑ i, u i) (i j : I) (ne : i ≠ j) :
    ∃ x y, row u M x ∧ row u M y ∧ ∀ w, dot x w-dot y w=w i-w j := by
  classical
  let v (k : I) := u k-(if k=i then 1 else 0)-(if k=j then 1 else 0)
  have nn (k : I) : 0 ≤ v k := by
    have := caps k
    unfold v
    split_ifs <;> first | omega | grind
  have full : M-1 ≤ ∑ k, v k := by
    simp [v,sum_sub_distrib]
    omega
  obtain ⟨a,ha,_⟩ := fill v (fun _ => 0) (M-1) nn (by omega) full
  let plus (l k : I) := a k + if k=l then 1 else 0
  have legal (l : I) (h : l=i ∨ l=j) : row u M (plus l) := by
    refine ⟨fun k => ?_,by simp [plus,sum_add_distrib,ha.2]⟩
    have b := ha.1 k
    unfold v at b
    unfold plus
    rcases h with rfl|rfl <;> split_ifs at b ⊢ <;> omega
  refine ⟨plus i,plus j,legal i (.inl rfl),legal j (.inr rfl),fun w => ?_⟩
  simp [dot,plus,add_mul,sum_add_distrib,ite_mul]

/--
id: F4746
from: [I0666, I0667, I0683, F4559, F4565, E04806]
keywords: [affine differences, fixed total, integer intercept, common grid]

After extracting a constant from the coefficients the remaining
integral table acts on any signed vector of the same total.
-/
theorem transport (x w B : I → ℤ) (M g c b t : ℤ) (tot : ∑ i, x i = M)
    (shape : ∀ i, w i-c = g*B i) (shift : M*c+b = g*t) :
    dot x w+b = g*(dot x B+t) := by
  have atI (i : I) : x i*w i = x i*c+g*(x i*B i) := by
    linear_combination x i * shape i
  simp only [dot,atI,sum_add_distrib,← sum_mul,← mul_sum,tot]
  linarith only [shift]

/--
id: F4747
from: [I0667, I0673, I0683, F4564, F4617, F4745, F4746, E04806, E04823]
keywords: [affine congruence, modular invariant, capped simplex, coefficient contrasts]

A modular identity on the capped simplex is equivalent to its
constant term and all single differences being divisible. Even
g=0 is allowed, in which case divisibility means exact equality.
-/
theorem criterion (u w : I → ℤ) (M g b : ℤ) (o : I) (caps : ∀ i, 0 < u i)
    (lo : 0 < M) (hi : M < ∑ i, u i) :
    (∀ x, row u M x → g ∣ dot x w+b) ↔
      (g ∣ M*w o+b) ∧ ∀ i, g ∣ w i-w o := by
  constructor
  · intro ok
    have del (i : I) : g ∣ w i-w o := by
      by_cases eq : i=o
      · simp [eq]
      obtain ⟨x,y,hx,hy,test⟩ := move u M caps lo hi i o eq
      simpa only [add_sub_add_right_eq_sub,test w] using dvd_sub (ok x hx) (ok y hy)
    refine ⟨?_,del⟩
    choose B eq using del
    obtain ⟨x,hx,_⟩ := fill u w M (fun i => (caps i).le) lo.le hi.le
    have ident := transport x w B M g (w o) (-(M*w o)) 0 hx.2 eq (by ring)
    convert dvd_sub (ok x hx) (dvd_mul_right g (dot x B+0)) using 1
    linarith only [ident]
  · rintro ⟨⟨t,shift⟩,del⟩ x hx
    choose B shape using del
    exact ⟨_,transport _ _ _ _ _ _ _ _ hx.2 shape shift⟩

/--
id: F4748
from: [I0666, I0673, I0683, F4559, F4746, F4747, E04806, E04823]
keywords: [same low word, signed hyperplane, coarse table, bias propagation, exact decomposition]

If two biased reads share a remainder everywhere on the capped
slice, a single integer affine difference table explains the
agreement even after dropping all signs and caps on the inputs.
-/
theorem extend (u v w : I → ℤ) (M g a b : ℤ) (o : I) (caps : ∀ i, 0 < u i)
    (lo : 0 < M) (hi : M < ∑ i, u i)
    (eq : ∀ x, row u M x → (dot x v+a)%g = (dot x w+b)%g) :
    ∃ B t, ∀ x, ∑ i, x i = M → dot x w+b = dot x v+a+g*(dot x B+t) := by
  let z (i : I) := w i-v i
  have diff (x : I → ℤ) : dot x z+(b-a) = dot x w+b-(dot x v+a) := by
    simp only [z,dot,mul_sub,sum_sub_distrib]
    ring
  have crit := (criterion u z M g (b-a) o caps lo hi).mp fun x hx => by
    rw [diff]
    exact Int.modEq_iff_dvd.mp (eq x hx)
  obtain ⟨t,shift⟩ := crit.1
  choose B shape using crit.2
  refine ⟨B,t,fun x h => ?_⟩
  have step := transport x z B _ _ _ _ _ h shape shift
  rw [diff] at step
  linarith only [step]

/--
id: F4749
from: [I0661, I0666, I0683, F4527, F4559, F4748, E04823]
keywords: [shared quotient, capped attention, affine read, one low division]

After one signed low division all columns need only their own
coarse affine read and the last division.
-/
theorem shared (u v w : I → ℤ) (M g a b : ℤ) (o : I) (caps : ∀ i, 0 < u i)
    (lo : 0 < M) (hi : M < ∑ i, u i) (hg : 0 < g)
    (eq : ∀ x, row u M x → (dot x v+a)%g = (dot x w+b)%g) :
    ∃ B t, ∀ x, ∑ i, x i = M →
      (dot x w+b)/(g*M) = ((dot x v+a)/g+(dot x B+t))/M := by
  obtain ⟨B,t,h⟩ := extend u v w M g a b o caps lo hi eq
  exact ⟨B,t,fun x hx => by rw [h x hx,ReadingClasses.coarse _ _ _ _ hg]⟩

end Akita.CappedCongruence
