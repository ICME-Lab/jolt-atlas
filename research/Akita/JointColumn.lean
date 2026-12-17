import Akita.IncrementTest
import Akita.MassIsolation
import Akita.GuardedPair

/-! I0580. Two typed occurrences, one degree-two coefficient and a
membership-only use of the ordinary table at displaced gaps. -/
namespace Akita.JointColumn
open Finset Polynomial CommonMass MassIsolation RoundTie ColumnLookup IncrementTest
noncomputable section
variable {F I J : Type*} [Field F]

/--
id: F3878
from: [I0480, I0580, E04077]
keywords: [extension tag, base field, disjoint alphabet, injective key]

A fixed off-base element separates arbitrary base-field keys by type.
This uses no size assumption about their integer representatives.
-/
theorem typed {K : Type*} [Field K] (f : K →+* F) (ρ : F) (h : ∀ k, f k ≠ ρ)
    (a b u v : K) :
    f a + ρ * f u = f b + ρ * f v ↔ a=b ∧ u=v := by
  constructor
  · intro eq
    have ht : u=v := by
      by_contra ne
      apply h ((a-b)/(v-u))
      rw [map_div₀, map_sub, map_sub]
      apply (div_eq_iff (sub_ne_zero.mpr (fun e => ne (f.injective e.symm)))).2
      linear_combination eq
    subst v
    exact ⟨f.injective (add_right_cancel eq),rfl⟩
  · rintro ⟨rfl,rfl⟩
    rfl

/--
id: F3879
from: [I0327, I0561, I0580, E04078]
keywords: [exact displacement, quotient, window, honest coverage]

Ordinary quotient and remainder bind the exceptional class and fit
the old absolute displacement limit. Padding is outside this relation.
-/
theorem wrap (n g : ℤ) (hn : 32768 ≤ n ∧ n ≤ 131072) (hg : 0 ≤ g ∧ g ≤ 5583880) :
    let x := g%n
    let j := g/n
    0 ≤ x ∧ x < n ∧ 0 ≤ j ∧ n*j ≤ 5583880 ∧ g=x+n*j ∧
      (j ≠ 0 ↔ n ≤ g) ∧ (n=131072 → j≤42) := by
  have hp : 0 < n := by omega
  have h := Int.emod_add_mul_ediv g n
  have a := Int.emod_nonneg g hp.ne'
  have b := Int.emod_lt_of_pos g hp
  have c := Int.ediv_nonneg hg.1 hp.le
  have hit : g/n ≠ 0 ↔ n ≤ g := by
    constructor
    · intro ne
      have := mul_le_mul_of_nonneg_left (show 1 ≤ g/n by omega) hp.le
      omega
    · intro h₁ h₂
      rw [h₂, mul_zero] at h
      omega
  refine ⟨a,b,c,by omega,h.symm,hit,?_⟩
  intro he
  subst n
  omega

def kept (e : ℤ → ℤ) (x j k : ℤ) : ℤ := if j=0 then e (x-k) else 0

/--
id: F3880
from: [I0435, I0561, I0580, F2957, F3799, E04078]
keywords: [wrapped gap, shift uniqueness, predecessor, zero plateau, integer lift]

Even a proposed quotient list yields the true shift and both columns if
membership, the score bounds and the two masked integer slack tests hold.
-/
theorem restore [Fintype J] (s x j : J → ℤ) (i : J) (v : ZMod P)
    (e : ℤ → ℤ) (n a r : ℤ) (hn : 32768 ≤ n ∧ n ≤ 131072)
    (mono : Antitone e) (tail : ∀ g, 32767 ≤ g → e g = 0)
    (hs : ∀ t, |s t| ≤ 2775556) (hx : ∀ t, 0 ≤ x t ∧ x t < n)
    (hj : ∀ t, 0 ≤ j t ∧ n*j t ≤ 5583880)
    (eq : ∀ t, ((s t+x t+n*j t : ℤ) : ZMod P) = v)
    (pass : ∑ t, kept e (x t) (j t) 0 ≤ a) (fail : a < ∑ t, kept e (x t) (j t) 1)
    (ref : mass e s r ≤ a ∧ a < mass e s (r-1)) :
    (∀ t, r-s t=x t+n*j t) ∧
    ∀ t k, 0 ≤ k → k ≤ 1 → kept e (x t) (j t) k=e (r-k-s t) := by
  obtain ⟨c,hc⟩ := MassIsolation.common s x (fun t => n*j t) i v hs
    (fun t => ⟨(hx t).1,lt_of_lt_of_le (hx t).2 hn.2⟩)
    (fun t => ⟨mul_nonneg (by omega) (hj t).1,(hj t).2⟩) eq
  have copy (t : J) (k : ℤ) (_ : 0 ≤ k) (hk : k ≤ 1) :
      kept e (x t) (j t) k=e (c-k-s t) := by
    have g := hc t
    unfold kept
    split
    · next z => rw [z,mul_zero] at g; congr 1; omega
    · next z =>
        have b := (hx t).1
        have d := (hj t).1
        have := mul_le_mul_of_nonneg_left (show 1 ≤ j t by omega) (show 0 ≤ n by omega)
        exact (tail _ (by omega)).symm
  have q : mass e s c ≤ a := by
    simpa only [mass,fun t => copy t 0 le_rfl (by decide),sub_zero] using pass
  have w : a < mass e s (c-1) := by
    simpa only [mass,fun t => copy t 1 (by decide) le_rfl] using fail
  have h : Antitone (mass e s) :=
    fun _ _ ord => sum_le_sum fun t _ => mono (sub_le_sub ord (le_refl (s t)))
  have same := CommonMass.first _ h _ _ _ ⟨q,w⟩ ref
  subst r
  exact ⟨hc,copy⟩

def line (a b : F) := C a+X*C b
def up (a b c d : F) := 1+X*(line a b * line c d)
def gap (u v : F) := 1+X*line u v

/--
id: F3881
from: [I0532, I0533, I0539, I0580, E04075]
keywords: [single refinement, mixed Up, projected Down, first coefficient, unit guard]

Include the time and suffix multipliers in a and b. At every column
draw the weight still factors into the two mixed matrix projections.
-/
theorem gate (a b c d l h z : F) :
    (up a b c d * line l h).coeff 2 = a*c*h+(b*c+a*d)*l ∧
    (up a b c d).eval z = 1+z*((a+z*b)*(c+z*d)) ∧
    (up a b c d).natDegree ≤ 3 ∧ (up a b c d).coeff 0=1 := by
  refine ⟨?_,by simp only [up,line,eval_add,eval_one,eval_mul,eval_X,eval_C],?_,by simp [up]⟩
  · simp [up,line,coeff_add,coeff_mul,Finset.Nat.sum_antidiagonal_eq_sum_range_succ_mk,
      sum_range_succ,coeff_C,coeff_one,coeff_X]
    ring_nf
    exact Or.inl trivial
  · unfold up line
    compute_degree!

/--
id: F3882
from: [I0436, I0580, E04075, E04078]
keywords: [mass column, displacement mask, wrapped key, coefficient, lookup guard]

An occurrence with both multipliers zero remains a member of the
same weighted lookup while its target contribution vanishes.
-/
theorem address (u v f e z : F) :
    (gap u v * line f e).coeff 2 = u*e+v*f ∧
    (gap u v).eval z = 1+z*(u+z*v) ∧
    (gap u v).natDegree ≤ 2 ∧ (gap u v).coeff 0=1 ∧
    gap (0:F) 0=1 ∧ ((1:F[X])*line f e).coeff 2=0 := by
  refine ⟨?_,by simp only [gap,line,eval_add,eval_one,eval_mul,eval_X,eval_C],?_,by simp [gap],by simp [gap,line],?_⟩
  · simp [gap,line,coeff_add,coeff_mul,Finset.Nat.sum_antidiagonal_eq_sum_range_succ_mk,
      sum_range_succ,coeff_C,coeff_one,coeff_X]
  · unfold gap line
    compute_degree!
  · simp [line,coeff_add]

/--
id: F3883
from: [I0272, I0536, I0575, I0580, F3604, E04075, E04078]
keywords: [guarded joint lookup, adaptive histogram, two poles, symbolic offset, fourth degree]

An unevaluated term of the fixed sources can stay in degree two.
One late table can depend on the column draw but must precede both poles.
-/
theorem risk [Fintype F] [DecidableEq F] {p : ℕ} [CharP F p]
    (s : Finset I) (u : I → F) (w : I → F[X]) (l h : F → F) (b : F)
    (hw : ∀ i, (w i).natDegree ≤ 3) (hk : ∀ i, (w i).coeff 0=1)
    (D : Finset F) (small : s.card < p) (m : F[X]) (hm : m.natDegree ≤ 4)
    (bad : (∃ i ∈ s, u i ∉ D) ∨
      m.coeff 2 ≠ b + (full s u w (fun x => line (l x) (h x))).coeff 2)
    (c : F → F → F) (a : Finset (F × F × F))
    (table : ∀ y ∈ a, m.eval y.1 = y.1^2*b+∑ x ∈ D, c y.1 x * (line (l x) (h x)).eval y.1)
    (ok : ∀ y ∈ a, passes s u (atPoint w y.1) D (c y.1) y.2.1 ∧
      passes s u (atPoint w y.1) D (c y.1) y.2.2) :
    Suffix.bound (Suffix.Q F*Suffix.Q F)
      (4 * Suffix.Q F + (s.card+D.card-1)*(s.card+D.card-1)) a := by
  have deg (x : F) : (line (l x) (h x)).natDegree ≤ 1 := by unfold line; compute_degree!
  let q := X^2*C b
  have hd : q.natDegree ≤ 4 := by unfold q; compute_degree!
  have size : (m-q).natDegree ≤ 3+1 := natDegree_sub_le _ _ |>.trans (max_le hm hd)
  apply IncrementTest.risk s u w (fun x => line (l x) (h x)) 3 1 0 hw deg hk D small
    (m-q) size _ c a _ ok
  · rcases bad with miss | ne
    · exact Or.inl miss
    right
    intro wrong
    apply ne
    rw [← wrong, coeff_sub]
    simp [q,coeff_X_pow]
  · intro y hy
    rw [eval_sub,table y hy]
    simp [q]
    ring

end
end Akita.JointColumn
