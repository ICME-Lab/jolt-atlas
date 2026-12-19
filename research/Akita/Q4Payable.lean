import Akita.Q4Revised

/-! I0800. A scalar can join the last signed sumcheck when it
has a public term and one coefficient vector for all raw inputs. -/
namespace Akita.Q4Payable
open Q4Field Q4Raw Q4Low Q4Linear EntryPrices RowCheck Suffix Finset
open scoped Q4Field
noncomputable section

def due (g : E) (a : Coef) (x : Raw) := g-pay (source x) a
def Fits (f : Raw → E) := ∃ g a, ∀ x, f x=due g a x
def spike (i : Cell) : Raw := fun p t j => if (p,t,j)=i then 1 else 0

/--
id: F6343
from: [I0800, F6231, F6244]
keywords: [physical file, signed raw trace, uniqueness, unit vector, basis]

The zero table and the single-cell raw tables uniquely identify
both parts of any proposed signed charge, including its sign.
-/
theorem unique (g h : E) (a b : Coef) (zero : due g a 0=due h b 0)
    (one : ∀ i, due g a (spike i)=due h b (spike i)) : g=h ∧ a=b := by
  have e : g=h := by simpa [due,pay,source] using zero
  subst h
  refine ⟨rfl,?_⟩
  funext i
  have atI (c : Coef) : pay (source (spike i)) c=c i := by
    simp [pay,source,spike,apply_ite inc,mul_ite]
  simpa only [due,atI,sub_right_inj] using one i

variable {f g : Raw → E}

/--
id: F6344
from: [I0800, F6244]
keywords: [sparse coefficient, raw read, public scalar, signed cell]

An arbitrary public scalar and an individual physical read both
admit a price with the verifier's subtraction convention.
-/
theorem basic : (∀ u : E, Fits (fun _ => u)) ∧
    ∀ i, Fits (fun x => source x i) := by
  constructor
  · exact fun u => ⟨u,0,fun x => by simp [due,pay]⟩
  exact fun i => ⟨0,sparse i (-1),fun x => by simp [due,spot]⟩

/--
id: F6345
from: [I0800, F6246, F6344]
keywords: [charge combination, overlapping coefficients, signed trace]

Public and private parts add even when the reads overlap.
-/
theorem Fits.plus (u : Fits f) (v : Fits g) : Fits (fun x => f x+g x) := by
  obtain ⟨s,a,h⟩ := u
  obtain ⟨t,b,k⟩ := v
  exact ⟨s+t,a+b,fun x => by simp only [h,k,due,Q4Linear.append];ring⟩

/--
id: F6346
from: [I0800, F6246, F6344]
keywords: [tag, scalar multiplication, fixed response, signed tape]

A fixed response can weight the charge on either side.
-/
theorem Fits.times (u : Fits f) (c : E) :
    Fits (fun x => c*f x) ∧ Fits (fun x => f x*c) := by
  have h : Fits (fun x => c*f x) := by
    obtain ⟨s,a,t⟩ := u
    refine ⟨c*s,fun i => c*a i,fun x => ?_⟩
    simp only [t,due,pay,mul_sub,mul_sum,mul_assoc]
  exact ⟨h,by simpa only [mul_comm c] using h⟩

/--
id: F6347
from: [I0800, F6345, F6346]
keywords: [charge subtraction, complement, residual]

Taking a difference changes the sign of the second price.
-/
theorem Fits.minus (u : Fits f) (v : Fits g) : Fits (fun x => f x-g x) := by
  simpa only [neg_one_mul,← sub_eq_add_neg] using u.plus (v.times (-1)).1

/--
id: F6348
from: [I0800, F6247, F6345]
keywords: [finite sum, signed residual, public coefficients, family]

No multiplication of two unfixed reads is needed when adding
any finite family with an arbitrary common source.
-/
theorem total {I : Type} (s : Finset I) (a : Raw → I → E)
    (u : ∀ i, Fits (fun x => a x i)) : Fits (fun x => ∑ i ∈ s, a x i) := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa only [sum_empty] using basic.1 0
  | @insert j s h ih =>
    simp only [sum_insert h]
    exact (u j).plus ih

/--
id: F6349
from: [I0800, F6346, F6348]
keywords: [multilinear evaluation, projection, constant point]

Evaluation at a fixed point preserves the single-table form.
-/
theorem probe {n : ℕ} (a : Raw → Row n → E) (r : V E n)
    (u : ∀ i, Fits (fun x => a x i)) : Fits (fun x => project (a x) r) :=
  total univ (fun x i => a x i*eqWeight r i) fun i => ((u i).times _).2

/--
id: F6350
from: [I0800, F6346, F6348]
keywords: [tag mix, public labels, linear test, single table]

An independent family of tags can combine all the scalar charges.
-/
theorem weighted {I : Type} [Fintype I] (b : Raw → I → E) (v : I → E)
    (t : ∀ i, Fits (fun x => b x i)) : Fits (fun x => AffineBatch.form (b x) v) :=
  total univ (fun x i => v i*b x i) fun i => ((t i).times _).1

end
end Akita.Q4Payable
