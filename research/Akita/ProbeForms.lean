import Akita.AffineProbes

/-! I0702. Affine reads of integer-valued functions in an
arbitrary field, including cancellation of a cleared factor. -/
namespace Akita.ProbeForms
open AffineProbes Finset
open SharedDivisor (low)

variable {S K : Type} [Field K] [Fintype S] {B : ℤ} {T : S → ℤ → K}
variable {f g : ℤ → ℤ}

/--
id: F5075
from: [I0310, I0702, F5063, E04987]
keywords: [free bias, constant reader, affine cost]

Any constant is a free read.
-/
theorem fixed (c : ℤ) : reads B T (fun _ => c) :=
  ⟨c,0,fun _ => 0,fun x _ => by simp⟩

/--
id: F5076
from: [I0310, I0702, F2183, F5063, E04987]
keywords: [table projection, basis entry, single coefficient]

A registered scalar function may be used directly.
-/
theorem entry (s : S) (eq : ∀ x, (f x:K)=T s x) : reads B T f := by
  classical
  refine ⟨0,0,fun i => if i=s then 1 else 0,fun x _ => ?_⟩
  simp [ite_mul,eq]

/--
id: F5077
from: [I0310, I0702, F5064, E04987]
keywords: [public multiplier, scale, affine coefficients]

Any integer multiple is free given the read.
-/
theorem scale (a : ℤ) (h : reads B T f) : reads B T (fun x => a*f x) := by
  simpa using (mix a 0 h h)

/--
id: F5078
from: [I0310, I0702, F5064, E04987]
keywords: [addition, affine read, dictionary closure]

Adding values only changes the coefficients.
-/
theorem plus (h : reads B T f) (e : reads B T g) : reads B T (fun x => f x+g x) := by
  simpa using (mix 1 1 h e)

/--
id: F5079
from: [I0310, I0702, F5064, E04987]
keywords: [subtraction, affine read, dictionary closure]

Subtracting values only changes the coefficients.
-/
theorem minus (h : reads B T f) (e : reads B T g) : reads B T (fun x => f x-g x) := by
  simpa [sub_eq_add_neg] using (mix 1 (-1) h e)

/--
id: F5080
from: [I0310, I0701, I0702, F5054, F5055, F5075, F5077, F5078, E04987]
keywords: [shared digit sum, affine prefix, partial sum, fixed table]

Any prefix of available digits supports arbitrary public weights.
-/
theorem weighted (n : ℕ) (a : ℕ → ℤ) (d : ℕ → ℤ → ℤ)
    (ok : ∀ i, i < n → reads B T (d i)) :
    reads B T (fun x => ∑ i ∈ range n, a i*d i x) := by
  induction n with
  | zero => simpa using (fixed (T:=T) (B:=B) 0)
  | succ n ih =>
    simp only [sum_range_succ]
    exact plus (ih (fun i h => ok i (by omega))) (scale _ (ok n (by omega)))

/--
id: F5081
from: [I0310, I0701, I0702, F5039, F5062, F5064, E04987]
keywords: [field cancellation, cleared form, affine recovery, nonzero public factor]

A public nonzero scalar may be removed even if the identity
holds only on the registered domain.
-/
theorem cancel (q : ℤ) (nz : (q:K)≠0) (h : reads B T f)
    (eq : ∀ x, low B x → f x=q*g x) : reads B T g := by
  obtain ⟨c,d,a,k⟩ := h
  refine ⟨(q:K)⁻¹*c,(q:K)⁻¹*d,fun i => (q:K)⁻¹*a i,fun x hx => ?_⟩
  have e := k x hx
  rw [eq x hx,Int.cast_mul] at e
  simp only [mul_assoc,← mul_sum,← mul_add,← e,inv_mul_cancel_left₀ nz]

end Akita.ProbeForms
