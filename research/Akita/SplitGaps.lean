import Akita.GapReads

/-! I0335. Bind a short low residue and use a virtual high key.
The two-stage test retains all ties. -/
namespace Akita.SplitGaps
open Finset DirectGaps GapReads
noncomputable section
variable {F I J : Type*} [Field F]

def combine (V h r : ℕ) := r + V*h

/--
id: F2353
from: [I0335, F2309, E02573]
keywords: [low residue, direct window, honest encoding, score gap]

Every original shifted key has a unique division into bounded
parts. The low and high membership tests suffice for the reverse direction.
-/
theorem split {V H : ℕ} (pos : 0<V) (x : ℕ) :
    (x < H*V ↔ x / V < H) ∧ x%V < V ∧ combine V (x/V) (x%V)=x ∧
      ∀ r h, r<V → h<H → combine V h r < H*V ∧
        combine V h r / V = h ∧ combine V h r % V = r := by
  refine ⟨(Nat.div_lt_iff_lt_mul pos).symm,Nat.mod_lt x pos,Nat.mod_add_div x V,?_⟩
  intro r h lo hi
  have div : combine V h r / V=h := by
    rw [combine,Nat.add_mul_div_left _ _ pos,Nat.div_eq_of_lt lo,zero_add]
  exact ⟨(Nat.div_lt_iff_lt_mul pos).mp (div.symm ▸ hi),div,
    by rw [combine,Nat.add_mul_mod_self_left,Nat.mod_eq_of_lt lo]⟩

/--
id: F2354
from: [I0335, E02573]
keywords: [aligned bin, low residue, exact exponential, zero detection]

Use any bin width V times W. The high digit alone determines
the label. The zero test requires both coordinates.
-/
theorem decode (e : ℕ → ℕ) (W : ℕ) {V r : ℕ} (pos : 0<V) (lo : r<V) (h : ℕ) :
    e (combine V h r / (V*W)) = e (h/W) ∧
    (combine V h r=0 ↔ h=0 ∧ r=0) := by
  constructor
  · rw [← Nat.div_div_eq_div_mul,combine,Nat.add_mul_div_left _ _ pos,
      Nat.div_eq_of_lt lo,zero_add]
  · simp [combine,Nat.ne_of_gt pos,and_comm]

/--
id: F2355
from: [I0335, F2314, E02573]
keywords: [field key, high quotient, arbitrary reference, score gap]

Recover the key equation used in the direct maximum proof without
a bound or an integer witness for the field reference.
-/
theorem key (m s d : F) (V h r : ℕ) (nz : (V:F) ≠ 0)
    (high : (m-s-d-r)/(V:F)=(h:F)) :
    m-s-d=(combine V h r:F) := by
  have eq := (div_eq_iff nz).mp high
  simp only [combine,Nat.cast_add,Nat.cast_mul]
  linear_combination eq

/--
id: F2356
from: [I0335, F2315, E02575]
keywords: [terminal, affine read, high key, low indicator, evaluation weights]

Once the fraction reduction gives coefficients A,B, only two
ordinary linear reads of low-code functions remain.
-/
theorem terminal (A B V m s d r w a b t c u z : F) :
    A*((m-s-d-r)/V)+B*(w+a+b*t+c*(u*z)) =
      A/V*(m-s-d)+B*(w+a+b*t) + (-A/V)*r + (B*c*u)*z := by ring

variable [DecidableEq I] [DecidableEq J]
def pick (row : J → I) (u : I → F) (r : J → ℕ) (j : J) : F :=
  if r j=0 then u (row j) else 0
def full (V : ℕ) (h r : J → ℕ) (j : J) := combine V (h j) (r j)

/--
id: F2357
from: [I0335, F2354, F2318, E02575]
keywords: [attainment, virtual row product, zero multiplicity, high singleton]

A high zero with a nonzero low residue contributes nothing. The
remaining high singletons sum to the true row-product endpoint.
-/
theorem count (s : Finset J) (rows : Finset I) (row : J → I)
    (h r : J → ℕ) (u : I → F) {V : ℕ} (pos : 0<V)
    (lo : ∀ j ∈ s, r j<V) (active : ∀ j ∈ s, row j ∈ rows) :
    ∑ j ∈ s, pick row u r j * (zeros s id h j:F) =
      ∑ i ∈ rows, u i * (zeros s row (full V h r) i:F) := by
  have singleton : ∀ j ∈ s, (zeros s id h j:F) = if h j=0 then 1 else 0 := by
    intro j hj
    unfold zeros
    rw [← sum_boole]
    rw [sum_eq_single_of_mem j hj]
    · simp
    · intro i _ ne
      simp [ne]
  have each : ∀ i, (zeros s row (full V h r) i:F) =
      ∑ j ∈ s, if row j=i ∧ full V h r j=0 then (1:F) else 0 := by
    intro i
    exact (sum_boole _ _).symm
  simp_rw [each,Finset.mul_sum]
  rw [sum_comm (s:=rows)]
  apply sum_congr rfl
  intro j hj
  rw [sum_eq_single_of_mem (row j) (active j hj)]
  · rw [singleton j hj]
    have hit := (decode id 1 pos (lo j hj) (h j)).2
    simp only [full,hit]
    by_cases z : r j=0 <;> simp [pick,z]
  · intro i _ ne
    simp [Ne.symm ne]

/--
id: F2358
from: [I0335, F2354, F2357, F2319, E02575]
keywords: [aligned lookup, shifted gap, high table, label, product terminal]

The exact conclusion of the high affine lookup, instantiated on
singleton rows, supplies all three scalar tests for the original
direct construction. The primary membership and lift remain separate.
-/
theorem transfer (s : Finset J) (rows : Finset I) (row : J → I)
    (D : Finset F) (k w : J → F) (d h r : J → ℕ) (u : I → F)
    (e : ℕ → ℕ) (V W : ℕ) (out endpt : F) (pos : 0<V)
    (lo : ∀ j ∈ s, r j<V) (active : ∀ j ∈ s, row j ∈ rows)
    (ok : exactReads s s D id k w d h (pick row u r) (fun n => e (n/W)) out endpt) :
    (∑ j ∈ s, if d j=0 then 0 else (e (full V h r j / (V*W)):F)) = 0 ∧
      out = ∑ j ∈ s, w j * (e (full V h r j / (V*W)):F) ∧
      endpt = ∑ i ∈ rows, u i * (zeros s row (full V h r) i:F) := by
  obtain ⟨_,mask,v,z⟩ := ok
  refine ⟨Eq.trans ?_ mask,v.trans ?_,z.trans (count _ _ _ _ _ _ pos lo active)⟩
  · apply sum_congr rfl
    intro j hj
    rw [full,(decode e W pos (lo j hj) (h j)).1]
  · apply sum_congr rfl
    intro j hj
    rw [full,(decode e W pos (lo j hj) (h j)).1]

end
end Akita.SplitGaps
