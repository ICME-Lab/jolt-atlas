import Akita.HingeSquares

/-! I0676. Scalar attainability and the simultaneous optimum for a
signed coefficient budget. -/
namespace Akita.UniversalAtoms
open Finset UniversalGreedy GreedyRadius
variable {I : Type} [Fintype I] {A : Type}

def least (F : A → Prop) (e : A → I → ℝ) (a : A) :=
  F a ∧ ∀ b, F b → weak (e a) (e b)

def bestSquares (F : A → Prop) (e : A → I → ℝ) (a : A) :=
  F a ∧ ∀ b, F b → ∑ i, e a i ^ 2 ≤ ∑ i, e b i ^ 2

/--
id: F4645
from: [I0676, F4644, E04771]
keywords: [squared error, simultaneous optimum, tie independence, feasible set]

If a simultaneous hinge minimum exists, any unweighted square
minimizer is one and conversely. No convexity of the set is required.
-/
theorem ties (F : A → Prop) (e : A → I → ℝ) (nn : ∀ a i, 0 ≤ e a i)
    (att : ∃ a, least F e a) (b : A) :
    bestSquares F e b ↔ least F e b := by
  constructor
  · rintro ⟨hb,win⟩
    obtain ⟨a,ha,h⟩ := att
    have back := (HingeSquares.squares _ _ (nn a) (nn b) (h b hb)).2 (win a ha)
    exact ⟨hb,fun x hx t => (back t).trans (h x hx t)⟩
  · rintro ⟨hb,h⟩
    exact ⟨hb,fun x hx => (HingeSquares.squares _ _ (nn b) (nn x) (h x hx)).1⟩

variable [Nonempty I]

def allowed (cost : I → A → ℕ) (C : ℕ) (z : I → A) :=
  ∑ i, cost i (z i) ≤ C

/--
id: F4646
from: [I0676, F2726, F4639, F4641, E04767, E04770]
keywords: [attainable scalar optimum, separable code, total cost, simultaneous allocation]

An attained scalar lower envelope and ordered gains suffice for
one code to minimize all threshold excesses under a total budget.
-/
theorem transfer (cost : I → A → ℕ) (err : I → A → ℝ) (r : I → ℕ → ℝ)
    (down : falls r) (ord : orders r r)
    (hit : ∀ i n, ∃ a, cost i a ≤ n ∧ err i a = r i n)
    (bound : ∀ i a, r i (cost i a) ≤ err i a) (C : ℕ) :
    ∃ z, least (allowed cost C) (fun w i => err i (w i)) z := by
  obtain ⟨n,tot,ok⟩ := allocate r down C
  choose z fit eq using fun i => hit i (n i)
  refine ⟨z,(sum_le_sum fun i _ => fit i).trans_eq tot,?_⟩
  intro w hw t
  have h := universal r down ord n (fun i => cost i (w i)) ok
    ((show ∑ i, cost i (w i) ≤ C from hw).trans_eq tot.symm)
  dsimp only
  simp_rw [eq]
  exact (h t).trans (sum_le_sum fun i _ =>
    max_le_max (sub_le_sub_right (bound i (w i)) t) le_rfl)

abbrev Triple := ℤ × ℤ × ℤ

def permitted (C : ℕ) (z : I → Triple) :=
  ∑ i, (mass (z i).1 (z i).2.1 (z i).2.2).toNat ≤ C
noncomputable def error (x : I → ℝ) (z : I → Triple) (i : I) :=
  |x i - (val (z i).1 (z i).2.1 (z i).2.2 : ℝ)|

/--
id: F4647
from: [I0407, I0408, I0409, I0676, F2719, F2726, F4636, F4646, E04767, E04770]
keywords: [radix 24, signed digit, Akita coefficient budget, universal quantizer, real weights]

At every common signed radix-24 mass budget one attainable
triple array minimizes all the hinge sums at once.
-/
theorem signed (x : I → ℝ) (C : ℕ) :
    ∃ z, least (permitted C) (error x) z := by
  let r (i : I) (n : ℕ) := rem (x i) n
  have nn (i : I) (n : ℕ) : 0 ≤ r i n := by
    unfold r
    cases n <;> simp only [rem,step] <;> positivity
  have h := lipschitz r step nn (fun _ _ => by simp [r,rem])
    (fun a ha => by rw [step,abs_of_nonneg ha]; exact min_le_left ..)
    (fun a b _ _ => stable a b)
  apply transfer (fun _ (a : Triple) => (mass a.1 a.2.1 a.2.2).toNat)
    (fun i a => |x i - (val a.1 a.2.1 a.2.2 : ℝ)|) r h.1 h.2 _ _ C
  · intro i n
    obtain ⟨a,b,c,hc,eq⟩ := (RadixAtoms.best (x i) n).1
    exact ⟨(a,b,c),Int.toNat_le.mpr hc,eq.symm⟩
  · rintro i ⟨a,b,c⟩
    exact (RadixAtoms.best (x i) _).2 a b c (Int.toNat_le.mp le_rfl)

/--
id: F4648
from: [I0409, I0676, F2730, F4645, F4647, E04771]
keywords: [unweighted quadratic minimum, radix 24, equivalent criteria, all upper tails]

The code may have been computed by any method. Being an exact
unweighted quadratic minimizer is necessary and sufficient.
-/
theorem equivalence (x : I → ℝ) (C : ℕ) (z : I → Triple) :
    bestSquares (permitted C) (error x) z ↔ least (permitted C) (error x) z :=
  ties _ _ (fun _ _ => abs_nonneg _) (signed x C) z

end Akita.UniversalAtoms
