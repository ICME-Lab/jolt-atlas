import Akita.EdgePair

/-! I0716. Fixed-data joint test with an arbitrary family of masks. -/
namespace Akita.EdgeTrial
open Finset JointCount JointBlend EdgePair Suffix
open RoundTie (P)
open ShortRectangle (near)
noncomputable section
variable {F I U A : Type} [Field F] [Fintype I]
variable (φ : ZMod P →+* F)

abbrev Masks (A U I : Type) := A → U → I → Channel → ℤ
def fits (r : I → Sheet) (m : Masks A U I) (o : U → ZMod P) (K : ℤ) (f : A) :=
  ∀ u, near K (exactRead r (m f) u-o u)
def price [Fintype A] (r : I → Sheet) (m : Masks A U I) (o : U → ZMod P) (K : ℤ)
    (n e : ℕ) :=
  ∀ i j, ¬near 134217726 (out (r i) j) →
    ∀ s : Finset A, (∀ f ∈ s, fits r m o K f) → bound n e s

def packet (o : U → ZMod P) (y : U → ℤ) := fun u => φ ((y u : ZMod P)+o u)
def delta (r : I → Sheet) (m : Masks A U I) (o : U → ZMod P)
    (y : Early F I A → U → ℤ) (x : Early F I A) :=
  JointBlend.read (pair φ r).h (liftMask φ (m x.2))-packet φ o (y x)

/--
id: F5376
from: [I0715, I0716, F5374, F5375, E05128, E05131]
keywords: [fixed masks, arbitrary center, response existence, wrong row]

A bad row implies a wrong comparison or a rare set of supports
outside which every adaptive short reply has a nonzero discrepancy.
-/
theorem alternatives [Fintype A] [DecidableEq A] (inj : Function.Injective φ)
    (r : I → Sheet) (m : Masks A U I) (o : U → ZMod P) (K : ℤ)
    (n e : ℕ) (cost : price r m o K n e)
    (cfg : ∀ i, fixed (r i)) (bad : ∃ i, ¬good (r i))
    (y : Early F I A → U → ℤ) (short : ∀ x u, |y x u|≤K) :
    ∃ b : Finset A, bound n e b ∧
      ((∃ i, first (pair φ r) i≠0 ∨ last (pair φ r) i≠0) ∨
      ∀ x : Early F I A, x.2 ∉ b → ∃ u, delta φ r m o y x u≠0) := by
  classical
  rcases fault φ inj r cfg bad with h|⟨i,j,h⟩
  · exact ⟨∅,by simp [bound],Or.inl h⟩
  let b := univ.filter (fits r m o K)
  refine ⟨b,cost i j h b fun _ hf => (mem_filter.mp hf).2,Or.inr ?_⟩
  intro x hx
  by_contra! z
  apply hx
  refine mem_filter.mpr ⟨mem_univ _,fun u => ⟨y x u,short x u,?_⟩⟩
  exact (reply φ inj r (m x.2) o (y x) u).mp (z u)

variable [Fintype U]
def accept (r : I → Sheet) (m : Masks A U I) (o : U → ZMod P)
    (k : Early F I A → F) (y : Early F I A → U → ℤ) (z : Draw F I A U) :=
  check (pair φ r) (liftMask φ (m z.1.2)) z.1.1 (k z.1) (packet φ o (y z.1)) z.2.1 z.2.2

/--
id: F5377
from: [I0714, I0715, I0716, F5371, F5372, F5375, E05131]
keywords: [no fallback, honest mixed product, all masks, precomputed curvature]

Fitting honest masks and true gains give valid replies for every
row vector, response vector and interpolation point.
-/
theorem perfect (inj : Function.Injective φ)
    (r : I → Sheet) (m : Masks A U I) (o : U → ZMod P) (K : ℤ)
    (right : ∀ i, gains (r i)) (allFit : ∀ f, fits r m o K f) :
    ∃ y : A → U → ℤ, (∀ f u, |y f u|≤K) ∧ ∀ z : Draw F I A U,
      accept φ r m o (fun x => AffineBatch.form (bend (pair φ r)) x.1) (fun x => y x.2) z := by
  unfold fits near at allFit
  choose y h g using allFit
  refine ⟨y,h,fun z => ?_⟩
  have p (i : I) := (EdgePair.zero φ inj r i).mpr (right i)
  have e : JointBlend.read (pair φ r).h (liftMask φ (m z.1.2))=packet φ o (y z.1.2) :=
    funext fun u => sub_eq_zero.mp ((reply φ inj r _ _ _ u).mpr (g z.1.2 u))
  unfold accept
  rw [← e]
  exact JointBlend.honest _ _ _ _ _ (funext fun i => (p i).1) (funext fun i => (p i).2)

/--
id: F5378
from: [I0714, I0715, I0716, F5366, F5370, F5376, E05128, E05131]
keywords: [end to end count, implicit normalization, signed response, one product, fixed input]

For any fixed source and addresses with the stated ranges and any
fixed wrong output row or retention condition, the fraction of
accepted two-draw challenges is at most max(3/Q,e/n+1/Q).
-/
theorem count [Fintype F] [DecidableEq F] [Fintype A] [DecidableEq A]
    [DecidableEq I] [DecidableEq U] (inj : Function.Injective φ)
    (r : I → Sheet) (m : Masks A U I) (o : U → ZMod P) (K : ℤ)
    (n e : ℕ) (cost : price r m o K n e)
    (cfg : ∀ i, fixed (r i)) (bad : ∃ i, ¬good (r i))
    (k : Early F I A → F) (y : Early F I A → U → ℤ) (short : ∀ x u, |y x u|≤K)
    (s : Finset (Draw F I A U)) (ok : ∀ z ∈ s, accept φ r m o k y z) :
    bound (n*Q F) (max (3*n) (e*Q F+n)) s := by
  obtain ⟨b,le,h⟩ := alternatives φ inj r m o K n e cost cfg bad y short
  apply JointCount.either _ _ (fun x => AffineBatch.form (bend (pair φ r)) x.1-k x)
    (delta φ r m o y) n e b le h s
  exact fun z hz => (JointBlend.reduce _ _ _ _ _ _ _).mp (ok z hz)

end
end Akita.EdgeTrial
