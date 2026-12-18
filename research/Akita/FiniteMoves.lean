import Mathlib.Data.ZMod.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic

/-! I0667. Zero tests by iterated differences. The generators need
not commute, act injectively or have any inverse. -/
namespace Akita.FiniteMoves

variable {X I A B : Type*} [AddCommGroup A] [AddCommGroup B]

def degree (T : I → X → X) : ℕ → (X → A) → Prop
  | 0, f => ∀ i x, f (T i x) = f x
  | n+1, f => ∀ i, degree T n (fun x => f (T i x)-f x)

inductive Connected (T : I → X → X) (o : X) : X → Prop
  | start : Connected T o o
  | step {x} (i : I) (h : Connected T o x) : Connected T o (T i x)
  | back {x} (i : I) (h : Connected T o (T i x)) : Connected T o x

def tests (T : I → X → X) (o : X) (d : ℕ) (f : X → A) :=
  ∀ w : List I, w.length ≤ d → f (w.foldr T o) = 0

/--
id: F4562
from: [I0667, F0419, F0420, F1275, F2996, E04731]
keywords: [finite difference, functional degree, directed move, connected component, forward test]

Forward words of length at most the difference degree determine
vanishing even along paths that use some edges backwards.
-/
theorem zero (T : I → X → X) (o : X) (d : ℕ) (f : X → A)
    (h : degree T d f) : tests T o d f ↔ ∀ x, Connected T o x → f x = 0 := by
  have extend (a : X → A) (base : a o = 0)
      (edge : ∀ i x, Connected T o x → a (T i x) = a x) :
      ∀ x, Connected T o x → a x = 0 := by
    intro x path
    induction path with
    | start => exact base
    | step j p ih => exact (edge j _ p).trans ih
    | back j p ih => exact (edge j _ (.back j p)).symm.trans ih
  constructor
  · induction d generalizing f with
    | zero =>
      exact fun pass => extend f (pass [] le_rfl) (fun i x _ => h i x)
    | succ d ih =>
      intro pass
      apply extend f (pass [] (Nat.zero_le _))
      intro i x path
      apply sub_eq_zero.mp
      refine ih _ (h i) ?_ x path
      intro w hw
      exact sub_eq_zero.mpr ((pass (i::w) (by simpa using hw)).trans
        (pass w (by omega)).symm)
  · intro all w bound
    clear bound
    apply all
    induction w with
    | nil => exact .start
    | cons j w ih => exact .step j ih

/--
id: F4563
from: [I0667, F3264, E04731]
keywords: [additive homomorphism, reduction, mixed difference, functional degree]

Differences commute with every additive homomorphism. In a
quotient the functional degree may become smaller.
-/
theorem mapDegree (T : I → X → X) (d : ℕ) (f : X → A) (φ : A →+ B)
    (h : degree T d f) : degree T d (fun x => φ (f x)) := by
  induction d generalizing f with
  | zero => exact fun i x => congrArg φ (h i x)
  | succ d ih =>
    intro i
    simpa only [map_sub] using ih _ (h i)

/--
id: F4564
from: [I0667, F3264, F4562, F4563, E04731]
keywords: [modular identity, forward test, integer polynomial, arbitrary modulus]

No inverse or interpolation denominator is required. In particular
testing one congruence works for every power of two.
-/
theorem divisible (T : I → X → X) (o : X) (d m : ℕ) (f : X → ℤ)
    (h : degree T d f) :
    (∀ w : List I, w.length ≤ d → (m:ℤ) ∣ f (w.foldr T o)) ↔
      ∀ x, Connected T o x → (m:ℤ) ∣ f x := by
  have hh : degree T d (fun x => (f x : ZMod m)) :=
    mapDegree T d f (Int.castRingHom (ZMod m)).toAddMonoidHom h
  simpa only [tests,ZMod.intCast_zmod_eq_zero_iff_dvd] using zero T o d _ hh

/--
id: F4565
from: [I0667, F3264, E04731]
keywords: [integer generators, signed shifts, translation graph, additive combinations]

Starting at o, every signed combination of the allowed increments
lies in the tested component.
-/
theorem combination (v : I → A) (o : A) (s : Finset I) (c : I → ℤ) :
    Connected (fun i x => x+v i) o (o+∑ i ∈ s, c i • v i) := by
  classical
  let T := fun i x => x+v i
  have jump (i : I) (y : A) (h : Connected T o y) (k : ℤ) :
      Connected T o (y+k • v i) := by
    induction k using Int.induction_on with
    | zero => simpa using h
    | succ n ih =>
      rw [add_zsmul,one_zsmul,← add_assoc]
      exact .step i ih
    | pred n ih =>
      apply Connected.back i
      change Connected T o (y+(-↑n-1:ℤ) • v i+v i)
      rw [sub_zsmul,one_zsmul,add_assoc,add_assoc,neg_add_cancel,add_zero]
      exact ih
  induction s using Finset.induction_on with
  | empty =>
    simp only [Finset.sum_empty,add_zero]
    exact .start
  | @insert i s hi ih =>
    rw [Finset.sum_insert hi,add_comm (c i • v i),← add_assoc]
    exact jump i _ ih _

/--
id: F4566
from: [I0667, F4562, E04731]
keywords: [second differences, quadratic response, local probes, arbitrary generators]

An explicit two-step version tests the origin, all one-step
states and all ordered pairs, including repetitions.
-/
theorem two (T : I → X → X) (o : X) (f : X → A) (h : degree T 2 f) :
    (∀ x, Connected T o x → f x = 0) ↔
    f o = 0 ∧ (∀ i, f (T i o) = 0) ∧ (∀ i j, f (T i (T j o)) = 0) := by
  constructor
  · exact fun a => ⟨a o .start,fun i => a _ (.step i .start),
      fun i j => a _ (.step i (.step j .start))⟩
  · rintro ⟨base,one,pair⟩
    apply (zero T o 2 f h).mp
    rintro (_|⟨i,_|⟨j,_|⟨k,l⟩⟩⟩) n
    · exact base
    · exact one i
    · exact pair i j
    · simp at n

end Akita.FiniteMoves
