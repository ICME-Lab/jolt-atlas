import Akita.Q4Output

/-! I0813. Fixed registration, request and mathematical mode.
The first message, including the reported answer, can depend
on the prover's full history. -/
namespace Akita.Q4Experiment
open Q4Evidence Q4Output Q4Application Q4System Q4Request Q4Semantics
  Q4Measure Q4Visits Q4Admission Q4Untouched Suffix Finset
open Q4Play (seen eligible)
open scoped Classical
noncomputable section
set_option exponentiation.threshold 2048

abbrev Seed (w n : ℕ) := Fin n → Fin (2^w)
variable {k w n : ℕ} {r : Request} {m : Network k} {v : Mode} {Z : Type}

structure Run (w n : ℕ) (Z : Type) (v : Mode) (r : Request) (m : Network k) where
  slot : Seed w n → Slot v r m
  first : ∀ x : RealTape w n Z, (slot x.1).p.f.Start
  accepts : RealTape w n Z → Prop
  A : Type
  fee : A → ℕ
  g : RealTape w n Z → History v fee
  guards : Type
  rest : Type
  fg : Fintype guards
  fr : Fintype rest
  key : RealTape w n Z ≃ Tape guards rest
  play : rest → Q4Play.Run guards
  visits : ∀ x, (seen play (key x)).card=(g x).cheap.card
  cost : ∀ x, accepts x → 391≤(eligible play (key x)).card ∧
    ∀ a ∈ eligible play (key x), (key x).2 a=0

attribute [instance] Run.fg Run.fr

variable (p : Run w n Z v r m)
def report (x : RealTape w n Z) := (p.slot x.1).p.report (p.first x)
def long (x : RealTape w n Z) := p.accepts x ∧ 41≤(p.g x).cheap.card
def falseAt (s : Finset (RealTape w n Z)) :=
  ∀ x ∈ s, p.accepts x ∧ ¬Q4Report.result r m (report p x)

def liftTrial {A : Type} [Zero A] (f : RealTape w n Z → A) (y : Trial w n Z) : A :=
  if a : accept w n Z y then f ((Q4Admission.image w n Z y).mp a).choose else 0

/--
id: F6739
from: [I0813, F6718, F6724]
keywords: [uniform experiment, reindexing, rejected trial, tape function]

Probability integrands and address bills have exactly the
same extension by zero on rejected trials.
-/
theorem linked {A : Type} [Zero A] (f : RealTape w n Z → A) (x : RealTape w n Z) :
    liftTrial f (link w n Z x)=f x := by
  have h := (Q4Admission.image w n Z _).mpr ⟨x,rfl⟩
  rw [liftTrial,dif_pos h,(link w n Z).injective ((Q4Admission.image w n Z _).mp h).choose_spec]

variable [Fintype Z]
def skipped := univ.filter fun x => p.accepts x ∧ (p.g x).cheap.card<41

/--
id: F6740
from: [I0813, F6605]
keywords: [projection-specific tape, mandatory guards, short success]

Different projections can expose different sets of low bits
on the same underlying experiment via the supplied bijections.
-/
theorem small : bound (2^702) 1 (skipped p) := by
  have a : bound (2^702) 1 ((skipped p).map p.key.toEmbedding) := by
    apply Q4Play.short p.play
    intro y hy
    obtain ⟨x,b,rfl⟩ := mem_map.mp hy
    obtain ⟨u,t⟩ := (mem_filter.mp b).2
    obtain ⟨j,h⟩ := p.cost x u
    exact ⟨j,(p.visits x).trans_lt t,h⟩
  unfold bound at a ⊢
  rw [card_map,← Fintype.card_congr p.key] at a
  exact a

/--
id: F6741
from: [I0813, F6739, F6740]
keywords: [modified submission, false report, retained tape]

On a retained tape the selected verifier really accepts
and its output is outside the public report relation.
-/
theorem retain {s : Finset (RealTape w n Z)} (bad : falseAt p s)
    {x : RealTape w n Z} (hx : x ∈ kept s (skipped p)) :
    long p x ∧ ¬correct (p.slot x.1).p (p.first x) := by
  have part {A : Type} (u t : Finset A) (i : A) : i ∈ kept u t → i ∈ u ∧ i ∉ t :=
    mem_sdiff.mp
  obtain ⟨g,h⟩ := part _ _ _ hx
  obtain ⟨a,b⟩ := bad x g
  exact ⟨⟨a,le_of_not_gt fun u => h (mem_filter.mpr ⟨mem_univ _,a,u⟩)⟩,b⟩

end
end Akita.Q4Experiment
