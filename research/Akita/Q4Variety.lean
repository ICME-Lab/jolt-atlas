import Akita.Q4Residual

/-! I0804. Count different nonzero aggregate corrections at the
column draw, allowing the set to vary with the fixed exterior. -/
namespace Akita.Q4Variety
open Finset Q4Field Q4Tape Q4Fit Q4Residual Q4System Q4Public
  Q4Semantics Q4Request Suffix
open scoped Q4Field Classical
noncomputable section

variable {Ω A : Type*} [Fintype A]

def replies (x : Draw Ω A) (p : Ω → Prop) (w : Ω) :=
  univ.filter fun z => p (x.put w z)

/--
id: F6446
from: [I0804, F5891, E05689]
keywords: [exact exchange, mean conditional count, finite tape, draw]

Use the exact sum of conditional sizes when a worst-case
exterior would badly overestimate the event.
-/
theorem total [Fintype Ω] (x : Draw Ω A) (p r : Ω → Prop) :
    (fails p r).card*Fintype.card A=
      ∑ w, (replies x (fun y => p y ∧ ¬r y) w).card := by
  let f : Ω × A → ℕ := fun t => if p t.1 ∧ ¬r t.1 then 1 else 0
  have a := Equiv.sum_comp (flip x) f
  rw [Fintype.sum_prod_type,Fintype.sum_prod_type] at a
  change (∑ w, ∑ z, if p (x.put w z) ∧ ¬r (x.put w z) then 1 else 0)=
    ∑ w : Ω, ∑ _ : A, if p w ∧ ¬r w then 1 else 0 at a
  simp only [sum_const,card_univ,smul_eq_mul,mul_ite,mul_zero,mul_one] at a
  simp only [fails,replies,card_filter,sum_mul,ite_mul,zero_mul,one_mul]
  refine a.symm.trans ?_
  refine sum_congr rfl fun w _ => sum_congr rfl fun z _ => ?_
  split_ifs <;> rfl

variable {k : ℕ} {I : Type} [Fintype I] (r : Request) (a : Data r k Ω I) (s : Ω → Prop)
def amount (w : Ω) :=
  Q4Delta.slope (a.s.b.r.b.a.v w).b (a.s.b.r.b.a.h w)
def active (w : Ω) := s w ∧ obs a.s.b.r.b.a w ∧ amount r a w≠0
def choices (w : Ω) :=
  let x := a.s.b.r.b.a.z
  (replies x (active r a s) w).image fun z => amount r a (x.put w z)
def risk (w : Ω) := s w ∧ unresolved r a plain w

/--
id: F6447
from: [I0804, F6433, F6435, F6444, E05689]
keywords: [slope class, at most three, residual event, same exterior]

An unresolved reply with the zero mask has nonzero slope.
At any one slope there can be at most three distinct unresolved
answers, since otherwise they supply a single common mask.
-/
theorem each (w : Ω) :
    (∀ t, risk r a s t → active r a s t) ∧
    ∀ y, ((replies a.s.b.r.b.a.z (risk r a s) w).filter
      fun z => amount r a (a.s.b.r.b.a.z.put w z)=y).card≤3 := by
  let u := a.s.b.r.b.a
  constructor
  · rintro t ⟨g,h⟩
    exact ⟨g,(residual r a t h).2.1,fun e => h.2.2 (.inl (line _ _ _ _ e))⟩
  intro y
  let b := (replies u.z (risk r a s) w).filter fun z => amount r a (u.z.put w z)=y
  change b.card≤3
  by_contra! many
  have t (z) (hz : z ∈ b) : unresolved r a plain (u.z.put w z) :=
    (mem_filter.mp (mem_filter.mp hz).1).2.2
  have q : witness (u.v w) := by
    refine ⟨b,linear y,many,?_⟩
    intro z hz
    have p : obs u (u.z.put w z) := (residual r a _ (t z hz)).2.1
    have c : Q4Delta.slope (u.v (u.z.put w z)).b (u.h (u.z.put w z))=y :=
      (mem_filter.mp hz).2
    simp only [obs,u.beforeZ w,u.z.read] at p
    rw [u.beforeZ] at c
    exact ⟨_,p,line _ _ _ _ c⟩
  obtain ⟨z,hz⟩ := card_pos.mp (show 0<b.card by omega)
  have f : ¬witness (u.v (u.z.put w z)) := (residual r a _ (t z hz)).2.2.1
  rw [u.beforeZ] at f
  exact f q

/--
id: F6448
from: [I0804, F6447]
keywords: [different corrections, reachable slopes, cardinality, adaptive histogram]

Only slopes reached at a matched response in the given event
are counted. Zero and all unused table labels are free.
-/
theorem count (w : Ω) :
    (replies a.s.b.r.b.a.z (risk r a s) w).card≤3*(choices r a s w).card := by
  let x := a.s.b.r.b.a.z
  let b := replies x (risk r a s) w
  let f := fun y => b.filter fun z => amount r a (x.put w z)=y
  have sub : b ⊆ (choices r a s w).biUnion f := by
    intro z hz
    refine mem_biUnion.mpr ⟨amount r a (x.put w z),mem_image.mpr ⟨z,?_,rfl⟩,
      mem_filter.mpr ⟨hz,rfl⟩⟩
    exact mem_filter.mpr ⟨mem_univ _,(each r a s w).1 _ (mem_filter.mp hz).2⟩
  calc
    _ ≤ _ := (card_le_card sub).trans card_biUnion_le
    _ ≤ ∑ _ ∈ choices r a s w, 3 := sum_le_sum fun y _ => (each r a s w).2 y
    _ = _ := by rw [sum_const,smul_eq_mul,mul_comm]

variable [Fintype Ω] (m : Network k) {d : ℕ}
def budget (d : ℕ) := 3*(∑ w, (choices r a s w).card)≤d*Fintype.card Ω

/--
id: F6449
from: [I0804, F6446, F6448]
keywords: [unconditional mean, number of slopes, extra price, clean runs]

The additional application price needs only the stated bound on
the mean support size across resamplings. The inequality uses
the original tape measure even when s includes acceptance.
-/
theorem debit (b : budget r a s d) (h : ∀ w, s w → complete r m a w) :
    Cost (Q E) d s (clean r m a plain) := by
  unfold Cost bound Q
  rw [total a.s.b.r.b.a.z]
  apply le_trans _ b
  rw [mul_sum]
  apply sum_le_sum
  intro w _
  refine le_trans (card_le_card ?_) (count r a s w)
  intro z hz
  simp only [replies,mem_filter,mem_univ,true_and] at hz ⊢
  exact ⟨hz.1,Classical.byContradiction fun n => hz.2 ⟨h _ hz.1,n⟩⟩

/--
id: F6450
from: [I0804, F5895, F6443, F6449]
keywords: [whole lane, physical reader, zero mask, mean correction price]

The extra slope price adds just once. No other application
phase is repeated and the original prover messages are unchanged.
-/
theorem lane (t : structured r a) (b : budget r a s d) (h : ∀ w, s w → complete r m a w) :
    Cost (Q E) (d+oldLoss) s (correct r m a.reader) :=
  (debit r a s m b h).chain (Q4Residual.covered r m a t plain (fun _ _ => rfl))

end
end Akita.Q4Variety
