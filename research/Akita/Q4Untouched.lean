import Akita.Q4Folds

/-! I0809. Verifier work not previously queried. Expose only
the first two work bits of the eligible keys. An accepting run
can be enlarged by varying each of the still hidden pairs. -/
namespace Akita.Q4Untouched
open Finset Suffix
open scoped Classical
noncomputable section

variable {A Z : Type} [Fintype A] [Fintype Z] {n : ℕ}
abbrev Tape (A Z : Type) := Z × (A → Fin 4)
abbrev Keys (A : Type) (n : ℕ) := Fin n ↪ A
def replace (x : Tape A Z) (u : Keys A n) (b : Fin n → Fin 4) : Tape A Z :=
  (x.1,fun a => if h : ∃ i, u i=a then b h.choose else x.2 a)

omit [Fintype A] [Fintype Z] in
/--
id: F6599
from: [I0809, F4072, E05740]
keywords: [fresh guards, hidden bits, answer table, distinct keys]

The ordered replacement is readable at every selected key.
Writing back the original digits recovers the initial table.
-/
theorem read (x : Tape A Z) (u : Keys A n) (b : Fin n → Fin 4) :
    (∀ i, (replace x u b).2 (u i)=b i) ∧
    replace (replace x u b) u (fun i => x.2 (u i))=x := by
  constructor
  · intro i
    have h : ∃ j, u j=u i := ⟨_,rfl⟩
    simp only [replace,dif_pos h,u.injective h.choose_spec]
  · refine Prod.ext rfl ?_
    funext a
    by_cases h : ∃ i, u i=a
    · simp only [replace,dif_pos h,h.choose_spec]
    simp only [replace,dif_neg h]

variable (T : Tape A Z → Finset A) (key : Tape A Z → Option (Keys A n))

/-- A record contains the queries already made and a list selected
from the returned packet. The list is optional on other runs. -/
def Fixed := ∀ x y : Tape A Z, x.1=y.1 → (∀ a ∈ T x, x.2 a=y.2 a) →
  key x=key y

def Paid (x : Tape A Z) := ∃ u : Keys A n, key x=some u ∧
  ∀ i, u i ∉ T x ∧ x.2 (u i)=0

omit [Fintype A] [Fintype Z] in
/--
id: F6600
from: [I0809, F6599]
keywords: [fixed history, successful work, recovered hidden values]

A selector based on the queried history is unchanged after
varying the untouched pairs. Recover every pair and the entire
original tape using only the enlarged tape.
-/
theorem recover (fixed : Fixed T key) (x : Tape A Z) (u : Keys A n)
    (h : key x=some u) (t : ∀ i, u i ∉ T x ∧ x.2 (u i)=0)
    (b : Fin n → Fin 4) :
    key (replace x u b)=some u ∧
    replace (replace x u b) u (fun _ => 0)=x ∧
    (∀ i, (replace x u b).2 (u i)=b i) := by
  have e := read x u b
  have eq : (fun _ : Fin n => (0 : Fin 4))=(fun i => x.2 (u i)) :=
    funext fun i => (t i).2.symm
  refine ⟨?_,by rw [eq];exact e.2,e.1⟩
  refine (fixed x (replace x u b) rfl ?_).symm.trans h
  intro a ha
  have m : ¬∃ i, u i=a := by
    rintro ⟨i,rfl⟩
    exact (t i).1 ha
  simp only [replace,dif_neg m]

/--
id: F6601
from: [I0809, F6600, F4072]
keywords: [adaptive work queries, verifier completion, probability, injection]

Take any successful subset with n untouched two-bit passes.
The history can contain arbitrary adaptive queries, including
other kinds of outputs, and can depend on the auxiliary tape.
-/
theorem count (fixed : Fixed T key) (s : Finset (Tape A Z))
    (ok : ∀ x ∈ s, Paid T key x) : bound (4^n) 1 s := by
  classical
  choose u h t using (fun x : ↥s => ok x x.2)
  let f : ↥s × (Fin n → Fin 4) → Tape A Z :=
    fun v => replace v.1.val (u v.1) v.2
  have inj : Function.Injective f := by
    rintro ⟨x,b⟩ ⟨y,c⟩ eq
    change replace x.val (u x) b=replace y.val (u y) c at eq
    obtain ⟨k,r,p⟩ := recover T key fixed x (u x) (h x) (t x) b
    obtain ⟨l,v,q⟩ := recover T key fixed y (u y) (h y) (t y) c
    rw [eq] at k
    have eu : u x=u y := Option.some.inj (k.symm.trans l)
    rw [eq,eu] at r p
    exact Prod.ext (Subtype.ext (r.symm.trans v)) (funext fun i => (p i).symm.trans (q i))
  have d := Fintype.card_le_of_injective f inj
  simpa only [bound,one_mul,Fintype.card_prod,Fintype.card_coe,Fintype.card_fun,
    Fintype.card_fin] using d

end
end Akita.Q4Untouched
