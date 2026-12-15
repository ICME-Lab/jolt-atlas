import Akita.DummyProduct

/-! I0351. Use arbitrary early field values in a binary count
product. Bitness, mass and the key multiset follow together. -/
namespace Akita.DummyDigits
open Finset DummyProduct Suffix
noncomputable section
variable {F I : Type*} [Field F]

def actual (k : Multiset F) (d : ℕ) : Bag F :=
  (k.map fun x => (x,0)) + Multiset.replicate d (0,1)
def code (v : F × F) := (v.2*v.1,1-v.2)
def encoded (s : Bag F) : Bag F := s.map code
def bits (s : Bag F) := ∀ v ∈ s, v.2=0 ∨ v.2=1

def expanded (s : Finset I) (a c : I → F) (w : I → ℕ) :=
  ∑ i ∈ s, Multiset.replicate (w i) (a i,c i)

def cell (z u a c : F) := z-u+c*(u-a)

/--
id: F2445
from: [I0351, F0878, F2442, E02623]
keywords: [dummy multiplier, field digits, positive exponents, product tree]

The two product roots use only the ordinary occurrences, a public
power and one affine factor at each digit position. -/
theorem products (k : Multiset F) (d : ℕ) (s : Finset I) (a c : I → F)
    (w : I → ℕ) (r : Draw F) :
    test (actual k d) r = TaggedProducts.product k (r 0)*(r 0-r 1)^d ∧
    test (encoded (expanded s a c w)) r =
      ∏ i ∈ s, cell (r 0) (r 1) (a i) (c i) ^ w i := by
  constructor
  · simp [test,actual,TaggedProducts.product,Multiset.map_map]
  · classical
    induction s using Finset.induction_on with
    | empty => simp [test,encoded,expanded]
    | @insert i s h ih =>
      rw [prod_insert h,← ih,expanded,sum_insert h]
      unfold test encoded expanded
      simp only [Multiset.map_add,Multiset.map_replicate,Multiset.prod_add,
        Multiset.prod_replicate,code,cell]
      congr 2
      ring

/--
id: F2446
from: [I0351, F2441, E02623]
keywords: [unconstrained counts, automatic bitness, exact histogram, field]

A fake digit produces a second component absent from both
real pairs and dummy pairs. -/
theorem forced (s : Bag F) (k : Multiset F) (d : ℕ)
    (e : encoded s=actual k d) : bits s := by
  intro v hv
  have a : code v ∈ actual k d := e ▸ Multiset.mem_map_of_mem code hv
  rcases Multiset.mem_add.mp a with h|h
  · obtain ⟨x,_,m⟩ := Multiset.mem_map.mp h
    have t : 0=1-v.2 := congrArg Prod.snd m
    exact .inr (sub_eq_zero.mp t.symm).symm
  · have t : 1-v.2=1 := congrArg Prod.snd (Multiset.mem_replicate.mp h).2
    exact .inl (by linear_combination -t)

/--
id: F2447
from: [I0351, F0885, F2446, E02623]
keywords: [positive bit weight, binary digit, public capacity, occurrence count]

Each positive-weight location is forced individually.
The total capacity counts the formal copies, not the leaves. -/
theorem positions (s : Finset I) (a c : I → F) (w : I → ℕ) :
    (expanded s a c w).card=(∑ i ∈ s, w i) ∧
    (bits (expanded s a c w) ↔ ∀ i ∈ s, w i≠0 → c i=0 ∨ c i=1) := by
  refine ⟨by simp [expanded,Multiset.card_sum],?_,?_⟩
  · intro t i hi pos
    exact t (a i,c i) (Multiset.mem_sum.mpr ⟨i,hi,Multiset.mem_replicate.mpr ⟨pos,rfl⟩⟩)
  · intro t v hv
    obtain ⟨i,hi,h⟩ := Multiset.mem_sum.mp hv
    obtain ⟨pos,rfl⟩ := Multiset.mem_replicate.mp h
    exact t i hi pos

variable [DecidableEq F]

def kept (s : Bag F) := (s.filter fun v => v.2=1).map Prod.fst
def takeReal (s : Bag F) := (s.filter fun v => v.2=0).map Prod.fst

/--
id: F2448
from: [I0351, F2446, E02623]
keywords: [multiset filtering, real zero, dummy tag, multiplicity]

Selecting the real tag recovers the entire multiset, including
true occurrences of the key zero. -/
theorem read (s : Bag F) (k : Multiset F) (d : ℕ) :
    takeReal (actual k d)=k ∧ takeReal (encoded s)=kept s := by
  constructor
  · have empty : (Multiset.replicate d ((0,1) : F × F)).filter (fun v => v.2=0)=0 := by
      induction d with
      | zero => simp
      | succ d ih => simp [Multiset.replicate_succ,ih]
    unfold takeReal actual
    rw [Multiset.filter_add,empty,add_zero,Multiset.filter_eq_self.mpr]
    · simp [Multiset.map_map]
    intro v h
    obtain ⟨x,_,rfl⟩ := Multiset.mem_map.mp h
    rfl
  · induction s using Multiset.induction_on with
    | empty => simp [takeReal,encoded,kept]
    | cons v s ih =>
      unfold takeReal encoded kept at *
      simp only [code] at ih
      by_cases e : v.2=1
      · simp [code,e,ih]
      · simp [code,sub_eq_zero,Ne.symm e,e,ih]

/--
id: F2449
from: [I0351, F2446, F2448, E02623]
keywords: [integer mass, arbitrary characteristic, histogram equality, honest digits]

A formal match is equivalent to all three original conditions
without lifting a mass equation from the field. -/
theorem exactCounts (s : Bag F) (k : Multiset F) (d : ℕ) :
    encoded s=actual k d ↔ bits s ∧ kept s=k ∧ s.card=k.card+d := by
  constructor
  · intro e
    have h := read s k d
    exact ⟨forced s k d e,h.2.symm.trans (e ▸ h.1 : takeReal (encoded s)=k),
      by simpa [encoded,actual] using congrArg Multiset.card e⟩
  · rintro ⟨ok,rfl,cap⟩
    induction s using Multiset.induction_on generalizing d with
    | empty =>
      simp [kept] at cap
      simp [← cap,encoded,actual,kept]
    | cons v s ih =>
      have a := ok v (Multiset.mem_cons_self ..)
      have b : bits s := fun r h => ok r (Multiset.mem_cons_of_mem h)
      rcases a with e|e
      · have w : kept (v ::ₘ s)=kept s := by simp [kept,e]
        rw [w,Multiset.card_cons] at cap
        have le : (kept s).card ≤ s.card := by
          simp only [kept,Multiset.card_map]
          exact Multiset.card_le_card (Multiset.filter_le ..)
        cases d with
        | zero => omega
        | succ d =>
          specialize ih d b (by omega)
          rw [w]
          unfold encoded actual at *
          simp only [code] at ih
          simp [code,e,Multiset.replicate_succ,ih]
      · have w : kept (v ::ₘ s)=v.1 ::ₘ kept s := by simp [kept,e]
        rw [w,Multiset.card_cons,Multiset.card_cons] at cap
        specialize ih d b (by omega)
        rw [w]
        unfold encoded actual at *
        simp only [code] at ih
        simp [code,e,ih]

/--
id: F2450
from: [I0351, F2444, F2449, E02623]
keywords: [untrusted multiplicity, independent dummy, exact count recovery, conditional soundness]

Even a wrong histogram using only legal keys or a wrong bit
with the right total is covered by the same bound. -/
theorem risk [Fintype F] (s : Bag F) (k : Multiset F) (d : ℕ)
    (cap : s.card=k.card+d) (bad : ¬bits s ∨ kept s≠k)
    (t : Finset (Draw F × Draw F))
    (ok : ∀ r ∈ t, test (encoded s) r.1=test (actual k d) r.1 ∧
      test (encoded s) r.2=test (actual k d) r.2) :
    bound (Q F*Q F) (s.card*s.card) t := by
  have ne : encoded s≠actual k d := fun e =>
    let h := (exactCounts s k d).mp e
    bad.elim (fun f => f h.1) (fun f => f h.2.1)
  simpa [encoded,actual,cap] using twice _ _ ne t ok

omit [DecidableEq F] in
/--
id: F2451
from: [I0351, F2445, E02623]
keywords: [fixed dummy, adaptive forgery, counterexample, affine scale]

If the dummy tag is known before binding the field digit, one
factor can simulate an arbitrary occurrence at every pole. -/
theorem adapt (u a k : F) (h : u≠a) :
    ∀ z, cell z u a ((u-k)/(u-a))=z-k := by
  intro z
  rw [cell,div_mul_cancel₀ _ (sub_ne_zero.mpr h)]
  ring

end
end Akita.DummyDigits
