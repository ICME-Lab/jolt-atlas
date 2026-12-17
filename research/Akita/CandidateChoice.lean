import Akita.ScalarRetries

/-! I0606. One reference chosen without inspecting the actual
continuation. Separately, a logical two-lane interface that requires
agreement within a certified lane but no uniqueness across lanes. -/
namespace Akita.CandidateChoice
open Finset Suffix OnlineRetries TwoOwners
noncomputable section

section Reference
variable {X W : Type*} {n : ℕ} (ok : X → Bool)

def takeFirst (s : Option X) (x : X) :=
  match s with
  | some y => some y
  | none => if ok x then some x else none

def live (s : Option X) (x : X) : ℕ :=
  if s.isNone && ok x then 1 else 0

def remaining (s : Option X) : ℕ := if s.isNone then 1 else 0

def reference (y : Fin n → X) (h : ℕ) := path (takeFirst ok) none y h

/--
id: F4058
from: [I0606]
keywords: [first successful continuation, auxiliary tape, selection, provenance]

A reference from a tape is either absent or a qualifying trial.
Every actual use of that trial can rely on a prefix with no earlier
success. There is no dependence on an external distinguished trial.
-/
theorem origin (y : Fin n → X) (h : ℕ) (r : X)
    (chosen : reference ok y h = some r) :
    ok r = true ∧ ∃ i : Fin n, i.val < h ∧ y i = r ∧ reference ok y i = none := by
  induction h with
  | zero => simp [reference,path] at chosen
  | succ j ih =>
    by_cases earlier : reference ok y j = some r
    · obtain ⟨hr,i,lt,p⟩ := ih earlier
      exact ⟨hr,i,by omega,p⟩
    unfold reference at chosen
    rw [path] at chosen
    split at chosen
    · next hj =>
        cases e : path (takeFirst ok) none y j with
        | some z =>
          rw [e] at chosen
          exact False.elim (earlier (by unfold reference; rw [e]; exact chosen))
        | none =>
          rw [e] at chosen
          simp only [takeFirst] at chosen
          split at chosen
          · next hit =>
              have eq := Option.some.inj chosen
              exact ⟨eq ▸ hit,⟨j,hj⟩,Nat.lt_succ_self _,eq,e⟩
          · contradiction
    · exact False.elim (earlier chosen)

/--
id: F4059
from: [I0606, F4058]
keywords: [binding, candidate agreement, first hit, collision certificate]

Any difference of candidates can be charged to a binding obligation
on two qualified trials. If there is no difference, pay either the
finite timeout or one predetermined candidate, for all later tests.
-/
theorem agree (cand : X → W) (y : Fin n → X) (x : X)
    (selected : ok x = true) (collision : Prop)
    (binding : ∀ a b, ok a = true → ok b = true → cand a ≠ cand b → collision) :
    collision ∨ live ok (reference ok y n) x = 1 ∨
      (reference ok y n).map cand = some (cand x) := by
  cases c : reference ok y n with
  | none => exact Or.inr (Or.inl (by simp [live,selected]))
  | some r =>
    by_cases e : cand r = cand x
    · exact Or.inr (Or.inr (by simp [e]))
    exact Or.inl (binding r x (origin ok y n r c).1 selected e)

/--
id: F4060
from: [I0606, F4047, F4048]
keywords: [checkpoint, retry cost, finite timeout, resampling]

At one fixed history the additional expected work is at most the
unconditional cost of one trial. A qualified original with no reference
costs at most one over the chosen auxiliary horizon.
-/
theorem checkpoint [Fintype X] (n : ℕ) (cost : X → ℕ) :
    (∑ u : Tape X n, work (takeFirst ok) none (live ok) cost u) ≤
      (∑ u : Tape X n, cost u.1) ∧
    n * (∑ u : Tape X n, live ok (reference ok u.2 n) u.1) ≤ Fintype.card (Tape X n) := by
  have dec (s : Option X) (x : X) :
      live ok s x + remaining (takeFirst ok s x) ≤ remaining s := by
    cases s <;> cases e : ok x <;> simp [remaining,live,takeFirst,e]
  have down (s : Option X) (y x : X) :
      live ok (takeFirst ok s y) x ≤ live ok s x := by
    cases s <;> cases e : ok y <;> simp [live,takeFirst,e]
  constructor
  · simpa [remaining] using budget (takeFirst ok) none (live ok) n remaining dec cost
  · simpa [remaining,reference] using
      OnlineRetries.timeout (takeFirst ok) none (live ok) n remaining dec down

end Reference

section Pair
variable {Ω H W : Type*} [Fintype Ω] [DecidableEq Ω]
variable {q d n : ℕ}

def asked (E : ℕ → Finset Ω) (lane : ℕ → Ω → Bool) (n : ℕ) (x : Ω) (l : Bool) :=
  ∃ i < n, x ∈ E i ∧ lane i x = l

omit [Fintype Ω] [DecidableEq Ω] in
/--
id: F4061
from: [I0606]
keywords: [two lanes, distinct charges, independent candidates, consistency]

Each lane may obtain a different hypothetical witness. When the
statement is false for every witness, local reference consistency
and correctness without a hit force two distinct charged owners.
The lane of one charged trial is single-valued on that history.
-/
theorem separate (E : ℕ → Finset Ω) (lane : ℕ → Ω → Bool) (x : Ω)
    (actual : Bool → W) (ref : Bool → Option W) (claim : Prop) (falseClaim : ¬claim)
    (agreeing : ∀ l, ref l = some (actual l))
    (truth : ∀ l w, ref l = some w → actual l = w → ¬asked E lane n x l → claim) :
    ∃ i < n, ∃ j < n, i ≠ j ∧ x ∈ E i ∧ x ∈ E j := by
  have bothLanes (l : Bool) : asked E lane n x l :=
    Classical.byContradiction fun h => falseClaim (truth l _ (agreeing l) rfl h)
  obtain ⟨i,hi,u,a⟩ := bothLanes false
  obtain ⟨j,hj,v,b⟩ := bothLanes true
  refine ⟨i,hi,j,hj,?_,u,v⟩
  rintro rfl
  simp [a] at b

variable [Fintype H] [DecidableEq H]

/--
id: F4062
from: [I0606, F4037, F4039, F4061]
keywords: [conditional composition, adaptive histories, paired verification, shared errors]

The assumed shared budget must cover the absence of actual
certificates, reference timeouts, binding and simulation failures.
The price hypothesis must hold before observing future answers.
No hypothesis relates one lane's actual candidate to the other.
-/
theorem compose (E : ℕ → Finset Ω) (lane : ℕ → Ω → Bool) (view : ℕ → Ω → H)
    (s shared : Finset Ω) (a : ℕ) (correct : Ω → Prop)
    (actual : Ω → Bool → W) (ref : Ω → Bool → Option W)
    (past : ∀ i j, i < j → j < n → ∀ x ∈ E i, ∀ y, view j y = view j x → y ∈ E i)
    (rate : ∀ j < n, ∀ h, ((E j).filter (fun x => view j x = h)).card * q ≤
      d * (univ.filter (fun x => view j x = h)).card)
    (common : bound (q*q) a shared) (bad : ∀ x ∈ s, ¬correct x)
    (consistent : ∀ x ∈ s, x ∉ shared → ∀ l, ref x l = some (actual x l))
    (truth : ∀ x ∈ s, x ∉ shared → ∀ l w, ref x l = some w →
      actual x l = w → ¬asked E lane n x l → correct x) :
    bound (q*q) (a+n.choose 2*(d*d)) s := by
  have one (i : ℕ) (hi : i < n) : bound q d (E i) := by
    have h := relative univ (E i) (view i) (by simp) (rate i hi)
    simpa only [univ_inter,card_univ] using h
  exact both E s shared a one (fun i j ij hj =>
    relative _ _ _ (past i j ij hj) (rate j hj)) common fun x hx hn =>
      separate E lane x (actual x) (ref x) (correct x) (bad x hx)
        (consistent x hx hn) (truth x hx hn)
end Pair

end
end Akita.CandidateChoice
