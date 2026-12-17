import Akita.WorkPasses

/-! I0607. Work and success for one packet. Small-work acceptance
and the budget of the last verifier are separate counts. -/
namespace Akita.WorkCurve
open Finset Suffix TwoOwners WorkPasses
noncomputable section
variable {Ω : Type*} [Fintype Ω] [DecidableEq Ω] {w q d r c : ℕ}

def large (G : ℕ → Finset Ω) (w : ℕ) :=
  univ.filter fun x => 2048 ≤ passes G w x

omit [DecidableEq Ω] in
/--
id: F4074
from: [I0607]
keywords: [partition, local rate, query type, predictable slack]

A history identifies the attempt type before its response. Keep the
unused portion of the worst-case rate on the cheaper class.
-/
theorem slot {H : Type*} [Fintype H] [DecidableEq H]
    (E G : Finset Ω) (view : Ω → H) (le : r ≤ d)
    (tag : ∀ x ∈ G, ∀ y, view y = view x → y ∈ G)
    (price : ∀ h, (E.filter fun x => view x = h).card * q ≤
      (if ∃ x ∈ G, view x = h then r else d) *
        (univ.filter fun x => view x = h).card) :
    E.card * q + (d-r)*G.card ≤ d*Fintype.card Ω := by
  have split (s : Finset Ω) : s.card = ∑ h, (s.filter fun x => view x = h).card :=
    card_eq_sum_card_fiberwise fun _ _ => mem_univ _
  rw [← card_univ,split E,split G,split univ,sum_mul,mul_sum,mul_sum,← sum_add_distrib]
  refine sum_le_sum fun h _ => ?_
  have pay := price h
  by_cases ht : ∃ x ∈ G, view x = h
  · rw [if_pos ht] at pay
    obtain ⟨x,hx,rfl⟩ := ht
    have eq : G.filter (fun y => view y = view x) = univ.filter (fun y => view y = view x) := by
      ext y
      simp only [mem_filter,mem_univ,true_and]
      exact ⟨And.right,fun hy => ⟨tag x hx y hy,hy⟩⟩
    rw [eq]
    exact (Nat.add_le_add_right pay _).trans (by rw [← add_mul,Nat.add_sub_of_le le])
  · rw [if_neg ht] at pay
    have eq : G.filter (fun x => view x = h) = ∅ :=
      eq_empty_of_forall_notMem fun x hx => ht ⟨x,mem_filter.mp hx⟩
    simpa only [eq,card_empty,mul_zero,add_zero] using pay

omit [Fintype Ω] [DecidableEq Ω] in
/--
id: F4075
from: [I0607]
keywords: [first rejection, verifier completion, adaptive work, geometric sum]

When the next previously untouched native attempt requires a fresh
pass with conditional probability at most 1/2, the total reached
mass is at most twice the initial mass, regardless of the frame count.
-/
theorem reached (live : ℕ → Finset Ω) (n : ℕ)
    (drop : ∀ i < n, (live (i+1)).card * 2 ≤ (live i).card) :
    (∑ i ∈ range n, (live i).card) + 2*(live n).card ≤ 2*(live 0).card := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [sum_range_succ]
    have a := ih fun i hi => drop i (by omega)
    have b := drop n (by omega)
    omega

omit [Fintype Ω] in
/--
id: F4076
from: [I0607, F4075]
keywords: [charged verifier attempts, early termination, fresh work]

Only events with original support at reached fresh sites can use
this shortcut. Previously answered sites are charged upstream.
-/
theorem fresh (s : Finset Ω) (E live : ℕ → Finset Ω) (n : ℕ)
    (drop : ∀ i < n, (live (i+1)).card * 2 ≤ (live i).card)
    (rate : ∀ i < n, (E i).card*q ≤ r*(live i).card)
    (cover : s ⊆ (range n).biUnion E) :
    s.card * q ≤ 2*r*(live 0).card := by
  refine (Nat.mul_le_mul_right q ((card_le_card cover).trans card_biUnion_le)).trans ?_
  rw [sum_mul]
  refine (sum_le_sum (fun i hi => rate i (mem_range.mp hi))).trans ?_
  rw [← mul_sum, mul_comm 2, mul_assoc]
  exact Nat.mul_le_mul_left _ (le_trans (Nat.le_add_right _ _) (reached live n drop))

/--
id: F4077
from: [I0607]
keywords: [query counts, verifier support, double counting]

An execution with many selected work attempts pays for at least
2048 slots in the unconditional sum of reached attempts.
-/
theorem credit (G : ℕ → Finset Ω) (w : ℕ) :
    2048*(large G w).card ≤ ∑ i ∈ range w, (G i).card := by
  calc
    _ = ∑ _x ∈ large G w, 2048 := by simp [mul_comm]
    _ ≤ ∑ x ∈ large G w, passes G w x :=
      sum_le_sum fun _ hx => (mem_filter.mp hx).2
    _ ≤ ∑ x, passes G w x := sum_le_sum_of_subset (subset_univ _)
    _ = _ := by
      unfold passes
      rw [sum_comm]
      simp

/--
id: F4078
from: [I0607, F4077]
keywords: [query budget, verifier completion, amortization, original support]

A conditional verifier bound can spend credit only on the long
part. All original slots are charged unconditionally, including
those on short paths. The event at a slot can be empty.
-/
theorem amortize (E G : ℕ → Finset Ω) (C S : Finset Ω)
    (pay : ∀ i < w, (E i).card*q + (d-r)*(G i).card ≤ d * Fintype.card Ω)
    (completion : C.card*q ≤ c*(large G w).card)
    (budget : c ≤ (d-r)*2048)
    (cover : S ⊆ (range w).biUnion E ∪ C) : bound q (d*w) S := by
  have slots := sum_le_sum (s:=range w) fun i hi => pay i (mem_range.mp hi)
  rw [sum_add_distrib,← sum_mul,← mul_sum,sum_const,card_range,smul_eq_mul] at slots
  have deferred : C.card*q ≤ (d-r)*(∑ i ∈ range w, (G i).card) := by
    refine (completion.trans (Nat.mul_le_mul_right _ budget)).trans ?_
    rw [mul_assoc]
    exact Nat.mul_le_mul_left _ (credit G w)
  unfold bound
  refine (Nat.mul_le_mul_right q ((card_le_card cover).trans (card_union_le _ _))).trans ?_
  rw [add_mul]
  exact (Nat.add_le_add (Nat.mul_le_mul_right _ card_biUnion_le) deferred).trans
    (slots.trans (le_of_eq (by ring)))

/--
id: F4079
from: [I0607, F4073, F4078]
keywords: [single lane, work factor, stopped work, completion, time-success ratio]

The event S excludes separately accounted common errors. The short
case pays one additive 2⁻¹⁵³. Neither preverification hits nor their
conditional prices are conditioned on eventual packet acceptance.
-/
theorem single {H K : Type*} [Fintype H] [DecidableEq H] [Fintype K] [DecidableEq K]
    {P R : ℕ → Finset Ω} {view : ℕ → Ω → H} {later : ℕ → Ω → K}
    (A : Attempts P view 2048) (B : Attempts R later 77) (E G : ℕ → Finset Ω)
    (C S : Finset Ω)
    (pay : ∀ i < w, (E i).card*q + (d-r)*(G i).card ≤ d * Fintype.card Ω)
    (completion : C.card*q ≤ c*(large G w).card)
    (budget : c ≤ (d-r)*2048)
    (covered : S ∩ large G w ⊆ (range w).biUnion E ∪ C)
    (short : ∀ x ∈ S, x ∉ large G w → ∃ t, 1100 ≤ passes P 2048 x + t ∧
      ∀ i < t, x ∈ R i) :
    bound (q*2^153) (d*w*2^153 + q) S := by
  have p := amortize E G C _ pay completion budget covered
  have rare := scarce A B (S \ large G w) (by
    intro x hx
    exact short x (mem_sdiff.mp hx).1 (mem_sdiff.mp hx).2)
  unfold bound at *
  rw [one_mul] at rare
  calc
    _ = ((S ∩ large G w).card*q)*2^153 + ((S \ large G w).card*2^153)*q := by
      rw [← card_sdiff_add_card_inter S (large G w)]
      ring
    _ ≤ _ := (Nat.add_le_add (Nat.mul_le_mul_right _ p) (Nat.mul_le_mul_right _ rare)).trans
      (le_of_eq (by ring))

end
end Akita.WorkCurve
