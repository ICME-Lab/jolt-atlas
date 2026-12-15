import Akita.TreeLedger
import Akita.BlockScores

/-! I0206. A cut fixes the local endpoint errors together. Follow one
of them and protect the accumulated discrepancy against adaptive later
additions. All field experiments here are uniform and conditional. -/
namespace Akita.CutPath
open Finset Suffix Transcript
noncomputable section
variable {F I : Type*} [Field F] {m k n : ℕ}

/--
id: F1387
from: [I0206]
keywords: [weighted sum, cut, error propagation]

A nonzero combination of endpoint differences identifies at least one wrong local endpoint vector, even if some selectors vanish.
-/
theorem witness (s : Finset I) (c : I → F) (d : I → V F m)
    (bad : ∃ b, (∑ i ∈ s, c i * d i b) ≠ 0) :
    ∃ i ∈ s, d i ≠ 0 := by
  obtain ⟨b,h⟩ := bad
  by_contra! eq
  exact h (sum_eq_zero fun i hi => by rw [eq i hi]; simp)

def triple (e : V F 2) (d t : F) : V F 3 := ![e 0, e 1, d - t]

/--
id: F1388
from: [I0206]
keywords: [gap score, endpoint error, scalar read]

The three branch coefficients vanish exactly when both score endpoints agree and the terminal and score errors coincide.
-/
theorem tripleZero (e : V F 2) (d t : F) : triple e d t = 0 ↔ e = 0 ∧ d = t := by
  constructor
  · intro h
    refine ⟨?_,sub_eq_zero.mp (congrFun h 2)⟩
    funext j
    fin_cases j
    · exact congrFun h 0
    · exact congrFun h 1
  · rintro ⟨rfl,rfl⟩
    funext j
    fin_cases j <;> simp [triple]

/--
id: F1389
from: [I0206]
keywords: [batching, score projection, fresh coins]

Two fresh endpoint weights and the subsequent independent scalar weight implement one affine three-lane test when its coefficients have already been fixed.
-/
theorem ordered (a : F) (e : V F 2) (d t u v w : F) :
    a + AffineBatch.form (triple e d t) ![u,v,w] =
      a + (u*e 0 + v*e 1) + w*(d-t) := by
  simp [AffineBatch.form,triple,Fin.sum_univ_succ]
  ring

/--
id: F1390
from: [I0206]
keywords: [adaptive coefficient, cancellation]

Choosing a coefficient after its nonzero multiplier can cancel any previous discrepancy.
-/
theorem cancel (a u : F) (hu : u ≠ 0) : ∃ x : F, a + u*x = 0 := by
  refine ⟨-a/u,?_⟩
  field_simp
  ring

/--
id: F1391
from: [I0206]
keywords: [ordered transcript, additive cancellation]

A fixed nonzero slope cannot preserve the incoming value on any nonzero draw. An arbitrary later additive offset can always restore zero.
-/
theorem changed (a d : F) (hd : d ≠ 0) :
    (∀ w : F, a+w*d = a → w = 0) ∧ (∀ w : F, ∃ b : F, a+w*d+b = 0) := by
  constructor
  · intro w h
    exact (mul_eq_zero.mp (add_eq_left.mp h)).resolve_right hd
  · intro w
    exact ⟨-(a+w*d),add_neg_cancel _⟩

inductive Chain (F : Type*) (m : ℕ) : ℕ → Type _
  | done : Chain F m 0
  | add {k : ℕ} (d : V F m) (next : V F m → Chain F m k) : Chain F m (k+1)

abbrev Tape (F : Type*) (m k : ℕ) := Fin k → V F m

def finish : {k : ℕ} → Chain F m k → F → Tape F m k → F
  | 0, .done, a, _ => a
  | _+1, .add d nxt, a, v =>
      finish (nxt (v 0)) (a + AffineBatch.form d (v 0)) (Fin.tail v)

variable [Fintype F] [DecidableEq F]

/--
id: F1392
from: [I0206, F0534, F1191]
keywords: [affine batching, adaptive branches, conditional soundness]

Starting with a nonzero discrepancy, any k further affine vector additions with coefficients chosen from the past can end at zero on at most k field units of uniform continuations.
-/
theorem protect (path : Chain F m k) (a : F) (ha : a ≠ 0)
    (s : Finset (Tape F m k)) (win : ∀ v ∈ s, finish path a v = 0) :
    bound (Q F) k s := by
  induction path generalizing a with
  | done =>
    have z : s = ∅ := eq_empty_iff_forall_notMem.mpr fun v hv => ha (win v hv)
    simp [z,bound]
  | @add k d next ih =>
    let e : V F m × Tape F m k ≃ Tape F m (k+1) := Fin.consEquiv (fun _ => V F m)
    let p := s.map e.symm.toEmbedding
    have h : bound (Q F) (1+k) p := by
      refine Suffix.join p _ _ _ _ (GateProjection.affineLane a d (Or.inr ha)) ?_
      intro u hu
      refine ih u _ (fun z => hu (mem_filter.mpr ⟨mem_univ _,z⟩)) _ ?_
      intro v hv
      have hp := (mem_filter.mp hv).2
      have hs : e (u,v) ∈ s := by
        obtain ⟨r,hr,eq⟩ := mem_map.mp hp
        rwa [← eq, Equiv.toEmbedding_apply, Equiv.apply_symm_apply]
      simpa [e,Fin.consEquiv,finish] using win _ hs
    unfold p at h
    rw [bound,card_map,Fintype.card_congr e, Nat.add_comm 1] at h
    exact h

/--
id: F1393
from: [I0206, F0534, F1191, F1392]
keywords: [pivot branch, terminal read, raw fractions]

One fixed wrong endpoint vector at the selected branch suffices for the cost of one unit plus the remaining mixers, regardless of the previous aggregate.
-/
theorem selected (a : F) (d : V F m) (hd : d ≠ 0)
    (tail : V F m → Chain F m k) (s : Finset (V F m × Tape F m k))
    (win : ∀ u v, (u,v) ∈ s → finish (tail u) (a + AffineBatch.form d u) v = 0) :
    bound (Q F) (1+k) s := by
  refine Suffix.join s _ _ _ _ (GateProjection.affineLane a d (Or.inl hd)) ?_
  intro u hu
  exact protect (tail u) _ (fun z => hu (mem_filter.mpr ⟨mem_univ _,z⟩)) _
    fun v hv => win u v (mem_filter.mp hv).2

/--
id: F1394
from: [I0206, F0534, F1217, F1388, F1393]
keywords: [score batch, quadratic sumcheck, affine accumulation]

A wrong scalar at a chosen restart with n score rounds costs at most twice n, one branch mixer and k subsequent mixers under the stated endpoint and continuation checks.
-/
theorem scores (h : Good F 1) (tape : Messages F 1 n) (d t : F) (hd : d ≠ 0)
    (e : V F n → V F 2) (a : V F n → F)
    (tail : V F n → V F 3 → Chain F 3 k)
    (s : Finset (V F n × V F 3 × Tape F 3 k))
    (ends : ∀ x u v, (x,u,v) ∈ s → e x = 0 → run tape t x = 0)
    (win : ∀ x u v, (x,u,v) ∈ s →
      finish (tail x u) (a x + AffineBatch.form (triple (e x) d t) u) v = 0) :
    bound (Q F) (n*2 + (1+k)) s := by
  refine Suffix.join s _ _ _ _ (BlockScores.lostScore h tape t) ?_
  intro x hx
  by_cases z : triple (e x) d t = 0
  · obtain ⟨he,rfl⟩ := (tripleZero _ _ _).mp z
    have empty : sectionAt s x = ∅ := by
      refine eq_empty_iff_forall_notMem.mpr ?_
      rintro ⟨u,v⟩ hv
      exact hx (mem_filter.mpr ⟨mem_univ _,hd,ends x u v (mem_filter.mp hv).2 he⟩)
    simp [empty,bound]
  exact selected (a x) _ z (tail x) _ fun u v hv => win x u v (mem_filter.mp hv).2

variable {A B : Type*} [Fintype A] [DecidableEq A] [Fintype B] [DecidableEq B]

omit [Fintype F] [DecidableEq F] in
/--
id: F1395
from: [I0206, F0534, F1026, F1387]
keywords: [conditional sections, cut, maximum path]

If the cut fixes an erroneous local pair before the continuations, the largest applicable local bound after the cut suffices in addition to the common upper cost.
-/
theorem branch (s : Finset (A × B)) (u v q : ℕ) (bad : Finset A)
    (price : bound q u bad) (idx : Finset I) (c : A → I → F) (d : A → I → V F m)
    (cost : I → ℕ) (cap : ∀ i ∈ idx, cost i ≤ v)
    (split : ∀ x ∉ bad, ∀ y, (x,y) ∈ s → ∃ b, (∑ i ∈ idx, c x i * d x i b) ≠ 0)
    (later : ∀ x ∉ bad, ∀ i ∈ idx, d x i ≠ 0 → bound q (cost i) (sectionAt s x)) :
    bound q (u+v) s := by
  refine Suffix.join s bad _ _ _ price ?_
  intro x hx
  by_cases emp : sectionAt s x = ∅
  · simp [emp,bound]
  obtain ⟨y,hy⟩ := nonempty_iff_ne_empty.mpr emp
  obtain ⟨i,hi,ne⟩ := witness idx (c x) (d x) (split x hx y (mem_filter.mp hy).2)
  exact ComparisonRisk.grow _ (later x hx i hi ne) (cap i hi)

variable {C : Type*} [Fintype C] [DecidableEq C]

/--
id: F1396
from: [I0206, F1229, F1230]
keywords: [interactive soundness, conditional prefix, restart]

Arbitrary earlier transcripts are free for the chosen branch if its descent and the surviving continuation bounds hold pointwise for every such prefix.
-/
theorem skipPrior (s : Finset (A × B × C)) (u v : ℕ) (localError : A → B → F)
    (desc : ∀ x, bound (Q F) u (univ.filter (fun y => localError x y = 0)))
    (last : ∀ x y, localError x y ≠ 0 → bound (Q F) v (sectionAt (sectionAt s x) y)) :
    bound (Q F) (u+v) s := by
  refine EndpointRisk.ignoreFold s _ _ fun x => ?_
  exact EndpointRisk.push _ _ _ _ _ (desc x) (last x)

def lower (k n : ℕ) (fraction : Bool) :=
  TreeLedger.count fraction (n-k) n

def depth : Fin 10 → ℕ := ![27,27,27,27,24,23,22,27,27,27]
def score : Fin 10 → ℕ := ![0,22,24,24,0,0,0,0,22,24]
def scalar (i : Fin 10) := lower 5 (depth i) false + 2 * score i + (10 - i.val)
def fraction (i : Fin 7) := lower 4 25 true + (7 - i.val)

/--
id: F1397
from: [I0206]
keywords: [attention, scalar cut, score projection]

At the specified ten depths and score lengths the ordered branch allowance is at most 296 and is attained at index two.
-/
theorem scalarMaximum : (∀ i, scalar i ≤ 296) ∧ scalar 2 = 296 := by decide

/--
id: F1398
from: [I0206]
keywords: [LogUp, fraction cut, raw children]

With seven equal four-level descents the largest selected allowance including remaining mixers is 191.
-/
theorem fractionMaximum : (∀ i, fraction i ≤ 191) ∧ fraction 0 = 191 := by decide

/--
id: F1399
from: [I0206]
keywords: [cost ledger, selected path, Qwen3-0.6B]

At height 1024 the two upper and selected costs are 896 and 761, giving 5072 after replacing the two branch sums in the scored tree total.
-/
theorem height :
    TreeLedger.count false 2 25 + 2 + scalar 2 = 896 ∧
    TreeLedger.count true 3 24 + 3 + fraction 0 = 761 ∧
    598 + 2 + 7*240 + 210 + 200 + 190 + 10 + 237 = 3127 ∧
    567 + 3 + 7*(184+1) = 1865 ∧
    8170 + 237 - (3127+1865) + (896+761) = 5072 := by decide

/--
id: F1400
from: [I0206]
keywords: [work predicate, dyadic allocation, conditional error]

For the indicated partial allowance at 115 bits, two 18-bit work words fit while lowering either by one with the other unchanged fails. Even the smaller comparison at 16 bits exhausts the remaining room.
-/
theorem twoGuards :
    let q := (2^64-59)^2
    let b := 5072 + 331 + 140
    let a := 254803968
    let t := 234946560
    (b*2^18+a+t)*2^115 < q*2^18 ∧
    (b*2^18+a+2*t)*2^115 > q*2^18 ∧
    (b*2^18+2*a+t)*2^115 > q*2^18 ∧
    (b*2^16+t)*2^115 > q*2^16 := by decide

/--
id: F1401
from: [I0206]
keywords: [security budget, conditional loss]

At the stated field order the earlier scoped tree and gate allowance exceeds the 115-bit one-completion limit. The path allowance fits that limit but with 140 more losses exceeds the 116-bit limit.
-/
theorem threshold :
    let q := (2^64-59)^2
    (8170 + 237 + 331)*2^115 > q ∧ (5072 + 331)*2^115 < q ∧
    (5072 + 331 + 140)*2^116 > q := by decide

end
end Akita.CutPath
