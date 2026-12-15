import Akita.ShortRebuild

/-! I0200. One product level with sequential, message-dependent draws.
Use the same state transition for every implementation. -/
namespace Akita.DeviceLevel
open Finset LowProjection TreeEndpoints WeightedRound QuotientReads
variable {F S : Type*} [Field F]

abbrev Rows (F : Type*) := ℕ → F × F
def val (v : Rows F) (i : ℕ) := (v i).1 * (v i).2
def next (v : Rows F) (r : F) : Rows F := fun i => line r (v (2*i)) (v (2*i+1))
def side (xs : List F) (v : Rows F) (k : ℕ) :=
  ∑ i ∈ range (2^xs.length), weight xs i * val v (2*i+k)
def lead (xs : List F) (v : Rows F) :=
  ∑ i ∈ range (2^xs.length), weight xs i * ProductLeaves.bend (v (2*i)) (v (2*i+1))

/--
id: F1309
from: [I0200, F0784]
keywords: [Boolean average, little-endian address, sumcheck]

The old evaluation is the Boolean average of the two weighted endpoints in the physical order of the pairs.
-/
theorem old (x : F) (xs : List F) (v : Rows F) :
    QuotientReads.bind (x::xs) (val v) 0 = (1-x)*side xs v 0+x*side xs v 1 := by
  rw [QuotientReads.bind, dense]
  unfold side
  rw [mul_sum, mul_sum, ← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  simp only [Nat.mul_zero, Nat.zero_add, Nat.add_zero, mix]
  ring

/--
id: F1310
from: [I0200, F1309, F0734, F0784]
keywords: [sumcheck, multilinear evaluation, product layer]

The quadratic update gives the evaluation of the next folded row table at the old suffix for any draw.
-/
theorem change (x t : F) (xs : List F) (v : Rows F) :
    update x (QuotientReads.bind (x::xs) (val v) 0) (side xs v 1-side xs v 0) (lead xs v) t =
    QuotientReads.bind xs (val (next v t)) 0 := by
  rw [old, dense]
  simp only [Nat.mul_zero, Nat.zero_add]
  exact scalarRound (range (2^xs.length)) (weight xs)
    (fun i => (v (2*i)).1) (fun i => (v (2*i)).2)
    (fun i => (v (2*i+1)).1) (fun i => (v (2*i+1)).2)
    (side xs v 0) (side xs v 1) x t rfl rfl

-- The receipt retains the ordered groups and all draws. Its state may
-- include an opaque duplex sponge and any message framing information.
structure Receipt (F S : Type*) where
  groups : List (List F)
  draws : List F
  claim : F
  last : F × F
  tape : S

def record (g : List F) (r : F) (z : Receipt F S) : Receipt F S :=
  {z with groups := g::z.groups, draws := r::z.draws}

variable [DecidableEq F]
def slope (one : Bool) (xs : List F) (v : Rows F) (x c : F) :=
  if one then
    ShortRebuild.delta x c
      (∑ i ∈ range (2^xs.length), weight xs i *
        ShortRebuild.selected x (val v (2*i)) (val v (2*i+1)))
  else side xs v 1 - side xs v 0

/--
id: F1311
from: [I0200, F1309, F1300, F1301]
keywords: [endpoint selection, equality weight, zero]

On the true claim a selected endpoint recovers the full two-endpoint slope, including the Boolean cases.
-/
theorem agree (one : Bool) (x : F) (xs : List F) (v : Rows F) :
    slope one xs v x (QuotientReads.bind (x::xs) (val v) 0) = side xs v 1 - side xs v 0 := by
  unfold slope
  split
  · rw [old, ShortRebuild.selectSum _ _ (fun i => val v (2*i)) (fun i => val v (2*i+1))]
    exact ShortRebuild.recover x (side xs v 0) (side xs v 1)
  · rfl

def run (draw : S → List F → S × F) (one : Bool) :
    List F → Rows F → F → S → Bool → Receipt F S
  | [],v,c,s,_ =>
    let g := [(v 0).1,(v 0).2]
    let out := draw s g
    ⟨[g],[out.2],c,v 0,out.1⟩
  | x::xs,v,c,s,first =>
    let d := slope one xs v x c
    let k := lead xs v
    let g := if first then [k] else [d,k]
    let out := draw s g
    record g out.2 (run draw one xs (next v out.2) (update x c d k out.2) out.1 false)

/--
id: F1312
from: [I0200, F1311, F1310]
keywords: [Fiat-Shamir, transcript equivalence, adaptive challenge]

For the same initial state and true claim, computing one or both endpoints produces identical groups, adaptive draws, final state and children for any deterministic group transition.
-/
theorem replay (draw : S → List F → S × F) (xs : List F) (v : Rows F) (s : S) (first : Bool) :
    run draw true xs v (QuotientReads.bind xs (val v) 0) s first =
    run draw false xs v (QuotientReads.bind xs (val v) 0) s first := by
  induction xs generalizing v s first with
  | nil => rfl
  | cons x xs ih =>
    rw [run, run]
    rw [agree, agree, change]
    exact congrArg (record _ _) (ih _ _ false)

/--
id: F1313
from: [I0200, F1311, F1310]
keywords: [terminal product, completeness, GKR]

With a true initial claim either prover finishes at the product of the two reported children.
-/
theorem terminal (draw : S → List F → S × F) (xs : List F) (v : Rows F)
    (s : S) (one first : Bool) :
    let out := run draw one xs v (QuotientReads.bind xs (val v) 0) s first
    out.last.1*out.last.2 = out.claim := by
  induction xs generalizing v s first with
  | nil => rfl
  | cons x xs ih =>
    dsimp only
    rw [run]
    dsimp only [record]
    rw [agree, change]
    exact ih _ _ false

/--
id: F1314
from: [I0200]
keywords: [direct evaluation, final point, hidden inputs]

The final children are exactly the two multilinear reads at the actual round draws. The final interpolation draw is excluded.
-/
theorem query (draw : S → List F → S × F) (xs : List F) (v : Rows F)
    (c : F) (s : S) (one first : Bool) :
    let out := run draw one xs v c s first
    out.last = (QuotientReads.bind (out.draws.take xs.length) (fun i => (v i).1) 0,
                QuotientReads.bind (out.draws.take xs.length) (fun i => (v i).2) 0) := by
  induction xs generalizing v c s first with
  | nil => rfl
  | cons x xs ih =>
    dsimp only
    rw [run]
    dsimp only [record, List.length_cons, List.take_succ_cons, QuotientReads.bind]
    exact ih _ _ _ false

/--
id: F1315
from: [I0200]
keywords: [communication, sequential rounds, interpolation]

A nonempty scalar descent with known first endpoints sends two fields per step after omitting the first slope, then a final pair. Each group has a separate draw.
-/
theorem wire (draw : S → List F → S × F) (xs : List F) (v : Rows F)
    (c : F) (s : S) (one first : Bool) :
    let out := run draw one xs v c s first
    out.draws.length = xs.length+1 ∧ out.groups.length = xs.length+1 ∧
    out.groups.flatten.length + (if first && !xs.isEmpty then 1 else 0) = 2*(xs.length+1) := by
  induction xs generalizing v c s first with
  | nil => simp [run]
  | cons x xs ih =>
    dsimp only
    rw [run]
    generalize hp : next v _ = p
    generalize hc : update x _ _ _ _ = q
    generalize hs : (draw _ _).1 = s'
    have h := ih p q s' false
    simp only [Bool.false_and, Bool.false_eq_true, ↓reduceIte, Nat.add_zero] at h
    cases first <;> simp [record, h.1, h.2.1, h.2.2] <;> omega

end Akita.DeviceLevel
