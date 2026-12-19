import Akita.Q4Sampling

/-! I0811. Largest flat view of (34). There is a separate
one-row B per group and one shared one-row D per fold. -/
namespace Akita.Q4SetupPrefix
open Q4Carriers
noncomputable section
set_option maxRecDepth 4096
set_option exponentiation.threshold 2048
def n := 2^23
def inner (g : Group) := g.rank * width g
def outside (g : Group) := g.bWidth*g.bdim
def opening (s : List Group) := dWidth s * 128
def first (v : ℕ) := 64*v
def second := 64*64

/--
id: F6709
from: [I0811, F6693, F6695, F6696, F6698]
keywords: [shared setup, matrix views, inner, sliced outer, partial matrix, flat coefficients]

Each view is a prefix. In particular B uses one slice
width, rather than the sum of the widths of all slices.
-/
theorem maximum :
    inner m=n ∧
    (∀ i ∈ full, inner i≤n ∧ outside i≤n ∧ first (outer i)≤n) ∧
    (∀ l ∈ levels, opening l≤n) ∧ first 128≤n ∧ second≤n := by
  have u : full.all (fun i => decide
      (inner i≤n ∧ outside i≤n ∧ first (outer i)≤n))=true := by decide
  have v : levels.all (fun l => decide (opening l≤n))=true := by decide
  exact ⟨by decide,by simpa only [List.all_eq_true,decide_eq_true_eq] using u,
    by simpa only [List.all_eq_true,decide_eq_true_eq] using v,by decide,by decide⟩

/--
id: F6710
from: [I0811, F6709]
keywords: [additive setup term, sampling width, flat prefix, modular reduction]

The paper's additive bound for a fixed width of 256 bits
fits 2 to the minus 169. The shorter widths have distinct
bounds and can be treated by a different transfer.
-/
theorem additive : n*RoundTie.P*2^169≤2^256 ∧
    n*RoundTie.P*2^105≤2^192 ∧ n*RoundTie.P*2^41≤2^128 := by decide

/--
id: F6711
from: [I0811, F6595, F6693, F6696, F6701, F6704, F6709]
keywords: [shape, fixed setup, extraction profile, compatible levels, terminal input]

The challenge families line up with the scheduled modes.
Every nonterminal response is at a depth supported by the
common scan. The final three sources use full-dimensional
single-magnitude challenges and the same response length.
-/
theorem modes :
    full.map Group.challenge=[64,64,128,128,64,64,128,128,128,128] ∧
    full.map Group.height=[16,16,8,1,1,1,0,0,0,0] ∧
    full.map Group.response=[9,9,9,4,4,4,4,4,3,3] ∧
    (Q4NormBound.checks.map (fun i => (i.1.challenge,width i.1)))=
      [(128,32768),(128,32768),(128,32768)] := by decide

end
end Akita.Q4SetupPrefix
