import Akita.Q4Anchor

/-! I0809. Integer checks for the mathematical guarded schedule.
The paper supplies group extraction and the filtered support
certificate. The two unfiltered family counts use Section 3.2. -/
namespace Akita.Q4Folds
open Q4Guarded Q4Ledger
set_option maxRecDepth 4096
set_option exponentiation.threshold 2048
noncomputable section

def raw (d a b : ℕ) := d.choose a*(d-a).choose b*2^(a+b)
def small := 361715808335458406596740595030299770880
def large := 1046949673839956231392050469602223718400

/--
id: F6595
from: [I0809, F5915, F5916, E05742]
keywords: [challenge family, support count, sparse sampling, split, two magnitudes]

The unfiltered cardinalities and the integer form of the
sufficient difference condition in (20) with splitting two.
-/
theorem populations :
    raw 64 31 10=small ∧ raw 128 31 0=large ∧
    denom≤2^128 ∧ 2^128≤small ∧ 2^128≤large ∧
    RoundTie.P%8=5 ∧ 2*(2*2)^2<RoundTie.P := by
  have fac (d a b : ℕ) (ha : a≤d) (hb : b≤d-a) :
      raw d a b*(a.factorial*b.factorial*(d-a-b).factorial)=d.factorial*2^(a+b) := by
    unfold raw
    calc
      _ = d.choose a * a.factorial *
          ((d-a).choose b * b.factorial * (d-a-b).factorial) * 2^(a+b) := by ring
      _ = _ := by rw [Nat.choose_mul_factorial_mul_factorial hb,
        Nat.choose_mul_factorial_mul_factorial ha]
  refine ⟨?_,?_,by decide⟩
  · apply Nat.eq_of_mul_eq_mul_right
      (show 0 < (31:ℕ).factorial*(10:ℕ).factorial*(64-31-10).factorial by positivity)
    rw [fac _ _ _ (by decide) (by decide)]
    decide
  · apply Nat.eq_of_mul_eq_mul_right
      (show 0 < (31:ℕ).factorial*(0:ℕ).factorial*(128-31-0).factorial by positivity)
    rw [fac _ _ _ (by decide) (by decide)]
    decide

def blocks : List ℕ := [128+512+512,298,68,30,13,16,11,7]
def widths : List ℕ := [28,24,21,20,19,19,18]
def tensor : List ℕ := [19,18,18,17]
def tree := 2^7*(blocks.map Nat.succ).prod
def selected := 3*widths.length+2*widths.sum+tensor.sum
def ordinary := selected+(6+7+4+2+2)
def cap := ordinary+blocks.sum

/--
id: F6596
from: [I0809, F6595, E05741, E05743]
keywords: [seven levels, terminal, extraction tree, indexed coordinate, guards]

Equation (197) uses one extra child per level. Each root
coordinate has its own address within a single root fold.
-/
theorem shape :
    blocks.sum=1595 ∧ widths.sum=149 ∧ tensor.sum=72 ∧
    selected=391 ∧ ordinary=412 ∧ cap=2007 ∧
    tree=2156599200817152 ∧ 4*tree=8626396803268608 := by decide

def prices : List (ℕ × ℕ) :=
  [(4095,12),(511,9),(255,8),(28,5),(6,3),(4,3),(3,2),(5,3),(2,2),(1,1)]

/--
id: F6597
from: [I0809, F6412, F6596, E05743]
keywords: [guard fee, Lemma 10.42, maximum, round degrees, indexed family]

Use the maximal width in each guard class of the ordinary
schedule. Each guarded loss is at most one field unit.
-/
theorem cheap (a : ℕ × ℕ) (h : a ∈ prices) {n : ℕ} (hn : n≤a.1) :
    n≤1*2^a.2 := by
  have d : ∀ x ∈ prices, x.1≤1*2^x.2 := by decide
  exact hn.trans (d _ h)

/--
id: F6598
from: [I0809, F6426, F6596, F6597, E05743]
keywords: [complete verifier, total price, address slack, 41 attempts]

Bound (206) including all application charges. The count of
cheap visits sufficient to pay this debit includes failures.
-/
theorem total (v : Q4System.Mode) :
    completion v+2+cap≤9368 ∧ 9368≤(232-1)*41 ∧
    40+351=selected ∧ 4^351=2^702 := by
  have := (debit v).2.2
  rw [shape.2.2.2.2.2.1]
  exact ⟨by omega,by decide⟩

end
end Akita.Q4Folds
