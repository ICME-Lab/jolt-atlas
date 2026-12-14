import Akita.Residency

/-! Counts for joint causal traces with the Qwen aspect ratios.
Attention counts only entries on or below the diagonal. -/

namespace Akita.Scaling

def body (L h T : ℕ) := 15*L*h^2*T
def head (h V R : ℕ) := V*h*R
def attention (L h T : ℕ) := 2*L*h*T*(T+1)
def cells (L h blocks T R : ℕ) := h*(111*L*T+9*blocks*R)
def hints (L h T R : ℕ) := 2*h*(6*L+1)*T+4*R

/--
id: F0281
from: [I0098, I0084, I0090]
keywords: [causal inference, scaling, trace length]

For a nonempty input the causal trace has at least as many rows
as decisions. The final accepted token does not need another row.
-/
theorem length (P R : ℕ) (p : P ≥ 1) :
    R ≤ P+R-1 ∧ P+R-1+1 = P+R := by omega

/--
id: F0282
from: [I0098, F0281]
keywords: [causal inference, scaling, attention crossover]

Compare useful integer MACs only. The attention threshold
does not depend on the number of layers or the vocabulary.
-/
theorem attentionCross (L h T : ℕ) (l : 0<L) (w : 0<h) (t : 0<T) :
    body L h T < attention L h T ↔ 15*h < 2*(T+1) := by
  have a : body L h T = L*h*T*(15*h) := by unfold body; ring
  have b : attention L h T = L*h*T*(2*(T+1)) := by unfold attention; ring
  rw [a,b,Nat.mul_lt_mul_left (show 0<L*h*T by positivity)]

/--
id: F0283
from: [I0098, F0281]
keywords: [causal inference, scaling, vocabulary projection]

Only response rows use the vocabulary. Varying the split of a
fixed T can affect which projection dominates for a wide vocabulary.
-/
theorem headCross (L h V T R : ℕ) (w : 0<h) :
    body L h T < head h V R ↔ 15*L*h*T < V*R := by
  have a : body L h T = h*(15*L*h*T) := by unfold body; ring
  have b : head h V R = h*(V*R) := by unfold head; ring
  rw [a,b,Nat.mul_lt_mul_left w]

/--
id: F0284
from: [I0098, F0281]
keywords: [causal inference, scaling, marginal cost]

A longer input and a longer response add different work.
The increasing attention cost is the same for the next row in both.
-/
theorem marginal (L h b T R : ℕ) :
    cells L h b (T+1) R = cells L h b T R + 111*L*h ∧
    cells L h b (T+1) (R+1) = cells L h b T R + 111*L*h + 9*b*h ∧
    hints L h (T+1) (R+1) = hints L h (T+1) R + 4 ∧
    attention L h (T+1) = attention L h T + 4*L*h*(T+1) := by
  unfold cells hints attention
  constructor
  · ring
  constructor
  · ring
  constructor <;> ring

/--
id: F0285
from: [I0098, F0283]
keywords: [causal inference, scaling, 28 layers]

Under the exact 28-layer shape the vocabulary projection cannot
exceed the body in MACs. Include the tied vocabulary only once in
the immutable weight count.
-/
theorem fixed (T R : ℕ) (tr : R ≤ T) :
    head 1024 151936 R ≤ body 28 1024 T ∧
    (15*28*1024^2+151936*1024:ℕ) = 595984384 ∧
    (151936+1023)/1024 = (149:ℕ) := by
  unfold head body
  norm_num
  omega

/--
id: F0286
from: [I0098, I0097, F0284]
keywords: [causal inference, scaling, packed witness]

The comparison is logical packed bytes versus one actual
compressed weight input. It does not count GPU cache misses.
-/
theorem packedCross (T : ℕ) :
    (8*598329536 < 3*cells 28 1024 149 T 1 ↔ 501 ≤ T) ∧
    (8*598329536 < 3*cells 28 1024 149 T T ↔ 351 ≤ T) ∧
    (8*1191968768 < 3*cells 28 1024 149 T 1 ↔ 999 ≤ T) ∧
    (8*1191968768 < 3*cells 28 1024 149 T T ↔ 698 ≤ T) := by
  unfold cells
  omega

/--
id: F0287
from: [I0098, F0284, F0286]
keywords: [causal inference, scaling, trace extrapolation]

Verify the two real traces and one extrapolation. The latter
would require a different schedule and a new error budget.
-/
theorem examples :
    cells 28 1024 149 26 11 = 97852416 ∧
    cells 28 1024 149 27 9 = 98288640 ∧
    hints 28 1024 26 11 + 4*15035 = 9059096 ∧
    hints 28 1024 27 9 + 4*16529 = 9411176 ∧
    hints 28 1024 1024 128 = 338*2^20 + 512 ∧
    attention 28 1024 1024 = 60188262400 ∧
    3*cells 28 1024 149 1024 128 / 8 = 1288028160 := by decide

end Akita.Scaling
