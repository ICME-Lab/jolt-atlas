import Akita.Q4Chronology

/-! I0819. Ordinary and deferred sumcheck with the same public trajectory. -/
namespace Akita.Q4Ordinary
open Q4Field Q4Question Q4Program Q4Cube Q4Checks Q4Carry Suffix FirstFault
  Finset RowCheck EntryPrices
open scoped Q4Field
noncomputable section

variable {W : Type} {b : Book} {w : W} {n d : ℕ}
abbrev Triple := E × E × E
abbrev Out (n : ℕ) := V E n × E

def script (d : ℕ) : ℕ → Script
  | 0 => []
  | n+1 => post Triple :: draw E d :: script d n

def run (d : ℕ) : (n : ℕ) → (W → Fn E n) → E → (W → E) →
    Flow W (Out n) (script d n)
  | 0, _, g, _ => .stop (0,g)
  | n+1, f, g, k => send fun m : Triple =>
    .gate (d=2 ∧ m.2.2=0 ∨ d=3) <|
    ask d (fun w => g+k w=total (f w))
      (fun w a => message (g+k w) m.1 m.2.1 m.2.2 a=total (fix (f w) a)) fun a =>
    liftOut (fun y : Out n => ((Fin.cons a y.1 : V E (n+1)),y.2))
      (run d n (fun w => fix (f w) a) (message g m.1 m.2.1 m.2.2 a) (fun w => a*k w))

/--
id: F6879
from: [I0819, F6512, F6514, F6873, F6874, F6875, F6877]
keywords: [deferred sumcheck, complete prefix, private starting scalar, public packet]

Each packet uses the preceding claim, one message and the
restricted operand. A private offset is multiplied into the
next test without entering a public gate or output.
-/
theorem deferred {f : W → Fn E n} {g : E} {k : W → E} {y : Out n}
    (r : Gives b w (run d n f g k) y) :
    Q4Rounds.Deferred b d (f w) g (k w) y.1 y.2 := by
  unfold Q4Rounds.Deferred
  induction n generalizing g k with
  | zero =>
    rw [run] at r
    change y=(0,g) at r
    subst y
    simp only [theta,Fin.prod_univ_zero,one_mul]
    exact .done ..
  | succ n ih =>
    rw [run] at r
    obtain ⟨⟨u,v,h⟩,a⟩ := sent r
    obtain ⟨t,p,z⟩ := asked a.2
    obtain ⟨x,l,rfl⟩ := Q4Program.output z
    have s := ih l
    obtain ⟨q,e⟩ := Q4Rounds.move (g:=g) (x:=x.1) (k w) u v h t
    change Q4Rounds.Run b d (f w) (g+k w) (Fin.cons t x.1) (x.2+theta (Fin.cons t x.1)*k w)
    rw [e]
    exact .more t u v h a.1 p (by rw [q]; exact s)

/--
id: F6880
from: [I0819, F6513, F6879]
keywords: [ordinary sumcheck, fixed zero, prefix question]

The zero-offset program supplies the ordinary path.
-/
theorem plain {f : W → Fn E n} {g : E} {y : Out n}
    (r : Gives b w (run d n f g (fun _ => 0)) y) :
    Q4Rounds.Run b d (f w) g y.1 y.2 := by
  simpa only [Q4Rounds.Deferred,add_zero,mul_zero] using deferred r

/--
id: F6881
from: [I0819, F6871, F6879]
keywords: [sumcheck length, total price, homogeneous packets]

There is one response per variable with the selected degree cap.
-/
theorem debit (n d : ℕ) : bill (script d n)=n*min d 232 := by
  induction n with
  | zero => simp [script,bill]
  | succ n ih =>
    rw [script,bill,bill,ih]
    change 0+(min d 232+n*min d 232)=_
    rw [zero_add, Nat.succ_mul,add_comm]

end
end Akita.Q4Ordinary
