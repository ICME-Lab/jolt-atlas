import Akita.Q4Ordinary

/-! I0819. Weighted tree layers. The first packet is a single
curvature. The remaining packets have two coordinates each. -/
namespace Akita.Q4LayerFlow
open Q4Program Q4Field Q4Question Q4Cube Q4Trees WeightedDevice TreeEndpoints
  Q4Siblings RowCheck EntryPrices Suffix
open scoped Q4Field
noncomputable section
variable {W : Type} {b : Book} {w : W} {n : ℕ}

structure Out (n : ℕ) where
  x : V E n
  l : E
  h : E
def prepend (r : E) (v : Out n) : Out (n+1) := ⟨Fin.cons r v.x,v.l,v.h⟩
def rest : ℕ → Script
  | 0 => []
  | n+1 => post (E × E) :: draw E 2 :: rest n
def script (n : ℕ) := post E :: draw E 2 :: rest n

def sweep : (n : ℕ) → (W → Fn E n) → V E n → E → E → Flow W (Out n) (rest n)
  | 0, _, _, a, d => .stop ⟨0,a,d⟩
  | n+1, f, s, a, d => send fun u : E × E =>
    ask 2 (fun w => a=d*weighted s (f w))
      (fun w r => top (s 0) a d u.1 u.2 r=step (s 0)*d*weighted (Fin.tail s) (fix (f w) r))
      fun r => liftOut (prepend r) <|
        sweep n (fun w => fix (f w) r) (Fin.tail s)
          (top (s 0) a d u.1 u.2 r) (step (s 0)*d)

def layer (f : W → Fn E (n+1)) (s : V E n) (u : Sides E) :
    Flow W (Out (n+1)) (script n) :=
  send fun z : E =>
    ask 2 (fun w => u=halves (f w) s)
      (fun w i => quad i (u false) (u true) z=weighted s (fix (f w) i)) fun r =>
    liftOut (prepend r)
      (sweep n (fun w => fix (f w) r) s (quad r (u false) (u true) z) 1)

/--
id: F6882
from: [I0819, F6517, F6873, F6874, F6875, F6877]
keywords: [homogeneous sweep, preceding seed, curvature, chronological induction]

Every step uses the inherited coordinate, both old scalars
and the present two reports before the new scalar is drawn.
-/
theorem walked {f : W → Fn E n} {s : V E n} {a d : E} {y : Out n}
    (r : Gives b w (sweep n f s a d) y) :
    Q4Weighted.Sweep b (f w) s a d y.x y.l y.h := by
  induction n generalizing a d with
  | zero =>
    rw [sweep] at r
    change y=⟨0,a,d⟩ at r
    subst y
    exact .done ..
  | succ n ih =>
    rw [sweep] at r
    obtain ⟨⟨u,z⟩,p⟩ := sent r
    obtain ⟨t,seen,q⟩ := asked p
    obtain ⟨x,h,rfl⟩ := output q
    have tag : Seen b 2 (a=d*weighted (Fin.cons (s 0) (Fin.tail s)) (f w))
        (fun v => top (s 0) a d u z v=step (s 0)*d*weighted (Fin.tail s) (fix (f w) v)) t := by
      rw [Fin.cons_self_tail]
      exact seen
    have k := Q4Weighted.Sweep.next u z t tag (ih h)
    rw [Fin.cons_self_tail] at k
    exact k

/--
id: F6883
from: [I0819, F6518, F6873, F6874, F6875, F6882]
keywords: [nondividing layer, first packet, true halves, weighted tail]

The entire layer produces the required trajectory before the
next two children become available.
-/
theorem ran {f : W → Fn E (n+1)} {s : V E n} {u : Sides E} {y : Out (n+1)}
    (r : Gives b w (layer f s u) y) :
    Q4Weighted.Layer b (f w) s u y.x y.l y.h := by
  obtain ⟨z,p⟩ := sent r
  obtain ⟨t,seen,q⟩ := asked p
  obtain ⟨x,h,rfl⟩ := output q
  have wire := walked h
  exact ⟨t,z,x.x,rfl,seen,wire⟩

/--
id: F6884
from: [I0819, F6871, F6883]
keywords: [weighted round count, one field element, quadratic packet]

The inherited-pair step and the tail together use two units
per coordinate.
-/
theorem debit (n : ℕ) : bill (script n)=2*(n+1) := by
  have e : bill (rest n)=2*n := by
    induction n with
    | zero => simp [rest,bill]
    | succ n ih =>
      rw [rest,bill,bill,ih]
      change 0+(2+2*n)=_
      omega
  rw [script,bill,bill,e]
  change 0+(2+2*n)=_
  omega

end
end Akita.Q4LayerFlow
