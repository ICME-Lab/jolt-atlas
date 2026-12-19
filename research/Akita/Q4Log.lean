import Akita.Q4Return

/-! I0793. The typed packets end in explicit reports, without
any assumption that their last field element is genuine. -/
namespace Akita.Q4Log
open Q4Tape Q4Sweep Q4Fraction Q4Tags Suffix RowCheck EntryPrices
open Q4Path (Forest grow single)
open Q4Siblings (Sides Mixed)
open Q4Branches (values)
open TreeEndpoints (proj)
noncomputable section

structure End (Ω : Type*) (I F : Type) (m : ℕ) where
  index : Row m → I
  x : Ω → V F m
  line : Ω → F

variable {F I : Type} [Field F] {Ω Ω' : Type*} {m n k : ℕ}
def End.pull (f : End Ω I F m) (g : Ω' → Ω) : End Ω' I F m :=
  ⟨f.index,f.x ∘ g,f.line ∘ g⟩
def diff (f : End Ω I F m) (e : Ω → I → F) (w : Ω) :=
  f.line w-project (e w ∘ f.index) (f.x w)
def mix (f : End Ω I F m) (z : Ω → F) (e : Ω → I → F × F) (w : Ω) :=
  project (shifted (e w ∘ f.index) (z w)) (f.x w)-f.line w

variable (P : Ω → Prop) (e : Ω → I → F)
inductive Trace : (k n : ℕ) → Forest I (n+1) → (Ω → V F n) → (Ω → Sides F) → {m : ℕ} → End Ω I F m → Prop
  | bottom {n : ℕ} (p : Row (n+1) → I) (s : Ω → V F n) (u : Ω → Sides F)
      (c : Draw Ω F) (oe : Fixed c e) (os : Fixed c s) (ou : Fixed c u) :
      Trace 0 n (single p) s u
        ⟨p,fun w => Fin.cons (c.get w) (s w),fun w => Mixed (c.get w) (u w)⟩
  | up {n k m : ℕ} {f : End Ω I F m} (a : Forest I (n+2)) (s : Ω → V F n) (u v : Ω → Sides F)
      (x : Ω → V F (n+1)) (l h : Ω → F)
      (wire : Wire (fun w => Q4Siblings.operand (Q4Path.reduce (e w) a)) s
        (fun w => u w false) (fun w => u w true) x l h)
      (checked : ∀ w, P w → l w=h w*(v w false*v w true))
      (tail : Trace k (n+1) a x v f) : Trace (k+1) n (grow a) s u f

variable (q : Ω → I → F × F)
inductive Fractions : (k n : ℕ) → Forest I (n+1) → (Ω → V F n) → (Ω → Twins F) → {m : ℕ} → End Ω I F m → (Ω → F) → Prop
  | endLayer {n : ℕ} (p : Row (n+2) → I) (s : Ω → V F n)
      (u : Ω → Twins F) (k v : Ω → Sides F) (x : Ω → V F (n+1)) (l h : Ω → F)
      (t c : Draw Ω F) (oe : Fixed t q) (os : Fixed t s) (ou : Fixed t u) (ok : Fixed t k)
      (sealed : Fixed c q) (ot : Fixed c t.get) (ox : Fixed c x) (ov : Fixed c v)
      (wire : Wire (fun w => Q4Siblings.operand (shifted (q w ∘ p) (t.get w))) s
        (fun w => form (u w false).swap (k w false) (t.get w))
        (fun w => form (u w true).swap (k w true) (t.get w)) x l h)
      (checked : ∀ w, P w → l w=h w*(v w false*v w true)) :
      Fractions 0 n (grow (single p)) s u
        ⟨p,fun w => Fin.cons (c.get w) (x w),fun w => Mixed (c.get w) (v w)⟩ t.get
  | up {n k m : ℕ} {f : End Ω I F m} {z : Ω → F} (a : Forest I (n+2)) (s : Ω → V F n) (u v : Ω → Twins F)
      (x : Ω → V F (n+1)) (l h : Ω → F)
      (c : Draw Ω F) (oe : Fixed c q) (os : Fixed c s) (ou : Fixed c u)
      (wire : Wire (fun w => operand (values (q w) a) (c.get w)) s
        (fun w => proj (c.get w) (u w false)) (fun w => proj (c.get w) (u w true)) x l h)
      (checked : ∀ w, P w → l w=h w*proj (c.get w) (merge (v w)))
      (tail : Fractions k (n+1) a x v f z) : Fractions (k+1) n (grow a) s u f z

variable {P e q} {a : Forest I (n+1)} {s : Ω → V F n} {f : End Ω I F m}
  {B : Ω → Prop}

/--
id: F6184
from: [I0793, F5988, F5992, E05604]
keywords: [range leaf, line, explicit last draw, conditioned event]

A successful tagged equality on a subset now discharges exactly
the bottom obligation. The earlier history can be tested on P.
-/
theorem path {u : Ω → Sides F} (h : Trace P e k n a s u f)
    (ok : ∀ w, B w → P w ∧ diff f e w=0) : Q4Path.Path B e k n a s u := by
  induction h with
  | bottom p s u c oe os ou =>
    exact .bottom p s u c oe os ou (fun w b => sub_eq_zero.mp (ok w b).2)
  | up a s u v x l h wire checked tail ih =>
    exact .up a s u v x l h wire (fun w t => checked w (ok w t).1) (ih ok)

/--
id: F6185
from: [I0793, F5995, F5996, E05604]
keywords: [late fraction, shifted scalar, denominator, numerator, reported line]

The occurrence difference is projected minus reported, because
the field term added by the reader is the pole minus its line.
-/
theorem walk {u : Ω → Twins F} {z : Ω → F} (h : Fractions P q k n a s u f z)
    (ok : ∀ w, B w → P w ∧ mix f z q w=0) : Q4Branches.Walk B q k n a s u := by
  induction h with
  | endLayer p s u k v x l h t c oe os ou ok' sealed ot ox ov wire checked =>
    exact .endLayer p s u k v x l h t c oe os ou ok' sealed ot ox ov wire
      (fun w b => checked w (ok w b).1) (fun w b => (sub_eq_zero.mp (ok w b).2).symm)
  | up a s u v x l h c oe os ou wire checked tail ih =>
    exact .up a s u v x l h c oe os ou wire
      (fun w b => checked w (ok w b).1) (ih ok)

end
end Akita.Q4Log
