import Akita.OutwardPair

/-! I0712. Keep an arbitrary set of entries without enlarging the
diagonal interval carried by three ordinary words. -/
namespace Akita.RetainRow
open Finset RatioDirection RatioBracket KeepPrice OutwardPair
open CeilingEnergy CeilingPacket TernaryCell TernaryRow JointWindow
open RadiusCrossing (rn)
open SharedDivisor (low)

def price (x h : Row) (d : ℤ) (s : Finset (Fin 1024)) :=
  ∑ i ∈ s, cost (x i) (d-1) (code x (d-1) 1 i) (h i)

def allow (x h : Row) (d : ℤ) (s : Finset (Fin 1024)) :=
  code x d 1=h ∧ score x h 8192 d≤0 ∧ price x h d s<score x (code x (d-1) 1) 8192 (d-1)

/--
id: F5302
from: [I0712, F5277, E05086]
keywords: [subset price, admissibility, predecessor support, integer direction]

No assumption on the shape of the predecessor enters the price criterion.
-/
theorem criterion (x h : Row) (d : ℤ) (hd : 1<d) (s : Finset (Fin 1024)) :
    allow x h d s ↔ ∃ z, test x h z 8192 (d-1) d ∧ ∀ i ∈ s, z i=h i := by
  have a := keep x h (code x (d-1) 1) 8192 (d-1) (by omega) rfl s
  unfold allow price
  rw [← a]
  constructor
  · rintro ⟨cur,up,z,pos,b⟩
    exact ⟨z,⟨cur,up,pos⟩,b⟩
  · rintro ⟨z,⟨cur,up,pos⟩,b⟩
    exact ⟨cur,up,z,pos,b⟩

/--
id: F5303
from: [I0705, I0708, I0712, F5113, F5128, F5137, F5164, E05086]
keywords: [prior nearest, canonical slack, full range, no certificate]

Recover the loose slack bounds directly from the two nearest directions.
-/
theorem loose (x h k : Row) (d t : ℤ) (hd : admissible t d)
    (pass : test x h k 8192 (d-1) d) (best : code x (d-1) 1=k) :
    low W (-score x h 8192 d) ∧ low W (score x k 8192 (d-1)-1) := by
  have lo := hd.2.2.1
  have pos : 0<d := by omega
  obtain ⟨c,r,_,_,ok⟩ := LongerInterval.ternary.1 d lo hd.2.2.2.1
  have small := bounded x h 8192 d (by decide) pos pass.1 pass.2.1
  have each (i : Fin 1024) :
      ∃ s u, cell (x i) s u d c r ∧ now s=h i ∧ prev s=k i := by
    rw [← pass.1,← best]
    have b := small i
    rw [← pass.1] at b
    simp only [code,one_mul] at b ⊢
    exact witness _ _ _ _ _ _ (by omega) (by omega) b (by decide) (by omega) ok
  choose s u how using each
  have n : current s=h := funext fun i => (how i).2.1
  have p : prior s=k := funext fun i => (how i).2.2
  have a : accepts x s u 8192 (d-1) d c r :=
    ⟨fun i => (how i).1,by rw [n,p]; exact pass.2⟩
  simpa only [front,back,n,p] using slacks x s u d c r pos ok a

/--
id: F5304
from: [I0706, I0708, I0712, F5154, F5183, F5303, E05086]
keywords: [noncanonical prior, score interpolation, diagonal window]

Any positive prior score between the unchanged and optimal scores
preserves the joint window. The new prior need not be a nearest vector.
-/
theorem between (x h k z : Row) (d t : ℤ) (hd : admissible t d)
    (pass : test x h z 8192 (d-1) d) (best : code x (d-1) 1=k)
    (b : score x h 8192 (d-1)≤score x z 8192 (d-1))
    (c : score x z 8192 (d-1)≤score x k 8192 (d-1)) :
    region (-score x h 8192 d) (score x z 8192 (d-1)-1) := by
  have pos := pass.2.2
  obtain ⟨v,w⟩ := loose x h k d t hd ⟨pass.1,pass.2.1,pos.trans_le c⟩ best
  have a := (canonical _ _ _ _ _ hd pass.1 best v w).2.2.2
  have e := (CeilingEnergy.window _ _ _ _ _ hd pass.1 v rfl).1
  have del : score x h 8192 (d-1)-score x h 8192 d=8192^2+RatioDirection.norm h := by
    unfold score den
    ring
  have tmax := hd.2.1
  unfold charge allowance at e
  exact ⟨v.1,by omega,by omega,by omega⟩

/--
id: F5305
from: [I0708, I0712, F5301, F5304, E05086, E05094]
keywords: [legal pair, admissible price, unchanged coordinates, joint window]

The optimal retention witness can be realized with legal binary changes
while meeting the exact same three-word interval as the nearest pair.
-/
theorem attain (x h : Row) (d t : ℤ) (hd : admissible t d)
    (s : Finset (Fin 1024)) (ok : allow x h d s) :
    ∃ z, (∀ i ∈ s, z i=h i) ∧ (∀ i, legal 8192 (h i) (z i)) ∧
      test x h z 8192 (d-1) d ∧ region (-score x h 8192 d) (score x z 8192 (d-1)-1) ∧
      score x z 8192 (d-1)=score x (code x (d-1) 1) 8192 (d-1)-price x h d s := by
  have lo := hd.2.2.1
  have eq : d-1+1=d := by omega
  obtain ⟨z,f,g,p,b,c⟩ := trim x h (code x (d-1) 1) 8192 (d-1) (by decide) (by omega)
    (by rw [eq]; exact ok.1) (by rw [eq]; exact ok.2.1) rfl s
  change _=price x h d s at p
  have a := ok.2.2
  have pass : test x h z 8192 (d-1) d := ⟨ok.1,ok.2.1,by omega⟩
  exact ⟨z,f,g,pass,between _ _ _ _ _ _ hd pass rfl b c,by omega⟩

/--
id: F5306
from: [I0705, I0712, F5135, F5136, F5300, E05086]
keywords: [ordinary address, predecessor embedding, legal pair]

Any legal pair with a rounded current direction has ordinary cell witnesses.
-/
theorem embed (x h z : Row) (d c r : ℤ) (hd : 0<d) (ok : plan d c r)
    (n : code x d 1=h) (g : ∀ i, legal 8192 (h i) (z i)) :
    ∃ b u, cells x b u d c r ∧ current b=h ∧ prior b=z := by
  have each (i : Fin 1024) :
      ∃ b u, cell (x i) b u d c r ∧ now b=h i ∧ prev b=z i := by
    have a := g i
    unfold legal at a
    obtain ⟨w,m,k⟩ := TernaryCell.pair (h i) (z i) (by omega) (by rw [abs_le]; omega)
    have e : rn (x i) d=h i := by simpa only [code,one_mul] using congrFun n i
    obtain ⟨u,v,l⟩ := (rounding _ _ _ _ _ hd ok).mp e
    exact ⟨_,u,⟨w,v,by rw [m]; exact l⟩,m,k⟩
  choose b u how using each
  exact ⟨b,u,fun i => (how i).1,funext fun i => (how i).2.1,
    funext fun i => (how i).2.2⟩

end Akita.RetainRow
