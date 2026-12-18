import Akita.Q4Choice

/-! I0792. Eliminate the two branches of a single direction row.
Use the same virtual coordinate in the range and moment checks. -/
namespace Akita.Q4Local
open Q4Field Q4Sheet Q4Choice Q4Direction Q4Digits SquaredRadius Finset
open RegisteredRow (Point)
open scoped Q4Field
noncomputable section

def bank : Mode → Prop
  | none => False
  | some r => 20<r.p.k

def Cell (u : Fields) (m : Mode) (X : Base) (h : ℤ) :=
  edit h ∧ ∃ l v C : ℤ, SharedDivisor.low B l ∧
    (¬bank m → C=l) ∧ (bank m → ∃ r, checked B 16 r ∧ C=l+B*r) ∧
    checked W (limit u m) v ∧ (v:Base)=virtual u m X h C

def improvement (X : Q4Raw.Channel → Base) (h : Row) (m : Mode) :=
  2*(∑ i, (jump m i:Base)*(X i-(prev m:Base)*h i))-(prev m:Base)*energy (jump m)
def Statistics (u : Fields) (m : Mode) (s : ℕ) (X : Q4Raw.Channel → Base) (h : Row) :=
  (energy h:Base)=claimN u m s ∧ C X h (D u m)=claimC u m s ∧
    improvement X h m=(postedJ m:Base)

variable {u : Fields} {m : Mode} {s : ℕ} {a : Short u}
variable {X : Q4Raw.Channel → Base} {h : Row}

/--
id: F6115
from: [I0792, F5844, F6114]
keywords: [wide digit, bank, virtual slot, fixed inverse, recovered scale]

The same field expression suffices for the ordinary and high-bank
interpretations, including the base point at c zero.
-/
theorem digit (t : Tests u m s a) {p : Point} (g : Scale u m p)
    (k : bank m ↔ 20<p.k) {x : Base} {y : ℤ} (v : Cell u m x y) :
    lane p x y := by
  obtain ⟨h,l,w,C,b,small,large,ch,e⟩ := v
  obtain ⟨d,q,be,al,lim⟩ := g
  have eq := residue t x y C
  rw [d,q,be,al,← e] at eq
  rw [lim] at ch
  refine ⟨h,l,w,b,?_⟩
  by_cases u : p.k≤20
  · rw [width,if_pos u] at ch
    rw [scale,if_pos u,coef,if_pos u,one_mul,small (fun q => (Nat.not_lt.mpr u) (k.mp q))] at eq
    exact Or.inl ⟨u,ch,by simpa only [Int.cast_sub,Int.cast_add,Int.cast_mul] using eq⟩
  obtain ⟨r,hr,rfl⟩ := large (k.mpr (by omega))
  rw [width,if_neg u] at ch
  rw [scale,if_neg u,Int.cast_one,one_mul,coef,if_neg u] at eq
  exact Or.inr ⟨by omega,r,hr,ch,by
    simpa only [Int.cast_sub,Int.cast_add,Int.cast_mul] using eq⟩

/--
id: F6116
from: [I0792, F5852, F5853, F6112, F6115]
keywords: [private row, two cuts, energy lift, hidden cross, predecessor step]

The five private congruences become exactly the two split cuts
and the shared slack equation. No division by an unchecked scale
enters the transfer.
-/
theorem hidden (t : Tests u none s a) (st : Statistics u none s X h)
    (c : ∀ i, Cell u none (X i) (h i)) : Valid s X h := by
  obtain ⟨p,g,reg,_,ca⟩ := regular t
  have d : u.d=p.d := by simpa only [D,out,add_zero] using g.1
  refine ⟨p,fun i => digit t g (by simp [bank,not_lt.mpr reg.2.1]) (c i),Or.inr ?_⟩
  refine ⟨reg,top a,bottom a,u.slack,u.v,u.w,a.slack.1,a.slack.2,a.v,a.w,
    ?_,?_,?_,?_,?_,?_,?_⟩
  · simpa only [Cut.top,top,e,one_mul,d] using t.high
  · simpa only [top,d] using t.low
  · simpa only [Cut.top,bottom,e,one_mul,ca] using t.high'
  · simpa only [bottom,e,ca] using t.low'
  · have u := st.1
    simp only [claimN,Q4Choice.size,e,postedN,one_mul,Int.cast_zero,add_zero,Int.cast_sub] at u
    rw [Int.cast_add,u,sub_add_cancel]
  · have v := st.2.1
    simpa only [D,out,add_zero,d,claimC,postedC,Int.cast_zero,Q4Choice.cross,e,one_mul,Q4Choice.size,
      upper,Cut.value,top] using v
  · have q : step u none=p.d-p.a := by rw [← d,← ca,cut]; ring
    simpa only [q,e,Q4Choice.size,one_mul,upper,lower,Cut.value,top,bottom] using t.both

/--
id: F6117
from: [I0792, F5851, F6113, F6115]
keywords: [public row, signed jumps, coarse grid, crossing, fallback]

The recovered jump statistic uses the posted predecessor, while
the recovered signed cross uses the selected denominator.
-/
theorem revealed {r : Reveal} (t : Tests u (some r) s a) (guard : Accepted s r)
    (st : Statistics u (some r) s X h)
    (c : ∀ i, Cell u (some r) (X i) (h i)) : Valid s X h := by
  obtain ⟨g,z,w⟩ := fallback t
  obtain ⟨j,p,b,f,v,u⟩ := guard
  obtain ⟨n,l,m⟩ := st
  rw [z] at n
  rw [g.1,w] at l
  exact ⟨_,fun i => digit t g Iff.rfl (c i),Or.inl
    ⟨r.jump,r.norm,r.cross,r.improve,j,p,b,f,v,n,l,m,u⟩⟩

/--
id: F6118
from: [I0792, F6116, F6117, F6027]
keywords: [common direction, all rows, tested scale, arithmetic interface]

The public row mask is fixed. Every represented position has
one of the two valid forms used in the shared semantic result.
-/
theorem valid (t : Tests u m s a) (guard : allowed s m) (st : Statistics u m s X h)
    (c : ∀ i, Cell u m (X i) (h i)) : Valid s X h := by
  cases m
  · exact hidden t st c
  · exact revealed t guard st c

end
end Akita.Q4Local
