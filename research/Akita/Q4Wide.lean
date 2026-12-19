import Akita.Q4Region

/-! I0805. The two 365-plane intervals use the same time
and lane. The two 2560-channel prices differ only by plane. -/
namespace Akita.Q4Wide
open Q4Field Q4WordPlane Q4Sheet Q4Packing Q4Bank Q4State Finset
open Q4Height (channel Five H)
open scoped Q4Field
noncomputable section

def tiles : Stage × Five ≃ Fin 365 := finProdFinEquiv
def index (p : ℕ) (u : Place) (i : H) := Q4Raw.site (p+block u i) u.2.val i.val
variable (r : Prices)
def profile (p : ℕ) (s : Stage) (i : H) :=
  k r true (Q4Raw.idx i.val)*plane r (p+(5*s.val+i.val/512))
def reads : Q4Pairing.Prices := ⟨t r true,profile r 3069,profile r 3434⟩

/--
id: F6477
from: [I0805, F6119, F6259, F6467]
keywords: [five tiles, logical direction address, independent channel, stage]

Channel and stage reindexing uses the same low lane in both
wide intervals as in a physical hidden-state read.
-/
theorem address (p : ℕ) (s : Stage) (i : Five) (a : Pos) (j : Lane) :
    (tiles (s,i)).val=5*s.val+i.val ∧
    Q4WordPlane.cell (p+(tiles (s,i)).val) a j=index p (s,a) (channel (i,j)) ∧
    (Q4Raw.idx (channel (i,j)).val : Lane)=j ∧ (channel (i,j)).val/512=i.val := by
  have e : (tiles (s,i)).val=5*s.val+i.val := Nat.add_comm _ _
  have f : (channel (i,j)).val=j.val+512*i.val := rfl
  have g : (Q4Raw.idx (channel (i,j)).val : Lane)=j := Fin.ext (by
    simp only [Q4Raw.idx,f]
    omega)
  have h : (channel (i,j)).val/512=i.val := by omega
  have u : Q4Raw.idx a.val=a := Fin.ext (Nat.mod_eq_of_lt a.isLt)
  refine ⟨e,?_,g,h⟩
  simp only [Q4WordPlane.cell,index,block,e,h,Q4Raw.site,u,g]

/--
id: F6478
from: [I0805, F6458, F6477]
keywords: [365 planes, prefix weights, virtual read, two equal low axes]

An entire high interval is a sum on the active row rectangle.
This includes every padded time and every hidden channel.
-/
theorem rectangle (z : Q4Words.Source) (p : ℕ) (h : 2048≤p) :
    price r z p 365=∑ u : Place, ∑ i, t r true u.2*
      (profile r p u.1 i*inc (z.word (index p u i))) := by
  rw [price,← Fin.sum_univ_eq_sum_range,← Equiv.sum_comp tiles]
  simp only [Fintype.sum_prod_type,row,readAt,Function.comp_apply]
  refine sum_congr rfl fun s _ => ?_
  rw [sum_comm]
  refine sum_congr rfl fun a _ => ?_
  rw [← Equiv.sum_comp channel,Fintype.sum_prod_type]
  refine sum_congr rfl fun i _ => sum_congr rfl fun j _ => ?_
  obtain ⟨e,d,l,b⟩ := address p s i a j
  rw [d,charge,show side (p+(tiles (s,i)).val)=true from decide_eq_true (by omega)]
  simp only [profile,l,b,e]
  ring

/--
id: F6479
from: [I0805, F6152, F6168, F6172, F6476, F6478]
keywords: [virtual directions, exact cancellation, unpaid fee, full charge]

The two whole intervals are precisely the debit restored by
the implicit prefix calculation. Only the raw virtual placement
is required, even when the high-bank inverse has not been checked.
-/
theorem unpaid {k : ℕ} (a : Candidate k) (d : Plan) (z : Q4Words.Source)
    (l : Q4Prior.Placed a d z) :
    Q4Region.direction r z=Q4Contraction.unpaid a d (reads r) := by
  rw [Q4Region.direction,rectangle r z 3069 (by decide),rectangle r z 3434 (by decide),
    ← sum_add_distrib,Q4Contraction.unpaid]
  refine sum_congr rfl fun u _ => ?_
  rw [← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  have b : z.word (index 3069 u i)=Q4Prior.value a d u i := (l u i).1
  have c : z.word (index 3434 u i)=Q4Prior.other a d u i := (l u i).2.1
  rw [b,c,← mul_add]
  rfl

end
end Akita.Q4Wide
