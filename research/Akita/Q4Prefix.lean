import Akita.Q4Even

/-! I0789. Decompose a modular state read into the embedding,
attention output and feed-forward update using the reader's suffixes. -/
namespace Akita.Q4Prefix
open Q4Field Q4Raw Q4Packing Q4State Q4Request Q4Semantics Finset
open scoped Q4Field
noncomputable section

section
variable {F : Type} [CommSemiring F]

def suffix (w : ℕ → F) (n i : ℕ) := ∑ s ∈ range (n+1), if i≤s then w s else 0

/--
id: F6028
from: [I0789, F6020]
keywords: [prefix state, inclusive suffix weight, transpose, increments]

Each increment is read from the next stage onward. The embedding
occurs even at stage zero.
-/
theorem transpose (n : ℕ) (w d : ℕ → F) (b : F) :
    (∑ s ∈ range (n+1), w s*(b+∑ j ∈ range s, d j))=
      suffix w n 0*b + ∑ j ∈ range n, suffix w n (j+1)*d j := by
  simp only [mul_add,sum_add_distrib,suffix,Nat.zero_le,if_true,sum_mul]
  congr 1
  rw [sum_comm (s:=range n)]
  apply sum_congr rfl
  intro s hs
  have len : s≤n := by simpa using hs
  rw [mul_sum]
  symm
  calc
    _ = ∑ j ∈ (range n).filter (· < s), w s*d j := by
      rw [sum_filter]
      apply sum_congr rfl
      intro j _
      rw [ite_mul,zero_mul]
      rfl
    _ = _ := by
      have q : (range n).filter (· < s)=range s := by
        ext i
        simp only [mem_filter,mem_range]
        omega
      rw [q]

/--
id: F6029
from: [I0789, F6020]
keywords: [pairing, attention, feed-forward, layer, alternating sum]

Pair the 72 alternating stages with no power-of-two widening.
-/
theorem pairs (d : ℕ → F) (n : ℕ) :
    (∑ j ∈ range (2*n), d j)=∑ l : Fin n, (d (2*l.val)+d (2*l.val+1)) := by
  rw [Fin.sum_univ_eq_sum_range (fun i => d (2*i)+d (2*i+1))]
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Nat.mul_succ,sum_range_succ _ (2*n+1),sum_range_succ _ (2*n),ih,
      sum_range_succ,add_assoc]

end

structure Probe where
  time : Pos → E
  coord : Channel → E
  level : ℕ → E

variable {k : ℕ} (a : Candidate k) (p : Probe)
def weight (s : ℕ) (t : Pos) (i : Channel) :=
  p.time t*p.coord i*suffix p.level 72 s
def projected :=
  ∑ t : Pos, ∑ i : Channel, p.time t*p.coord i*
    ∑ s ∈ range 73, p.level s * inc (state a s t.val i)
def input := ∑ t : Pos, ∑ i : Channel,
  weight p 0 t i * inc (start a.m.model (tape a.r t.val) i)
def att (l : Layer) (t : Pos) :=
  ∑ i, weight p (2*l.val+1) t i * inc (attention a l t.val i)
def feed (l : Layer) (t : Pos) :=
  ∑ i, weight p (2*l.val+2) t i * inc (ffn a l t.val i)

/--
id: F6030
from: [I0789, F6020, F6028, F6029]
keywords: [implicit states, 36 layers, exact weight, causal tape, gate suffix]

Both suffix indices match the implementation even at the final
layer, where the feed-forward update has exactly one remaining read.
-/
theorem one (t : Pos) (i : Channel) :
    (p.time t*p.coord i*∑ s ∈ range 73, p.level s*inc (state a s t.val i))=
      weight p 0 t i*inc (start a.m.model (tape a.r t.val) i)+
      ∑ l : Layer, (weight p (2*l.val+1) t i*inc (attention a l t.val i)+
        weight p (2*l.val+2) t i*inc (ffn a l t.val i)) := by
  simp only [Q4State.state,map_add,map_sum]
  rw [transpose 72 p.level (fun j => inc (delta a j t.val i)),
    show 72=2*36 from rfl,pairs _ 36,mul_add,mul_sum]
  unfold weight
  rw [← mul_assoc (p.time t*p.coord i) (suffix p.level 72 0)]
  rw [add_right_inj]
  apply sum_congr rfl
  intro l _
  have even : layer (2*l.val)=l := by unfold layer; ext; dsimp; omega
  have odd : layer (2*l.val+1)=l := by unfold layer; ext; dsimp; omega
  rw [mul_add,delta,delta,if_pos (by omega),if_neg (by omega),even,odd]
  simp only [mul_assoc,show 2*36=72 from rfl]

/--
id: F6031
from: [I0789, F6028]
keywords: [sum, interchange, channel, prefix]

Reorder the three axes without unfolding any of their large index sets.
-/
theorem arrange {I J K M : Type} [Fintype I] [Fintype J] [Fintype K] [AddCommMonoid M]
    (b : I → J → M) (x y : K → I → J → M) :
    (∑ t, ∑ i, (b t i+∑ l, (x l t i+y l t i)))=
    (∑ t, ∑ i, b t i)+∑ l, ∑ t, ((∑ i, x l t i)+(∑ i, y l t i)) := by
  have r (g : K → I → J → M) : (∑ t, ∑ i, ∑ l, g l t i)=∑ l, ∑ t, ∑ i, g l t i := by
    rw [sum_comm (f:=fun l t => ∑ i, g l t i)]
    exact sum_congr rfl fun _ _ => sum_comm
  simp only [sum_add_distrib,r x,r y]

/--
id: F6032
from: [I0789, F6030, F6031]
keywords: [modular state, transposed embedding, residual stream, channel projection]

No state commitment is needed in this equality. Its inputs are
already determined by the one common candidate and scalar probe.
-/
theorem expand :
    projected a p=input a p+∑ l, ∑ t, (att a p l t+feed a p l t) := by
  unfold projected
  simp only [one]
  exact arrange (fun t i => weight p 0 t i*inc (start a.m.model (tape a.r t.val) i))
    (fun l t i => weight p (2*l.val+1) t i*inc (attention a l t.val i))
    (fun l t i => weight p (2*l.val+2) t i*inc (ffn a l t.val i))

end
end Akita.Q4Prefix
