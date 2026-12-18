import Akita.Q4Direction
import Akita.SharedHigh

/-! I0782. The registered Q8 activation has two exact exterior rules.
The dictionary may repeat keys and may omit unneeded tail values. -/
namespace Akita.Q4Gate
open Finset Q4Digits Q4Direction SquaredRadius
open Exterior (word pair)
open SharedHigh (rightKey scale)
abbrev J := Fin 9728
abbrev Limit : ℤ := 8932348962852928754

structure Table where
  label : ℤ → ℤ
  left : ∀ x, x< -3829760 → label x=0
  right : ∀ x, 4194304<x → label x=(x+512)/1024
  center : ∀ x, -3829760≤x → x≤4194304 → |label x|≤(|x|+512)/1024

def Entry (r : Table) (k v : ℤ) :=
  (-3829760≤k ∧ k<4198400 ∧ v=r.label k) ∨
  (∃ l h, word l ∧ word h ∧ k= -3829761-pair l h ∧ v=0) ∨
  (∃ l h e z, word l ∧ word h ∧ word e ∧ word z ∧
    ((1023-e:ℤ):Z)=(z:Z) ∧ k=rightKey l h e ∧ v=scale l h)

def Covered (r : Table) (x y : Z) :=
  ∃ k v, Entry r k v ∧ (k:Z)=x ∧ (v:Z)=y

/--
id: F5856
from: [I0782, O0417, F4426]
keywords: [registered SiLU, envelope, exterior, Q8]

Only the finite central interval needs a table-dependent
inequality in addition to the two exterior formulas.
-/
theorem budget (r : Table) (x : ℤ) : |r.label x|≤(|x|+512)/1024 := by
  by_cases lo : x< -3829760
  · rw [r.left _ lo,abs_zero,abs_of_neg (show x<0 by omega)]
    omega
  by_cases hi : 4194304<x
  · rw [r.right _ hi,abs_of_nonneg (show 0≤x by omega),
      abs_of_nonneg (show 0≤(x+512)/1024 by omega)]
  exact r.center x (by omega) (by omega)

/--
id: F5857
from: [I0782, E05520, F4476, F4478]
keywords: [gate dictionary, overlapping keys, alias, label uniqueness, ten-bit remainder]

The overlapping 512 integer keys have the same label in either
representation. The proof also covers arbitrary unused extensions.
-/
theorem entry (r : Table) (k v : ℤ) (e : Entry r k v) :
    |k|<2^46 ∧ v=r.label k := by
  rcases e with ⟨a,b,c⟩|⟨l,h,a,b,c,d⟩|⟨l,h,t,z,a,b,c,d,u,f,g⟩
  · exact ⟨by rw [abs_lt]; omega,c⟩
  · unfold word at a b
    unfold pair at c
    exact ⟨by rw [abs_lt]; omega,d.trans (r.left _ (by omega)).symm⟩
  · have eq := (SharedHigh.ten t z c d u).1
    rw [eq] at d
    have s := SharedHigh.right l h t ⟨a,b,c,d⟩
    subst k
    rw [r.right _ (by omega),s.2.2]
    exact ⟨by rw [abs_lt]; omega,g⟩

/--
id: F5858
from: [I0782, F0058, F5857]
keywords: [gate input, modular key, covered support, exact label]

A covered base-field address identifies the exact integer output.
No uniqueness of the dictionary slot or of its multiplicity is used.
-/
theorem recover (r : Table) (x : ℤ) (y : Z) (b : |x|<2^30)
    (e : Covered r x y) : y=(r.label x:Z) := by
  obtain ⟨k,v,t,i,j⟩ := e
  obtain ⟨u,h⟩ := entry _ _ _ t
  have := Parity.no_wrap (M:=2^46) u.le (by omega) (by decide) i
  rw [← j,h,this]

structure Weights where
  gate : J → Row
  up : J → Row
  down : Fin 2560 → J → ℤ
  a : J → ℤ
  b : J → ℤ
  ga : ∀ j, 0≤a j ∧ a j≤140197165 ∧ 168428799*energy (gate j)<(a j+1)^2
  ub : ∀ j, 0≤b j ∧ b j≤685282967 ∧ 168428799*energy (up j)<(b j+1)^2
  cost : ∀ i, (∑ j, |down i j| *(b j*((a j+512)/1024)))≤Limit

def update (r : Table) (m : Weights) (h : Row) : Row :=
  fun i => ∑ j, m.down i j*(dot h (m.up j)*r.label (dot h (m.gate j)))

def Reads (r : Table) (m : Weights) (h : Row) (z : Fin 2560 → Z) :=
  ∃ v : J → Z, (∀ j, Covered r (dot h (m.gate j)) (v j)) ∧
    ∀ i, z i=∑ j, (m.down i j:Z)*((dot h (m.up j):Z)*v j)

/--
id: F5859
from: [I0782, O0417, F4425, F4426, F5856, F5858]
keywords: [FFN, signed Up correction, SwiGLU, Down, update lift, static model]

Recover the entire Down increment modulo P and bound its absolute
integer value independently. The weights include any Up corrections.
-/
theorem read (r : Table) (m : Weights) (h : Row) (z : Fin 2560 → Z)
    (s : energy h≤168428799) (e : Reads r m h z) :
    (∀ i, z i=(update r m h i:Z)) ∧ (∀ i, |update r m h i|≤Limit) := by
  have a (j : J) := FinePrefix.projection h (m.gate j) _ _ s (m.ga j).2.2 (m.ga j).1
  have b (j : J) := FinePrefix.projection h (m.up j) _ _ s (m.ub j).2.2 (m.ub j).1
  obtain ⟨v,c,d⟩ := e
  have key (j : J) := recover r _ _ ((a j).trans_lt ((m.ga j).2.1.trans_lt
    (by decide : (140197165:ℤ)<2^30))) (c j)
  constructor
  · intro i
    simp only [d,update,Int.cast_sum,Int.cast_mul,key]
  · intro i
    exact (FinePrefix.down univ (fun j => dot h (m.gate j)) (fun j => dot h (m.up j))
      (m.down i) (fun j => r.label (dot h (m.gate j))) m.a m.b
      (fun j _ => a j) (fun j _ => b j) (fun _ _ => budget r _)).trans (m.cost i)

/--
id: F5860
from: [I0782, F5855, F5859]
keywords: [FFN, implicit state, updated direction, integer simulation, Down]

This is the odd-stage transition using one weighted dictionary
and matrix relation. Neither Up nor the full Down sum needs its
own pointwise integer range certificate in the proof.
-/
theorem transition (r : Table) (m : Weights) (l : ℕ)
    (x h next : Row) (Z0 Z1 z : Fin 2560 → Z) (a : Signed Z0 x)
    (s : energy h≤cap (2*l+1)) (e : Reads r m h z)
    (f : ∀ i, Z1 i=Z0 i+z i) (v : Valid (2*l+2) Z1 next) :
    Signed Z1 (x+update r m h) ∧ direction (2*l+2) (x+update r m h)=next ∧
    energy next≤cap (2*l+2) ∧ ∃ p, First (x+update r m h) (2*l+2) p := by
  rw [show cap (2*l+1)=168428799 by unfold cap; rw [if_neg (by omega)]] at s
  obtain ⟨b,c⟩ := read r m h z s e
  exact advance _ _ _ _ _ _ v (fun i => (a i).1) c (by decide)
    (fun i => by rw [f,b,Int.cast_add,(a i).2])

end Akita.Q4Gate
