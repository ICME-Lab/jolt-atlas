import Akita.Q4Complement

/-! I0805. The region paid inside ranges.rs. Other readers
may use the same signed cells under different coefficients. -/
namespace Akita.Q4Region
open Q4Field Q4WordPlane Q4Raw Q4Direct Q4Linear Q4Low Q4Grid Finset
open Q4WordBook (partition)
open scoped Q4Field
noncomputable section

variable (r : Prices) (x : Raw) (z : Q4Words.Source)
def debit := price r z 0 1522+price r z 1882 64+price r z 2014 14
def offset := cost (tile r 0 1522)+cost (tile r 1882 64)+cost (tile r 2014 14)+
  Q4Complement.cost r
def file := Q4Grid.grid (tile r 0 1522)+Q4Grid.grid (tile r 1882 64)+Q4Grid.grid (tile r 2014 14)+
  rank (Q4Complement.correction r)

/--
id: F6474
from: [I0805, F6463, F6466, F6469, F6473]
keywords: [direct grid call, raw trace, gate complement, price, bias]

All 1600 direct planes are represented by the three contiguous
grid runs and one rank, including the virtual change at EXT.
-/
theorem paid (a : Linked x z) :
    debit r z=offset r+pay (source x) (file r) := by
  have g : price r z 1882 64=total r x 1882 64+Q4Complement.debit r x := by
    rw [price,total,show 64=63+1 by decide,sum_range_succ _ 63,sum_range_succ _ 63]
    have b := run r a 1882 63 (by intro j hj i; unfold Direct; omega)
    simp only [price,total] at b
    rw [b,show 1882+63=1945 by decide,Q4Complement.whole r x a,add_assoc]
  have l := run r a 0 1522 (by intro j hj i; exact .inl (by omega))
  have h := run r a 2014 14 (by intro j hj i; unfold Direct; omega)
  rw [debit,l,g,h,← Q4Direct.grid,← Q4Direct.grid,← Q4Direct.grid,file,offset,
    Q4Linear.append,Q4Linear.append,Q4Linear.append,Q4Complement.debit]
  ring

def spare := ∀ p, (1946≤p ∧ p<2014) ∨ (2028≤p ∧ p<2048) ∨ (2859≤p ∧ p<3069) →
  ∀ i j, z.word (Q4WordPlane.cell p i j)=0

/--
id: F6475
from: [I0805, F6458, F6474]
keywords: [unused slots, 298 planes, logical range table, signed cells, padding]

The count interval of 68 planes, 20 other reserved planes and
the unused 210 planes after the bank have no logical debit
under this placement. No vanishing physical cell is needed.
-/
theorem holes (h : spare z) :
    price r z 1946 68=0 ∧ price r z 2028 20=0 ∧ price r z 2859 210=0 := by
  have vanish (p n : ℕ) (a : ∀ j<n, ∀ i l, z.word (Q4WordPlane.cell (p+j) i l)=0) :
      price r z p n=0 := by
    apply sum_eq_zero
    intro j hj
    simp only [row,readAt,Function.comp_apply,a j (mem_range.mp hj),map_zero,mul_zero,
      sum_const_zero]
  exact ⟨vanish _ _ fun j hj => h _ (by omega),vanish _ _ fun j hj => h _ (by omega),
    vanish _ _ fun j hj => h _ (by omega)⟩

def heads := price r z 1522 360+price r z 2480 360+price r z 2840 9
def rem := price r z 2048 432
def bank := price r z 2849 10
def direction := price r z 3069 365+price r z 3434 365
def output := price r z 3799 297

/--
id: F6476
from: [I0805, F6463, F6474, F6475]
keywords: [4096 planes, disjoint regions, direction, attention head, output, bank]

Partition at each change of producer, retaining the full allocated
bank and readout. Their internal holes still belong to those prices.
-/
theorem split (h : spare z) :
    price r z 0 4096=debit r z+heads r z+rem r z+bank r z+direction r z+output r z := by
  obtain ⟨a,b,c⟩ := holes r z h
  rw [Q4WordBook.partition r z 0 1522 2574,Q4WordBook.partition r z 1522 360 2214,
    Q4WordBook.partition r z 1882 64 2150,Q4WordBook.partition r z 1946 68 2082,
    Q4WordBook.partition r z 2014 14 2068,Q4WordBook.partition r z 2028 20 2048,
    Q4WordBook.partition r z 2048 432 1616,Q4WordBook.partition r z 2480 360 1256,
    Q4WordBook.partition r z 2840 9 1247,Q4WordBook.partition r z 2849 10 1237,
    Q4WordBook.partition r z 2859 210 1027,Q4WordBook.partition r z 3069 365 662,
    Q4WordBook.partition r z 3434 365 297,a,b,c,debit,heads,rem,bank,direction,output]
  norm_num only [Nat.reduceAdd]
  ring

end
end Akita.Q4Region
