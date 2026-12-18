import Akita.RetainRow

/-! I0712. Support constraints through the pooled field checks. -/
namespace Akita.RetainPacket
open Finset RatioDirection RatioBracket CeilingEnergy CeilingPacket TernaryCell TernaryRow
open JointPacket RetainRow OutwardPair SlantWord DenseProfile KeepPrice
variable {I : Type*} [Fintype I]

/--
id: F5307
from: [I0705, I0706, I0708, I0712, F5140, F5165, F5190, E05096]
keywords: [field decoder, arbitrary witness, prior score, current direction]

Every accepting joint packet gives the integer test on its decoded pair.
-/
theorem read (x z u : I → Row) (d t c r b v w : I → ℤ)
    (cfg : setup x d t c r) (hc : check x z u d t c r b v w) (i : I) :
    test (x i) (current (z i)) (prior (z i)) 8192 (d i-1) (d i) := by
  have a := (arithmetic _ _ _ _ _ _ _ _ _ cfg).mp
    (JointPacket.expand _ _ _ _ _ _ _ _ _ _ hc) i
  have lo := (cfg.2.1 i).2.2.1
  exact TernaryRow.decode _ _ _ _ _ _ _ _ (by omega) (cfg.2.2.1 i) a.1

/--
id: F5308
from: [I0706, I0708, I0712, F5165, F5189, F5305, F5306, E05096]
keywords: [optimal prior, exact slack price, pooled guard, retention constraints]

All rows attain their exact best constrained score simultaneously with
three words per row and one pooled guard.
-/
theorem pack (x h : I → Row) (d t c r : I → ℤ) (s : I → Finset (Fin 1024))
    (cfg : setup x d t c r) (ok : ∀ i, allow (x i) (h i) (d i) (s i)) :
    ∃ z u b v w, check x z u d t c r b v w ∧ ∀ i,
      current (z i)=h i ∧ (∀ j ∈ s i, prior (z i) j=h i j) ∧
      (∀ j, legal 8192 (h i j) (prior (z i) j)) ∧
      score (x i) (prior (z i)) 8192 (d i-1)=
        score (x i) (code (x i) (d i-1) 1) 8192 (d i-1)-price (x i) (h i) (d i) (s i) := by
  have pos (i : I) : 0<d i := by have := (cfg.2.1 i).2.2.1; omega
  choose y a using fun i => attain _ _ _ _ (cfg.2.1 i) _ (ok i)
  choose z u e using fun i => embed _ _ _ _ _ _ (pos i) (cfg.2.2.1 i)
    (ok i).1 (a i).2.1
  choose b v w g using fun i => SlantCover.cover _ _ (a i).2.2.2.1
  have base := (arithmetic x z u d t c r (fun i => first (b i) (v i))
      (fun i => second (b i) (w i)) cfg).mpr (fun i => by
        refine ⟨⟨(e i).1,?_⟩,?_,?_⟩
        · rw [(e i).2.1,(e i).2.2]
          exact (a i).2.2.1.2
        · rw [front,(e i).2.1]
          exact (g i).2.2.2.1.symm
        · rw [back,(e i).2.2]
          exact (g i).2.2.2.2.symm)
  refine ⟨z,u,b,v,w,⟨base.1,fun i =>
    ⟨(g i).1,(g i).2.1,(g i).2.2.1,(base.2.1 i).2.2⟩,base.2.2⟩,fun i => ?_⟩
  rw [(e i).2.2]
  exact ⟨(e i).2.1,(a i).1,(a i).2.1,(a i).2.2.2.2⟩

/--
id: F5309
from: [I0708, I0712, F5302, F5307, F5308, E05096]
keywords: [support projection, subset price, three-word check, iff]

An accepting packet with the required retentions exists exactly
when the independent row criteria hold.
-/
theorem iff_price (x h : I → Row) (d t c r : I → ℤ) (s : I → Finset (Fin 1024))
    (cfg : setup x d t c r) :
    (∃ z u b v w, check x z u d t c r b v w ∧
      ∀ i, current (z i)=h i ∧ ∀ j ∈ s i, prior (z i) j=h i j) ↔
    ∀ i, allow (x i) (h i) (d i) (s i) := by
  constructor
  · rintro ⟨z,u,b,v,w,hc,e⟩ i
    have lo := (cfg.2.1 i).2.2.1
    have pass := read _ _ _ _ _ _ _ _ _ _ cfg hc i
    rw [(e i).1] at pass
    exact (criterion _ _ _ (by omega) _).mpr ⟨_,pass,(e i).2⟩
  · intro ok
    obtain ⟨z,u,b,v,w,hc,e⟩ := pack _ _ _ _ _ _ _ cfg ok
    exact ⟨z,u,b,v,w,hc,fun i => ⟨(e i).1,(e i).2.1⟩⟩

/--
id: F5310
from: [I0712, F5288, F5302, E05089, E05096]
keywords: [one unchanged coordinate, high prior, even prior, strict threshold]

Beyond either sharp threshold a positive test admits a retained singleton.
-/
theorem one (x h z : Row) (d : ℤ) (large : 67240189<d-1 ∨
    ((d-1)%2=0 ∧ 67108860<d-1)) (ok : test x h z 8192 (d-1) d) :
    ∃ j, allow x h d {j} := by
  by_contra! miss
  have need : forced x h 8192 (d-1) := by
    intro y pos j eq
    apply miss j
    exact (criterion _ _ _ (by omega) _).mpr
      ⟨y,⟨ok.1,ok.2.1,pos⟩,fun i hi => (mem_singleton.mp hi).symm ▸ eq⟩
  have b := ForcedBudget.necessary _ _ z (d-1) (by omega)
    (by rw [show d-1+1=d by omega]; exact ok) need
  omega

/--
id: F5311
from: [I0708, I0712, F5307, F5309, F5310, E05089, E05096]
keywords: [Hamming bound, all rows, joint packet, 1023 changes]

Every accepting group above the thresholds can keep every output
and use at most 1023 changes per row.
-/
theorem replace (x z u : I → Row) (d t c r b v w : I → ℤ)
    (cfg : setup x d t c r) (hc : check x z u d t c r b v w)
    (large : ∀ i, 67240189<d i-1 ∨ ((d i-1)%2=0 ∧ 67108860<d i-1)) :
    ∃ z' u' b' v' w', check x z' u' d t c r b' v' w' ∧ ∀ i,
      current (z' i)=current (z i) ∧ changes (current (z' i)) (prior (z' i))≤1023 := by
  choose j ok using fun i => one _ _ _ _ (large i) (read _ _ _ _ _ _ _ _ _ _ cfg hc i)
  obtain ⟨z',u',b',v',w',hc',e⟩ :=
    (iff_price _ _ _ _ _ _ (fun i => {j i}) cfg).mpr ok
  refine ⟨z',u',b',v',w',hc',fun i => ⟨(e i).1,?_⟩⟩
  rw [(e i).1]
  have m := (e i).2 (j i) (mem_singleton_self _)
  have lt : changes (current (z i)) (prior (z' i)) < ∑ _ : Fin 1024, (1:ℕ) := by
    apply sum_lt_sum
    · intro k _
      split <;> decide
    · exact ⟨j i,mem_univ _,by simp [m]⟩
  simp at lt
  omega

end Akita.RetainPacket
