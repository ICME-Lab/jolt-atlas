import Akita.DirectionChecks

/-! I0713. Two explicit words and a virtual 14-bit base.
The row comparisons are shared with the projection approach. -/
namespace Akita.HalfPacket
open Finset RatioDirection RatioBracket CeilingEnergy DirectionChecks
open HalfAddress HalfWire RetainRow
open RoundTie (P)
variable {I : Type*} [Fintype I]

def current (b u : I → Row) := fun i j => now (b i j) (u i j)
def prior (b u l : I → Row) := fun i j => prev (b i j) (u i j) (l i j)

def accepts (x b u l : I → Row) (d t s v w : I → ℤ) :=
  (∀ i j, visible (x i j) (d i) (b i j) (u i j) (l i j)) ∧
  check x (current b u) (prior b u l) d t s v w

/--
id: F5338
from: [I0713, F5328, F5332, F5334, E05112]
keywords: [coupled decoding, two explicit words, virtual base, integer test]

Every accepting group of coupled cells satisfies the integer tests.
-/
theorem read (x b u l : I → Row) (d t s v w : I → ℤ)
    (cfg : setup x d t) (hd : ∀ i, band (d i)) (hc : accepts x b u l d t s v w) (i : I) :
    test (x i) (current b u i) (prior b u l i) 8192 (d i-1) (d i) := by
  have a (i : I) (j : Fin 1024) := decode _ _ _ _ _ (hd i) (cfg.2.2 i j) (hc.1 i j)
  have n := cfg.1.1
  have room : ((univ : Finset I).card : ℤ)*(1024*8192^2)<P := by
    unfold P
    omega
  have raw := LooseGuard.raw univ (current b u) t 8192
    (fun i _ => (cfg.2.1 i).2.1) (fun i _ j => (a i j).2.1) room
  exact (DirectionChecks.read _ _ _ _ _ _ _ _ cfg hc.2 raw
    (fun i => funext fun j => by simpa [code,current] using (a i j).1)
    (fun i j => (a i j).2.2) i).1

/--
id: F5339
from: [I0712, I0713, F5327, F5335, F5337, E05112]
keywords: [full packet, exact best score, 44 bits, legal steps]

The mixed box realizes all best constrained witnesses simultaneously.
Its only two explicit addresses are the high and low residual words.
-/
theorem build (x h : I → Row) (d t : I → ℤ) (a : I → Finset (Fin 1024))
    (cfg : setup x d t) (hd : ∀ i, band (d i))
    (req : ∀ i, allow (x i) (h i) (d i) (a i)) :
    ∃ b u l s v w, accepts x b u l d t s v w ∧ current b u=h ∧
      ∀ i, optimal (x i) (h i) (prior b u l i) (d i) (a i) := by
  obtain ⟨k,s,v,w,c,p⟩ := DirectionChecks.build _ _ _ _ _ cfg req
  choose b u l e using fun i => address _ _ _ _ _ (hd i) (p i)
  have cur : current b u=h := funext fun i => funext fun j => (e i j).2.1
  have pre : prior b u l=k := funext fun i => funext fun j => (e i j).2.2.1
  refine ⟨b,u,l,s,v,w,⟨fun i j => ?_,by rw [cur,pre]; exact c⟩,cur,by rw [pre]; exact p⟩
  exact (HalfWire.lift _ _ _ _ _ (hd i) (cfg.2.2 i j)).mpr ⟨(e i j).1,(e i j).2.2.2⟩

/--
id: F5340
from: [I0712, I0713, F5302, F5309, F5338, F5339, E05112]
keywords: [retained positions, full equivalence, type independent output, 44 bits]

Project all local and row addresses. The surviving retentions are
exactly the integer price criterion, independently on every row.
-/
theorem projection (x h : I → Row) (d t : I → ℤ) (a : I → Finset (Fin 1024))
    (cfg : setup x d t) (hd : ∀ i, band (d i)) :
    (∃ b u l s v w, accepts x b u l d t s v w ∧ current b u=h ∧
      ∀ i, ∀ j ∈ a i, prior b u l i j=h i j) ↔
    ∀ i, allow (x i) (h i) (d i) (a i) := by
  constructor
  · rintro ⟨b,u,l,s,v,w,hc,rfl,e⟩ i
    have := (hd i).1
    exact (criterion _ _ _ (by omega) _).mpr
      ⟨_,read _ _ _ _ _ _ _ _ _ cfg hd hc i,e i⟩
  · intro ok
    obtain ⟨b,u,l,s,v,w,hc,cur,p⟩ := build _ _ _ _ _ cfg hd ok
    exact ⟨b,u,l,s,v,w,hc,cur,fun i => (p i).1⟩

/--
id: F5341
from: [I0684, I0708, I0713, F5191, F5336, F5340, E05112]
keywords: [rational optimum, integer ceiling, coupled cell, output projection]

All signed outputs coincide with the previous ceiling normalization
at the same public divisor. The rational optimum is a specification only.
-/
theorem semantics (x h y : I → Row) (d t p q : I → ℤ)
    (cfg : setup x d t) (hd : ∀ i, band (d i))
    (opt : ∀ i, cert (x i) (y i) 8192 (p i) (q i)) :
    (∃ b u l s v w, accepts x b u l d t s v w ∧ current b u=h) ↔
    ∀ i, ((d i-1)*q i<p i ∧ p i≤d i*q i) ∧ code (x i) (d i) 1=h i := by
  have a := projection x h d t (fun _ => ∅) cfg hd
  have z : (∀ i, allow (x i) (h i) (d i) ∅) ↔
      ∀ i, ((d i-1)*q i<p i ∧ p i≤d i*q i) ∧ code (x i) (d i) 1=h i :=
      forall_congr' fun i => output _ _ _ _ _ _ (by have := (hd i).1; omega) (opt i)
  simpa using a.trans z

end Akita.HalfPacket
