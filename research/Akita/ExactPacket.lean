import Akita.RetainPacket

/-! I0712. Lift rows with unique positive predecessors to actual packets. -/
namespace Akita.ExactPacket
open Finset RatioDirection RatioBracket CeilingEnergy CeilingPacket CeilingGuard
open TernaryCell TernaryRow JointPacket RetainRow RetainPacket DenseProfile

def exactPair (x h k : Row) (a : ℤ) :=
  (∀ j, |x j|≤2^62) ∧ test x h k 8192 a (a+1) ∧ (∀ z, 0<score x z 8192 a → z=k)

def single (x h k : Row) (a : ℤ) :=
  ∃ c r : Unit → ℤ,
    setup (fun _ => x) (fun _ => a+1) (fun _ => 2457) c r ∧
    (∃ z u b v w, check (fun _ => x) z u (fun _ => a+1) (fun _ => 2457) c r b v w) ∧
    ∀ z u b v w, check (fun _ => x) z u (fun _ => a+1) (fun _ => 2457) c r b v w →
      current (z ())=h ∧ prior (z ())=k

def size (a : ℤ) (n : ℕ) := ∃ x h k, single x h k a ∧ changes h k=n

/--
id: F5312
from: [I0705, I0706, I0708, I0712, F5113, F5157, F5302, F5307, F5309, E05089, E05096]
keywords: [unique predecessor, one-row packet, forced coordinates, joint decoder]

A unique positive predecessor on a bounded row forces both outputs
of every accepting single-row packet, and at least one packet exists.
-/
theorem single_of_exact (x h k : Row) (a : ℤ) (lo : 109221≤a) (hi : a≤3340646625)
    (ok : exactPair x h k a) : single x h k a := by
  obtain ⟨c,r,_,_,p⟩ := LongerInterval.ternary.1 (a+1) (by omega) (by omega)
  obtain ⟨g,b⟩ := wide (univ : Finset Unit) (fun _ => a+1) (by simp)
    (fun _ _ => show 109222≤a+1 ∧ a+1≤3340646626 from ⟨by omega,by omega⟩)
  have cfg : setup (fun _ : Unit => x) (fun _ => a+1) (fun _ => 2457)
      (fun _ => c) (fun _ => r) :=
    ⟨g,fun i => b i (mem_univ _),fun _ => p,fun _ => ok.1⟩
  have e : a+1-1=a := by omega
  refine ⟨_,_,cfg,?_,?_⟩
  · have yes : allow x h (a+1) ∅ :=
      (criterion _ _ _ (by omega) _).mpr ⟨k,by rw [e]; exact ok.2.1,by simp⟩
    obtain ⟨z,u,b',v,w,hc,_⟩ :=
      (iff_price _ (fun _ => h) _ _ _ _ (fun _ => ∅) cfg).mpr (fun _ => yes)
    exact ⟨z,u,b',v,w,hc⟩
  · intro z u b' v w hc
    have pass := read _ _ _ _ _ _ _ _ _ _ cfg hc ()
    rw [e] at pass
    exact ⟨pass.1.symm.trans ok.2.1.1,ok.2.2 _ pass.2.2⟩

/--
id: F5313
from: [I0712, F5292, F5312, E05089]
keywords: [distance transfer, packet instance, tight Hamming bound]

The distance in a hard row persists when all concrete checks are imposed.
-/
theorem realize (a : ℤ) (n : ℕ) (lo : 109221≤a) (hi : a≤3340646625)
    (row : hard a n) : size a n := by
  obtain ⟨x,h,k,cap,pass,count,uniq⟩ := row
  exact ⟨x,h,k,single_of_exact _ _ _ _ lo hi ⟨cap,pass,uniq⟩,count⟩

/--
id: F5314
from: [I0708, I0712, F5294, F5295, F5296, F5297, F5311, F5313, E05089]
keywords: [attained thresholds, high band, 1023 changes, three words]

The two thresholds and both earlier controls are attained with the
three-word check and pooled guard, including 1023 changes on the high band.
-/
theorem examples :
    size 67240189 1024 ∧ size 67108860 1024 ∧ size 17072574 1024 ∧ size 800000000 1023 :=
  ⟨realize _ _ (by decide) (by decide) DenseExamples.odd,
   realize _ _ (by decide) (by decide) DenseExamples.even,
   realize _ _ (by decide) (by decide) DenseExamples.low,
   realize _ _ (by decide) (by decide) DenseExamples.high⟩

end Akita.ExactPacket
