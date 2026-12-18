import Akita.TiedReplica

/-! I0707. Sharpness for the actual modular checks. -/
namespace Akita.TiedPacket
open Finset RatioScale TernaryCell TernaryRow CeilingEnergy CeilingPacket TiedReplica

/--
id: F5180
from: [I0685, I0686, I0706, I0707, F5157, F5166, F5176, F5179, E05032]
keywords: [sharp constant, exact extremizer, field packet, true minimum loss, scale band]

The ratio is attained against a best integer comparator on a
singleton group for every valid plan at every even scale in the band.
-/
theorem sharp (C c r : ℤ) (lo : 16777280≤2*C) (hi : 2*C≤3340646626)
    (ok : plan (2*C) c r) :
    ∃ (x z : Row) (a : ℝ) (s u : Unit → Row) (v w : Unit → ℤ),
      setup (fun _ : Unit => x) (fun _ => 2*C) (fun _ => 2457) (fun _ => c) (fun _ => r) ∧
      field (fun _ => x) s u (fun _ => 2*C) (fun _ => 2457) (fun _ => c) (fun _ => r) v w ∧
      meets x (current (s ())) z a (2*C) ∧ ∀ y : Row, loss x z a≤loss x y a := by
  obtain ⟨x,h,z,a,m,bound⟩ := full C (by omega) hi
  obtain ⟨group,band⟩ := CeilingGuard.wide univ (fun _ : Unit => 2*C)
    (by simp) (fun _ _ => ⟨by change 109222≤2*C; omega,hi⟩)
  have cfg : setup (fun _ : Unit => x) (fun _ => 2*C) (fun _ => 2457)
      (fun _ => c) (fun _ => r) :=
    ⟨group,fun i => band i (mem_univ i),fun _ => ok,fun _ => bound⟩
  obtain ⟨s,u,v,w,acc,eq⟩ :=
    (output _ (fun _ => h) (fun _ => h) _ _ _ _ (fun _ => 2*C) (fun _ => 1)
      cfg (fun _ => m.1)).mpr (fun _ => ⟨by simp,m.1.2.2.2⟩)
  refine ⟨x,z,a,s,u,v,w,cfg,acc,by rw [eq]; exact m,fun y => ?_⟩
  have p := CeilingLoss.packet _ (fun _ => h) s u _ _ _ _ (fun _ => 2*C) (fun _ => 1)
    v w cfg acc (fun _ => m.1) () lo y a m.2.1 m.2.2.1
  rw [eq] at p
  linarith only [p,m.2.2.2.2]

end Akita.TiedPacket
