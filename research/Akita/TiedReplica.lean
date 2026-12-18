import Akita.CeilingLoss
import Akita.RatioTies
import Akita.RatioTransport

/-! I0707. Transfer a sharp four-coordinate certificate to full width
using the precision cover with all channels at unit step. -/
namespace Akita.TiedReplica
open Finset RatioDirection RatioScale RatioTies RatioGrid RatioTransport
noncomputable section

def meets {I : Type} [Fintype I] (x h z : I → ℤ) (a : ℝ) (d : ℤ) :=
  cert x h 8192 d 1 ∧ 0<a ∧ a^2*8192^2=(RatioDirection.norm x:ℝ) ∧
  0<loss x z a ∧ 261633*loss x h a=262657*loss x z a

def ones (_ : Four) := (1:ℤ)
def copies (C : ℤ) (hc : 0<C) : Cover ones (512^2) 1 :=
  ⟨8192,256,C,fun _ => C,fun _ => 256,0,by decide,by decide,hc,
    fun _ => by simp [ones],fun _ => by simp [ones],fun _ => by simp [ones],by decide⟩

/--
id: F5177
from: [I0685, I0686, I0707, F4775, F4781, F4787, F4788, F4789, E05032]
keywords: [worst case, channel replication, positive scaling, sharp comparison]

Realize equality after multiplying the divisor by C and making
256 copies per coordinate. The competitor loss stays positive.
-/
theorem replicate (C : ℤ) (hc : 0<C) :
    let e := copies C hc
    let h := high 256
    let x := input h
    ∃ a : ℝ, meets (src e x) (rep e h) (rep e (lower h)) a (2*C) := by
  let e := copies C hc
  let h := high 256
  let x := input h
  let a := Real.sqrt (RatioDirection.norm x) / ((2*256:ℤ):ℝ)
  have t := sharp 256 (by decide)
  change cert x h (2*256) 2 1 ∧ 0<loss x (lower h) a ∧ _ at t
  have u : admissible ones x h (512^2) 1 2 1 := by
    have z : cert x h 512 2 1 := t.1
    simpa [admissible,cert,gridCode,ones,out,den,code] using z
  have cf := (equivalent e x h 2 1 (by decide)).mp u
  change cert (src e x) (rep e h) 8192 (C*2) 1 at cf
  rw [mul_comm C 2] at cf
  have ha : 0<a ∧ a^2*((2*256:ℤ):ℝ)^2=(RatioDirection.norm x:ℝ) :=
    realDivisor _ _ _ _ _ (by decide) t.1
  have transfer (z : Four → ℤ) :
      loss (src e x) (rep e z) (C*a)=256*loss x z a := by
    have eq := error e x z a ha.1
    have g : out ones z=z := by funext i; simp [out,ones]
    rw [g] at eq
    change loss _ _ ((C:ℝ)*a)=((256:ℤ):ℝ)*_ at eq
    norm_num only [Int.cast_ofNat] at eq
    exact eq
  refine ⟨C*a,cf,mul_pos (by positivity) ha.1,?_,?_,?_⟩
  · have rad := ha.2
    norm_num at rad
    rw [(moments e x h).2.2]
    change ((C:ℝ)*a)^2*8192^2=(((256:ℤ)*C^2*RatioDirection.norm x:ℤ):ℝ)
    push_cast
    linear_combination 256*(C:ℝ)^2*rad
  · rw [transfer]
    exact mul_pos (by norm_num) t.2.1
  · rw [transfer,transfer]
    have eq := t.2.2
    change (4*((256:ℤ):ℝ)^2-2*((256:ℤ):ℝ)+1)*loss x h a =
      (4*((256:ℤ):ℝ)^2+2*((256:ℤ):ℝ)+1)*loss x (lower h) a at eq
    norm_num at eq
    linarith only [eq]

/--
id: F5178
from: [I0686, I0707, F4786, F5177, E05032]
keywords: [reindexing, exact ties, scaled loss, channel order]

Any bijection preserves the certificate, real divisor and both losses.
-/
theorem reindex {I J : Type} [Fintype I] [Fintype J] (e : J ≃ I)
    (x h z : I → ℤ) (a : ℝ) (d : ℤ) (m : meets x h z a d) :
    meets (x ∘ e) (h ∘ e) (z ∘ e) a d := by
  have n (y : I → ℤ) : RatioDirection.norm (y ∘ e)=RatioDirection.norm y :=
    Equiv.sum_comp e (fun i => (y i)^2)
  have l (y : I → ℤ) : loss (x ∘ e) (y ∘ e) a=loss x y a :=
    Equiv.sum_comp e (fun i => ((x i:ℝ)/a-(y i:ℝ))^2)
  have r : num (x ∘ e) (h ∘ e)=num x h :=
    congrArg (fun v : ℤ => 2*v) (Equiv.sum_comp e (fun i => x i*h i))
  unfold meets
  rw [l,l,n]
  refine ⟨⟨m.1.1,m.1.2.1,?_,?_⟩,m.2⟩
  · rw [r,den,n]
    exact m.1.2.2.1
  · exact funext fun i => congrFun m.1.2.2.2 (e i)

/--
id: F5179
from: [I0685, I0686, I0706, I0707, F4760, F4756, F5177, F5178, E05032]
keywords: [full width, exact sharpness, even divisor, signed input bound]

At every supported even divisor the scaled sharp instance
also satisfies the required signed source bound.
-/
theorem full (C : ℤ) (hc : 0<C) (hd : 2*C≤3340646626) :
    ∃ x h z : CeilingEnergy.Row, ∃ a, meets x h z a (2*C) ∧ ∀ i, |x i|≤2^62 := by
  let e := copies C hc
  have size : Fintype.card (Fin 1024)=Fintype.card (Slot e) := by
    suffices (∑ _ : Slot e, (1:ℕ))=1024 by simpa using this.symm
    simp only [Slot,Fintype.sum_sum_type,Fintype.sum_sigma]
    change (∑ _ : Four, ∑ _ : Fin 256, (1:ℕ))+(∑ _ : Fin 0, (1:ℕ))=1024
    simp [Four]
  let σ := Fintype.equivOfCardEq size
  let h := high 256
  obtain ⟨a,m⟩ := replicate C hc
  have v := reindex σ (src e (input h)) (rep e h) (rep e (lower h)) a (2*C) m
  refine ⟨_,_,_,_,v,fun i => ?_⟩
  have u := RatioBox.axis _ _ _ _ (by decide : (0:ℤ)<8192)
    (fun y _ => RatioDirection.upper _ _ _ _ _ v.1 y) i
  rw [one_mul] at u
  omega

end
end Akita.TiedReplica
