import Akita.HeadDirectory
import Akita.CenteredMass
import Akita.RotationGuard

/-! I0613. Endpoints and linear forms for two committed high words.
All arithmetic bounds precede the recovery of the projected energy. -/
namespace Akita.ProjectedBin
open Finset SharedDivisor RoundTie RootGrid MassGrid HeadDirectory
abbrev B : ℤ := 65536
abbrev Z := ZMod P

def valid (S L U : ℤ) : Prop :=
  ∃ a b u v : ℤ, low B a ∧ low B b ∧ low B u ∧ low B v ∧
    ((S-L-B*a : ℤ) : Z) = u ∧ ((U-1-S-B*b : ℤ) : Z) = v

/--
id: F4159
from: [I0613, E04352]
keywords: [QKV, sparse corrections, head energy, lift, unsigned magnitude]

The input interpretation is short enough even before showing the
projection was rounded correctly.
-/
theorem cap (x y : HeadDirectory.Head) (lo : ∀ i, -32768 ≤ x i ∧ x i < 32768)
    (hi : ∀ i, |y i| ≤ 32) : low (2^50) (HeadDirectory.sq fun i => x i+B*y i) := by
  have h : HeadDirectory.sq (fun i => x i+B*y i) ≤ ∑ _ : Fin 128, (32768+65536*32:ℤ)^2 := by
    apply sum_le_sum
    intro i _
    have v := abs_le.mp (hi i)
    have a := lo i
    have u : |x i+B*y i| ≤ 32768+65536*32 := by rw [abs_le]; unfold B; omega
    simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) u 2
  exact ⟨sum_nonneg fun _ _ => sq_nonneg _,h.trans_lt (by norm_num : (∑ _ : Fin 128, (32768+65536*32:ℤ)^2) < 2^50)⟩

/--
id: F4160
from: [I0613, F0058, F2806]
keywords: [virtual low, complementary distance, upper limb, integer lift]

Two independent upper words and two virtual lows characterize a
half-open interval. No high word is materialized for the energy itself.
-/
theorem interval (S L U : ℤ) (hs : low (2^53) S)
    (size : 0 ≤ L ∧ L ≤ U ∧ U ≤ 2^43 ∧ U-L ≤ 2^29) :
    valid S L U ↔ L ≤ S ∧ S < U := by
  unfold valid B
  unfold low at *
  constructor
  · rintro ⟨a,b,u,v,ha,hb,hu,hv,h,k⟩
    have e := Parity.no_wrap (a:=S-L-65536*a) (b:=u) (p:=P) (M:=2^54)
      (by rw [abs_le]; omega) (by rw [abs_le]; omega) (by decide) h
    have f := Parity.no_wrap (a:=U-1-S-65536*b) (b:=v) (p:=P) (M:=2^54)
      (by rw [abs_le]; omega) (by rw [abs_le]; omega) (by decide) k
    omega
  · rintro ⟨p,q⟩
    exact ⟨(S-L)/65536,(U-1-S)/65536,S-L-65536*((S-L)/65536),
      U-1-S-65536*((U-1-S)/65536),by omega,by omega,by omega,by omega,rfl,rfl⟩

/--
id: F4161
from: [I0613, F3788, F3789, F4160]
keywords: [head directory, exact endpoint, interval address, interior band]

Use the same occupied bin as the registered grid at every scale.
-/
theorem interior (S h m c : ℤ) (hs : low (2^53) S) (hh : 0 ≤ h)
    (hm : 1 ≤ m ∧ m ≤ 16384) (hc : 0 ≤ c ∧ c < 32768)
    (ok : prev m c < mass m c)
    (root : h^2 ≤ 32*S+4295 ∧ 32*S+4295 < (h+1)^2) :
    valid S (cut (edge 128 (prev m c))) (cut (edge 128 (mass m c))) ↔
      65536 ≤ 128*h ∧ bandFits (128*h) m ∧ c = code (128*h) (2*m-1) := by
  obtain ⟨l,u,v,w,_⟩ := HeadDirectory.short m c hm hc ok
  exact (interval _ _ _ hs ⟨l,u,v,w⟩).trans
    (selectEnergy S h m c hh hm.1 hc root)

/--
id: F4162
from: [I0613, F3794, F4160]
keywords: [direct divisor, clipped endpoint, floor root, virtual low]

The direct branch, including S=0, uses the same four memberships.
-/
theorem small (S h : ℤ) (hs : low (2^53) S) (hh : 65 ≤ h ∧ h < 512) :
    valid S (max 0 (cut h)) (cut (h+1)) ↔
      h^2 ≤ 32*S+4295 ∧ 32*S+4295 < (h+1)^2 := by
  have up : h^2 ≤ 511^2 := pow_le_pow_left₀ (by omega) (by omega) 2
  have pos : 66^2 ≤ (h+1)^2 := pow_le_pow_left₀ (by decide) (by omega) 2
  have diff : (h+1)^2 = h^2+2*h+1 := by ring
  rw [interval _ _ _ hs (by unfold cut;omega)]
  unfold low at hs
  unfold cut
  omega

variable {F : Type*} [CommRing F] {J : Type*} [Fintype J]

/--
id: F4163
from: [I0613, F4160, E04349]
keywords: [energy coefficient, range terminal, virtual word, projection]

The signed coefficient of the actual square sum is the difference
of low-word coefficients. Its two public endpoint terms are explicit.
-/
theorem read (a b S L U p q r s B : F) :
    p*a+q*b+r*(S-L-B*a)+s*(U-1-S-B*b) =
      (p-B*r)*a+(q-B*s)*b+(r-s)*S-r*L+s*(U-1) := by ring

/--
id: F4164
from: [I0613, F4163]
keywords: [causal share, head energy, joint moment, terminal target]

Exactly one scalar can carry the causal share and all energy reads.
It must have the indicated value before testing the remaining moments.
-/
theorem share (a b S L U p q r s : J → F) (B goal rest other w : F)
    (hw : w = other + ∑ i, (r i-s i)*S i) :
    (goal = rest + other + ∑ i,
      (p i*a i+q i*b i+r i*(S i-L i-B*a i)+s i*(U i-1-S i-B*b i))) ↔
    goal + (∑ i, (r i*L i-s i*(U i-1))) - w =
      rest + ∑ i, ((p i-B*r i)*a i+(q i-B*s i)*b i) := by
  simp_rw [read]
  rw [hw]
  simp only [sum_add_distrib,sum_sub_distrib]
  constructor <;> intro e
  · rw [e]; ring
  · rw [show goal = (goal + (∑ i, r i * L i - ∑ i, s i * (U i - 1)) -
        (other + ∑ i, (r i - s i) * S i)) - (∑ i, r i * L i - ∑ i, s i * (U i - 1)) +
        (other + ∑ i, (r i - s i) * S i) by ring,e]
    ring

/--
id: F4165
from: [I0613, F4134, F4136, F4137]
keywords: [attention terminal, shift bias, causal column, diagonal weight, packed slacks]

Transfer both tagged mass targets, the signed shift and the centered
diagonal projection to four unsigned trace slots and one value read.
-/
theorem attention (w t v u key mark m f z a tail weight d B M : F) :
    key*(mark+(w+B*t-B*32768)) + a*(m*(M-u)+f*(M+1+v)) +
      z*(tail-weight*d) - a*M*d =
    key*(mark-B*32768)+a*(m*M+f*(M+1)) +
      (key*w+(key*B)*t+(-(a*m))*u+(a*f)*v) +
      (z*tail-(z*weight+a*M)*d) := by ring

end Akita.ProjectedBin
