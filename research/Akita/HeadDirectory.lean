import Akita.FFNGram
import Akita.RootGrid
import Akita.DirectionCover

/-! I0562. Integer Q/K registration and compressed root bins. -/
namespace Akita.HeadDirectory
open Finset AffineChannels RootGrid MassGrid SharedDivisor RoundTie
variable {I : Type*} [Fintype I]

abbrev Head := Fin 128 → ℤ
def sq (x : Head) : ℤ := ∑ i, (x i)^2

/--
id: F3785
from: [I0562, F3122]
keywords: [Gram matrix, head projection, integer energy, Frobenius bound]

Reuse the FFN square estimate at unit weights before the projection round.
-/
theorem projected (x : I → ℤ) (w : Fin 128 → I → ℤ) (L C : ℤ)
    (hx : dot x x ≤ L^2) (hc : 0 ≤ C)
    (hw : (∑ i, ∑ j, (dot (w i) (w j))^2) ≤ C^2) :
    sq (fun i => dot x (w i)) ≤ L^2*C := by
  have b := FFNGram.squares x w (fun _ => 1) (fun _ => zero_le_one) L hx
  simp only [FFNGram.energy,one_mul] at b
  have h := b.trans (mul_le_mul_of_nonneg_left hw (sq_nonneg _))
  have r : (L^2)^2*C^2=(L^2*C)^2 := by ring
  rw [r] at h
  unfold sq
  nlinarith only [h,mul_nonneg (sq_nonneg L) hc]

/--
id: F3786
from: [I0562, F3766, F3767]
keywords: [head radius, Q10 rounding, 128 channels, triangle inequality]

All 128 rounded coordinates add at most six to the integral radius.
-/
theorem rounded (x y : Head) (a : ℤ) (ha : 0 ≤ a)
    (h : sq x ≤ (65536*a)^2)
    (hy : ∀ i, y i = (x i+32768)/65536) : sq y ≤ (a+6)^2 := by
  let e := fun i => 65536*y i-x i
  have q : sq e ≤ (65536*6)^2 := by
    have t : sq e ≤ ∑ _ : Fin 128, (32768:ℤ)^2 := by
      apply sum_le_sum
      intro i _
      have he : |e i| ≤ 32768 := by dsimp [e]; rw [hy,abs_le]; omega
      simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) he 2
    exact t.trans (by norm_num)
  have k : (∑ i, x i*e i)^2 ≤ sq x * sq e := sum_mul_sq_le_sq_mul_sq univ x e
  have n : 0 ≤ sq e := sum_nonneg fun _ _ => sq_nonneg _
  have z := k.trans (mul_le_mul h q n (sq_nonneg _))
  have b : ∑ i, x i * e i ≤ (65536*a)*(65536*6) := by
    nlinarith only [z,ha]
  have u : 65536^2 * sq y = sq x + sq e + 2 * ∑ i, x i * e i := by
    unfold sq
    rw [mul_sum,mul_sum,←sum_add_distrib,←sum_add_distrib]
    exact sum_congr rfl fun i _ => by dsimp only [e]; ring
  nlinarith only [u,b,h,q]

/--
id: F3787
from: [I0562, F2800, F3785, F3786]
keywords: [root directory, Qwen3-0.6B, integer head energy, grid coverage]

A registered scalar test covers every legitimate direction. The small
direct branch remains valid when z is below the first shaped value.
-/
theorem covers (x : I → ℤ) (w : Fin 128 → I → ℤ) (L C a h : ℤ) (y : Head)
    (hx : dot x x ≤ L^2) (hc : 0 ≤ C)
    (hw : (∑ i, ∑ j, (dot (w i) (w j))^2) ≤ C^2)
    (ha : 0 ≤ a) (fit : L^2*C ≤ (65536*a)^2)
    (small : 32*(a+6)^2+4295 < (16776961:ℤ)^2)
    (hy : ∀ i, y i = (dot x (w i)+32768)/65536) (root : h^2 ≤ 32*sq y+4295) :
    128*h ≤ 2147450881 ∧ ∃ j : ℕ, j ≤ 14 ∧ bandFits (128*h) (2^j) := by
  have b := rounded _ y a ha ((projected x w L C hx hc hw).trans fit) hy
  have t : h < 16776961 := by nlinarith only [root,b,small]
  exact ⟨by omega,cover _ (by omega)⟩

def cut (v : ℤ) : ℤ := (v^2-4295+31)/32

/--
id: F3788
from: [I0562, F2803, E03947]
keywords: [scaled square, congruence, head energy, denominator selection]

Intersect a square interval with the fixed residue of the radicand.
-/
theorem selectEnergy (S h m c : ℤ) (hh : 0 ≤ h) (hm : 1 ≤ m)
    (hc : 0 ≤ c ∧ c < 32768) (root : h^2 ≤ 32*S+4295 ∧ 32*S+4295 < (h+1)^2) :
    (cut (edge 128 (prev m c)) ≤ S ∧ S < cut (edge 128 (mass m c))) ↔
      (65536 ≤ 128*h ∧ bandFits (128*h) m ∧ c = code (128*h) (2*m-1)) := by
  rw [← RootGrid.select _ _ _ _ _ hh (by decide) hm hc root]
  unfold cut
  omega

/--
id: F3789
from: [I0562, F2804, F2805, F3788]
keywords: [root directory, energy width, 29 bits, typed residual]

Every nonempty bin at shift seven spans at most 2²⁹ possible energies.
-/
theorem short (m c : ℤ) (hm : 1 ≤ m ∧ m ≤ 16384) (hc : 0 ≤ c ∧ c < 32768)
    (ok : prev m c < mass m c) :
    let L := edge 128 (prev m c)
    let U := edge 128 (mass m c)
    0 ≤ cut L ∧ cut L ≤ cut U ∧ cut U ≤ 2^43 ∧ cut U-cut L ≤ 2^29 ∧
      (L < U → 32 ≤ cut U-cut L) := by
  have hp : 65535 ≤ prev m c := by unfold prev; split <;> omega
  have hv : mass m c ≤ 2147450881 := by
    have := mul_le_mul (show 2*c+1 ≤ 65535 by omega) (show 2*m-1 ≤ 32767 by omega)
      (show 0 ≤ 2*m-1 by omega) (by decide)
    unfold mass
    omega
  have hg : mass m c-prev m c ≤ 65534 := by unfold prev; omega
  obtain ⟨_,o,t,g⟩ := width (prev m c) (mass m c) 128 512 (2^24)
      (by decide) (by omega) ok (by omega) (by omega)
  let L := edge 128 (prev m c)
  let U := edge 128 (mass m c)
  have small : 512 ≤ L := by unfold L edge; omega
  have lower := pow_le_pow_left₀ (by decide : (0:ℤ) ≤ 512) small 2
  have upper := pow_le_pow_left₀ (show 0 ≤ U by omega) t 2
  have rel := pow_le_pow_left₀ (show 0 ≤ L by omega) o 2
  have b := mul_le_mul g (show U+L ≤ 2^25 by omega) (by omega) (by decide)
  have cap : U^2-L^2 ≤ 2^34 := by
    change (U-L)*(U+L) ≤ _ at b
    nlinarith only [b]
  dsimp only [L,U] at lower upper rel cap
  dsimp only [cut]
  refine ⟨by omega,by omega,by omega,by omega,?_⟩
  intro lt
  have diff : 1024 ≤ U^2-L^2 := by
    have e := pow_le_pow_left₀ (show 0 ≤ L+1 by omega) (show L+1 ≤ U by omega) 2
    nlinarith only [e,small]
  dsimp only [L,U] at diff
  omega

/--
id: F3790
from: [I0562, F3668, F3789, E03949]
keywords: [shifted intervals, typed word, two lookups, energy slack]

Use two low words directly for small bins or one high pair and one low
word for large bins. Only the authenticated type selects the branch.
-/
theorem two (D : ℤ) (hd : 0 < D ∧ D ≤ 2^29) :
    (D < 65536 ∧ ∀ x, (low 65536 x ∧ low 65536 (D-1-x)) ↔ low D x) ∨
    (65536 ≤ D ∧ ∃ C T, 0 ≤ C ∧ C ≤ 65536 ∧ 0 ≤ T ∧ T ≤ 65536+4095*C ∧
      ∀ x, (∃ u v, low 4096 u ∧ low 2 v ∧ low 65536 (x-C*u-T*v)) ↔ low D x) := by
  by_cases b : D < 65536
  · left
    refine ⟨b,fun x => ?_⟩
    unfold low
    omega
  right
  have pos : 65536 ≤ D := by omega
  exact ⟨pos,DirectionCover.bands 65536 4096 D (by decide) (by decide)
    ⟨pos,by omega⟩ (Or.inl (by decide))⟩

/--
id: F3791
from: [I0562, F0058, F2806, F3789, F3790]
keywords: [energy residual, field lift, modular comparison, large bin]

The high pair and low word use the very same field element as the
bounded integer energy. No choice of a noncanonical shift opens a wrap.
-/
theorem lift (S L C T u v l : ℤ) (hs : low (2^53) S) (hl : low (2^44) L)
    (hc : 0 ≤ C ∧ C ≤ 65536) (ht : 0 ≤ T ∧ T ≤ 65536+4095*C)
    (hu : low 4096 u) (hv : low 2 v) (hh : low 65536 l)
    (eq : ((S-L : ℤ) : ZMod P) = ((C*u+T*v+l : ℤ) : ZMod P)) :
    S-L = C*u+T*v+l := by
  unfold low at *
  have a := mul_le_mul hc.2 (show u ≤ 4095 by omega) hu.1 (by decide)
  have b := mul_le_mul (show T ≤ 2^28 by omega) (show v ≤ 1 by omega) hv.1 (by decide)
  have c := mul_nonneg hc.1 hu.1
  have d := mul_nonneg ht.1 hv.1
  exact Parity.no_wrap (M:=2^54) (by rw [abs_le]; omega) (by rw [abs_le]; omega)
    (by decide) eq

/--
id: F3792
from: [I0562, F0058, F2806, F3790]
keywords: [root energy, small interval, modular lift, two range checks]

Two virtual complementary slacks need no upper pair in a small bin.
-/
theorem smallBin (S L U : ℤ) (hs : low (2^53) S) (hl : low (2^44) L)
    (hu : L ≤ U ∧ U-L ≤ 65536) :
    (∃ d e, low 65536 d ∧ low 65536 e ∧
       ((S-L : ℤ) : ZMod P) = d ∧ ((U-1-S : ℤ) : ZMod P) = e) ↔
      L ≤ S ∧ S < U := by
  unfold low at *
  constructor
  · rintro ⟨d,e,hd,he,l,h⟩
    have a := Parity.no_wrap (a:=S-L) (b:=d) (p:=P) (M:=2^54) (by rw [abs_le]; omega)
      (by rw [abs_le]; omega) (by decide) l
    have b := Parity.no_wrap (a:=U-1-S) (b:=e) (p:=P) (M:=2^54) (by rw [abs_le]; omega)
      (by rw [abs_le]; omega) (by decide) h
    omega
  · rintro ⟨a,b⟩
    exact ⟨S-L,U-1-S,by omega,by omega,rfl,rfl⟩

/--
id: F3793
from: [I0562, F3668, F3790, F3791]
keywords: [root energy, large interval, exact certificate, two range checks]

The two coefficients can be chosen once for an entire directory entry,
before the energy or any of its representations are known.
-/
theorem largeBin (L U : ℤ) (hl : low (2^44) L) (widths : 65536 ≤ U-L ∧ U-L ≤ 2^29) :
    ∃ C T, ∀ S, low (2^53) S →
      ((∃ u v l, low 4096 u ∧ low 2 v ∧ low 65536 l ∧
          ((S-L : ℤ) : ZMod P) = ((C*u+T*v+l : ℤ) : ZMod P)) ↔ L ≤ S ∧ S < U) := by
  have test := two (U-L) (by omega)
  rcases test with no|⟨_,C,T,a,b,c,d,r⟩
  · have := no.1
    omega
  refine ⟨C,T,fun S hs => ?_⟩
  have link : low (U-L) (S-L) ↔ L ≤ S ∧ S < U := by unfold low; omega
  rw [← link,← r]
  constructor
  · rintro ⟨u,v,l,hu,hv,hh,eq⟩
    have val := lift _ _ _ _ _ _ _ hs hl ⟨a,b⟩ ⟨c,d⟩ hu hv hh eq
    refine ⟨u,v,hu,hv,?_⟩
    rwa [show S-L-C*u-T*v=l by omega]
  · rintro ⟨u,v,hu,hv,hh⟩
    exact ⟨u,v,_,hu,hv,hh,by rw [show C*u+T*v+(S-L-C*u-T*v)=S-L by ring]⟩

/--
id: F3794
from: [I0562, F3788, F3792]
keywords: [small root, direct branch, floor square root, exact endpoints]

The directly divided roots below the first grid value use the same
small-bin format. Clip only the first lower endpoint at zero.
-/
theorem direct (S h : ℤ) (hs : low (2^53) S) (hh : 65 ≤ h ∧ h < 512) :
    let L := max 0 (cut h)
    let U := cut (h+1)
    (∃ d e, low 65536 d ∧ low 65536 e ∧
       ((S-L : ℤ) : ZMod P) = d ∧ ((U-1-S : ℤ) : ZMod P) = e) ↔
      h^2 ≤ 32*S+4295 ∧ 32*S+4295 < (h+1)^2 := by
  have small : h^2 ≤ 511^2 := pow_le_pow_left₀ (by omega) (by omega) 2
  have pos : 66^2 ≤ (h+1)^2 := pow_le_pow_left₀ (by decide) (by omega) 2
  have diff : (h+1)^2 = h^2+2*h+1 := by ring
  dsimp only
  rw [smallBin _ _ _ hs (by unfold low cut; omega) (by unfold cut; omega)]
  unfold low at hs
  unfold cut
  omega

end Akita.HeadDirectory
