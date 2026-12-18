import Akita.WideLow
import Akita.PrivateBand

/-! I0781. Only the modular row and the two checked alphabets are
used to construct a local integer. The source has no initial bound. -/
namespace Akita.Q4Digits
open RegisteredRow (Point grid)
open SharedDivisor
abbrev Z := ZMod RoundTie.P
abbrev Row := Fin 2560 → ℤ
abbrev B : ℤ := 65536
abbrev W : ℤ := 2^20

def checked (w cap l : ℤ) : Prop :=
  low w l ∧ ∃ r : ℤ, low w r ∧ (r:Z)=((l+w-cap:ℤ):Z)

def edit (h : ℤ) : Prop :=
  ∃ w δ : ℤ, low B w ∧ (δ=0 ∨ δ=B ∨ δ= -B) ∧ h=w-32768+δ

/--
id: F5843
from: [I0781, F4445]
keywords: [unsigned word, marked vocabulary, signed edit, complementary range]

The same two-word argument applies at the two alphabet widths.
The signed edit has a coarse bound before any energy test.
-/
theorem ranges (h w cap l : ℤ) (e : edit h) (hw : w≤W)
    (hc : 1≤cap ∧ cap≤w) (v : checked w cap l) :
    |h|≤98304 ∧ low cap l := by
  rcases v with ⟨a,r,b,c⟩
  refine ⟨?_,(WideLow.lift _ _ _ _ (by unfold W at hw; omega) hc a b c).1⟩
  rcases e with ⟨t,δ,⟨lo,hi⟩,d,q⟩
  unfold B at *
  rw [abs_le]
  omega

def cell (p : Point) (x h : ℤ) : Prop :=
  |h|≤98304 ∧ ∃ u l : ℤ, low p.m u ∧ low B l ∧ x=p.d*h+p.c*u+l-p.d/2

/-- Both modular identities use the same decoded height and residue.
At the base beta is 1 even though the grid coordinate is 0. -/
def lane (p : Point) (X : Z) (h : ℤ) : Prop :=
  edit h ∧ ∃ u v : ℤ, low B u ∧
    ((p.k≤20 ∧ checked W p.m v ∧
      X=((p.d*h+u+max p.c 1*v-p.d/2:ℤ):Z)) ∨
    (20<p.k ∧ ∃ e : ℤ, checked B 16 e ∧
      checked W (WideLow.width (2^(p.k-20)) p.c) v ∧
      X=((p.d*h+2^(p.k-20)*p.c*(u+B*e)+v-p.d/2:ℤ):Z)))

/--
id: F5844
from: [I0781, F3509, F4016, F4441, F4443, F5843]
keywords: [virtual state, normalization bank, wide remainder, ordinary band, base case]

Two complement lookups recover the original ladder digits even on
the upper four bands. No integrality assumption is made on X.
-/
theorem decode (p : Point) (X : Z) (h : ℤ) (z : lane p X h) :
    ∃ x : ℤ, (x:Z)=X ∧ cell p x h := by
  rcases z with ⟨e,u,v,hu,⟨k,w,r⟩|⟨k,b,a,w,r⟩⟩
  · have lo : 1≤p.m := p.exp.symm ▸ one_le_pow₀ (by decide : (1:ℤ)≤2)
    have hi : p.m≤W := by
      rw [p.exp]
      exact pow_le_pow_right₀ (by decide : (1:ℤ)≤2) k
    obtain ⟨hh,hv⟩ := ranges _ _ _ _ e le_rfl ⟨lo,hi⟩ w
    refine ⟨_,r.symm,hh,v,u,hv,hu,?_⟩
    rcases p.band with ⟨hm,_,_⟩|⟨hm,hc,_⟩
    · have : v=0 := by unfold low at hv; omega
      rw [this]
      ring
    · have := (RadiusLadder.start _ hm).1
      rw [max_eq_left (by omega : 1≤p.c)]
      ring
  · let t : ℤ := 2^(p.k-20)
    have ht : 1≤t := one_le_pow₀ (by decide : (1:ℤ)≤2)
    have ht' : t≤16 := by
      have := p.bits
      exact pow_le_pow_right₀ (m:=p.k-20) (n:=4) (by decide : (1:ℤ)≤2) (by omega)
    have prod : p.m=B*t*16 := by
      rw [p.exp,show p.k=p.k-20+20 by omega,pow_add]
      unfold B t
      ring
    have hc : 1≤p.c ∧ p.c≤B := by
      rcases p.band with ⟨hm,_,_⟩|⟨hm,s,c,_⟩
      · unfold B at prod
        omega
      · exact ⟨(RadiusLadder.start _ hm).1.trans s,c⟩
    have hw : 1≤WideLow.width t p.c ∧ WideLow.width t p.c≤W := by
      have hi := mul_le_mul (show t-1≤15 by omega) hc.2 (by omega) (by decide)
      have lo := mul_nonneg (show 0≤t-1 by omega) (show 0≤p.c by omega)
      unfold WideLow.width WideLow.B W
      unfold B at hi
      omega
    obtain ⟨hh,hb⟩ := ranges _ _ _ _ e (by decide) (by decide) a
    have hv := (ranges _ _ _ _ e le_rfl hw w).2
    let R := t*p.c*(u+B*b)+v
    have q : WideLow.test t 16 p.c W R := by
      refine ⟨u,b,hu,hb,?_⟩
      rw [show R-t*p.c*(u+WideLow.B*b)=v by change _+v-_=v; ring]
      exact (WideLow.two _ _ _ hw.2).mpr hv
    obtain ⟨i,l,x,y,d⟩ := (WideLow.recover t 16 p.c W R ht (by decide) hc
      (by unfold WideLow.B W; omega)).mp q
    rw [← prod] at x
    refine ⟨_,r.symm,hh,i,l,x,y,?_⟩
    change p.d*h+t*p.c*(u+B*b)+v-p.d/2=_
    unfold R at d
    linarith

def Cells (p : Point) (x h : Row) := ∀ i, cell p (x i) (h i)

/--
id: F5845
from: [I0781, F4421, F5844]
keywords: [small lift, half-up rounding, normalization, pointwise source, selected representative]

An entire finite row has a small integer lift with all 2560
quotients fixed. Equality with a particular prefix is separate.
-/
theorem localRow (p : Point) (X : Fin 2560 → Z) (h : Row)
    (hz : ∀ i, lane p (X i) (h i)) :
    ∃ x : Row, (∀ i, (x i:Z)=X i) ∧ Cells p x h ∧
      (∀ i, |x i|<2^57) ∧ SquaredRadius.round x p.d=h := by
  choose x a b using fun i => decode p _ _ (hz i)
  have key (i : Fin 2560) : |x i|<2^57 ∧ RadiusCrossing.rn (x i) p.d=h i := by
    obtain ⟨s,u,l,q,r,c⟩ := b i
    have t := FinePrefix.candidate p _ u l s q r
    rw [c]
    exact ⟨t.1,t.2.2⟩
  exact ⟨x,a,b,fun i => (key i).1,funext fun i => (key i).2⟩

end Akita.Q4Digits
