import Akita.EdgeCell

/-! I0714, I0715. The exact two-gain statement after dropping energy. -/
namespace Akita.EdgePacket
open Finset RatioDirection RatioBracket CeilingEnergy EdgeAddress EdgeCell
open SlantWord RetainRow TernaryCell
open RoundTie (P)
open SharedDivisor (low)
noncomputable section
local instance : Fact (Nat.Prime P) := ⟨Carrier.prime64⟩

abbrev Sites := Finset (Fin 1024)

def gain (x : Row) (f : Plane) (d : ℤ) : ZMod P :=
  ∑ i, f i*(2*(x i : ZMod P)-(d : ZMod P)*f i)
def top (d s v : ℤ) : ZMod P := (d : ZMod P)*8192^2-(first s v : ZMod P)
def bottom (d s w : ℤ) : ZMod P := ((d : ZMod P)-1)*8192^2+(second s w : ZMod P)+1

def ranges (u l : Row) (s v w : ℤ) (a : Sites) :=
  (∀ i, box (u i) (l i)) ∧ word s ∧ word v ∧ word w ∧ ∀ i ∈ a, step (u i)=0

def compare (x : Row) (d : ℤ) (f : Plane) (u : Row) (s v w : ℤ) :=
  gain x f d=top d s v ∧ gain x (prior f u) (d-1)=bottom d s w

def valid (x : Row) (d : ℤ) (a : Sites) (f : Plane) :=
  f=EdgeCell.cast (code x d 1) ∧ allow x (code x d 1) d a

/--
id: F5353
from: [I0709, I0715, F5162, F5348, E05119]
keywords: [field gain, score cast, two endpoints, rank one product]

Both comparisons use the same bilinear expression at different inputs.
-/
theorem collect (x h : Row) (d : ℤ) :
    gain x (EdgeCell.cast h) d=(score x h 8192 d : ZMod P)+(d : ZMod P)*8192^2 := by
  unfold gain EdgeCell.cast score num den RatioDirection.norm
  push_cast
  simp only [mul_sub,mul_add,sub_add_eq_sub_sub]
  simp only [sum_sub_distrib]
  have a (i : Fin 1024) : (h i : ZMod P)*(2*(x i : ZMod P))=2*((x i : ZMod P)*h i) := by ring
  have b (i : Fin 1024) : (h i : ZMod P)*((d : ZMod P)*h i)=d*(h i : ZMod P)^2 := by ring
  simp_rw [a,b,← mul_sum]
  ring

/--
id: F5354
from: [I0708, I0715, F5187, F5348, F5353, E05122]
keywords: [field equations, integer signs, three words, no guard]

The two targets coincide with the slanted modular slack equations.
-/
theorem targets (x h k u : Row) (d s v w : ℤ)
    (r : prior (EdgeCell.cast h) u=EdgeCell.cast k) :
    compare x d (EdgeCell.cast h) u s v w ↔
    ((-score x h 8192 d : ℤ) : ZMod P)=(first s v : ZMod P) ∧
    ((score x k 8192 (d-1)-1 : ℤ) : ZMod P)=(second s w : ZMod P) := by
  rw [compare,r,collect,collect,top,bottom]
  push_cast
  constructor
  · rintro ⟨e,g⟩
    constructor
    · linear_combination -e
    · linear_combination g
  · rintro ⟨e,g⟩
    constructor
    · linear_combination -e
    · linear_combination g

/--
id: F5355
from: [I0712, I0714, I0715, F5153, F5187, F5302, F5348, F5349, F5351, F5354, E05122]
keywords: [adversarial addresses, exact output, retained sites, mass guarantee]

Each accepted short packet gives the exact current output, even if
the predecessor is suboptimal. The output also has small honest mass.
-/
theorem recover (x : Row) (d : ℤ) (u l : Row) (s v w : ℤ) (a : Sites)
    (hd : band d) (src : ∀ i, |x i|≤2^62) (rng : ranges u l s v w a)
    (c : compare x d (current x d u l) u s v w) (b : small (current x d u l)) :
    valid x d a (current x d u l) ∧ RatioAngle.mass (code x d 1)≤262656 := by
  obtain ⟨t,ws,wv,ww,fix⟩ := rng
  obtain ⟨h,k,f,r,j,n,cap,z⟩ := EdgeCell.read x d u l hd src t b
  rw [f] at c
  obtain ⟨p,q⟩ := (targets _ _ _ _ _ _ _ _ r).mp c
  obtain ⟨e,g⟩ := SlantWord.safe _ _ _ ws wv ww
  obtain ⟨_,_,test⟩ := EdgeEnergy.close _ _ _ _ _ _ (scale d hd).1 n cap z e g p q
  have lo := hd.1
  unfold valid
  rw [n]
  refine ⟨⟨f,(criterion x h d (by omega) a).mpr ⟨k,test,fun i hi => ?_⟩⟩,
    (CeilingEnergy.upper _ _ _ (by omega) n test.2.1).2⟩
  rw [j,fix i hi,add_zero]

/--
id: F5356
from: [I0712, I0713, I0715, F5189, F5305, F5315, F5318, F5345, F5349, F5350, F5354, E05121]
keywords: [total encoding, optimal predecessor, retention price, optional base]

Every permissible retention set and output have a packet. The
same choice works with a deterministic base range or a loose filter.
-/
theorem encode (x h : Row) (d : ℤ) (a : Sites) (hd : band d)
    (src : ∀ i, |x i|≤2^62) (ok : allow x h d a) :
    ∃ u l : Row, ∃ s v w : ℤ, ranges u l s v w a ∧ current x d u l=EdgeCell.cast h ∧
      compare x d (current x d u l) u s v w ∧ based (current x d u l) u := by
  obtain ⟨k,fix,legal,t,reg,cost⟩ := attain _ _ _ _ (scale d hd).1 a ok
  obtain ⟨s,v,w,ws,wv,ww,e,g⟩ := SlantCover.cover _ _ reg
  have lo := hd.1
  have site (i : Fin 1024) := EdgeAddress.realize _ _ (k i) d hd
    (by simpa [code] using congrFun t.1 i : RadiusCrossing.rn (x i) d=h i)
    (UsefulStep.inward _ _ _ _ (by decide) (by omega) t.1 t.2.1 i) (legal i)
    (UsefulStep.local_gain x h (code x (d-1) 1) k 8192 (d-1) (by omega) rfl a fix cost i)
  choose u l z using site
  have f : current x d u l=EdgeCell.cast h := funext fun i =>
    (EdgeCell.lift _ _ _ _ _ hd (z i).1 (src i) ((legal i).1.trans (by decide))).mpr (z i).2.2.2
  have r : prior (EdgeCell.cast h) u=EdgeCell.cast k := by
    funext i
    simp only [prior,EdgeCell.cast,(z i).2.2.1,Int.cast_add]
  refine ⟨u,l,s,v,w,⟨fun i => (z i).1,ws,wv,ww,fun i hi => ?_⟩,f,?_,?_⟩
  · have := fix i hi
    have := (z i).2.2.1
    omega
  · rw [f,targets _ _ _ _ _ _ _ _ r,e,g]
    exact ⟨rfl,rfl⟩
  · rw [f]
    intro i
    refine ⟨_,(z i).2.1,?_⟩
    simp [EdgeCell.cast,base]
    ring

/--
id: F5357
from: [I0712, I0714, I0715, F5336, F5352, F5355, F5356, E05122]
keywords: [deterministic packet, exact field image, implicit current, no pooled energy]

There is no weakening of the output relation. The exact field image
has a witness even with the optional deterministic base.
-/
theorem exact_packet (x : Row) (d : ℤ) (a : Sites) (f : Plane)
    (hd : band d) (src : ∀ i, |x i|≤2^62) :
    valid x d a f ↔ ∃ u l : Row, ∃ s v w : ℤ,
      ranges u l s v w a ∧ current x d u l=f ∧ compare x d f u s v w ∧ based f u := by
  constructor
  · rintro ⟨rfl,ok⟩
    obtain ⟨u,l,s,v,w,t,e,c,b⟩ := encode x _ d a hd src ok
    rw [e] at c b
    exact ⟨u,l,s,v,w,t,e,c,b⟩
  · rintro ⟨u,l,s,v,w,t,rfl,c,b⟩
    exact (recover _ _ _ _ _ _ _ _ hd src t c (deterministic _ _ _ t.1 b)).1

end
end Akita.EdgePacket
