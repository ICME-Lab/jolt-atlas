import Akita.Q4Direction
import Akita.TwoRotary

/-! I0782. Physical QKV words and the hidden Q and K head code. -/
namespace Akita.Q4Head
open Finset Q4Digits SquaredRadius SharedDivisor
open RadiusCrossing (rn)
abbrev J := Fin 128
abbrev Head := J → ℤ
abbrev High : ℤ := 2686977279
def short (x : ℤ) := -32768≤x ∧ x<32768

structure Projection where
  weights : J → Row
  exp : ℕ
  bound : J → ℤ
  power : exp≤5
  rows : ∀ i, 0≤bound i ∧ bound i≤2146966313 ∧
    High*energy (weights i)<(bound i+1)^2

def Projection.mul (p : Projection) : ℤ := 2^p.exp
def Projection.mag (p : Projection) (i : J) := p.mul*((p.bound i+32768)/65536)
def restore (p : Projection) (y : Head) : Head := fun i => p.mul*y i
def raw (p : Projection) (h : Row) : Head := fun i => dot h (p.weights i)
def project (p : Projection) (h : Row) : Head :=
  restore p (fun i => (raw p h i+32768)/65536)

def Words (p : Projection) (h : Row) (y : Head) :=
  ∀ i, short (y i) ∧ ∃ r, low 65536 r ∧
    ((raw p h i+32768:ℤ):Z)=((65536*y i+r:ℤ):Z)

/--
id: F5861
from: [I0782, F0058, F4425, O0417]
keywords: [QKV, projection, signed quotient, positive half tie, head exponent]

Lift the biased residue and the signed quotient before restoring
the shared head exponent. This also gives the bound for Value.
-/
theorem projected (p : Projection) (h : Row) (y : Head)
    (s : energy h≤High) (c : Words p h y) :
    restore p y=project p h ∧ ∀ i, |project p h i|≤p.mag i := by
  have pos : 0≤p.mul := by unfold Projection.mul; positivity
  have t (i : J) : y i=(raw p h i+32768)/65536 ∧
      |project p h i|≤p.mag i := by
    obtain ⟨a,_,b⟩ := p.rows i
    have q : |raw p h i|≤p.bound i := FinePrefix.projection h _ _ _ s b a
    have le := (p.rows i).2.1
    obtain ⟨⟨e,f⟩,r,⟨u,v⟩,w⟩ := c i
    rw [abs_le] at q
    have z := Parity.no_wrap (M:=2^33) (by rw [abs_le]; omega)
      (by rw [abs_le]; omega) (by decide) w
    refine ⟨by omega,?_⟩
    dsimp only [project,restore,Projection.mag]
    rw [abs_mul,abs_of_nonneg pos]
    exact mul_le_mul_of_nonneg_left (by rw [abs_le]; omega) pos
  exact ⟨funext fun i => congrArg (p.mul * ·) (t i).1,fun i => (t i).2⟩

/--
id: F5862
from: [I0782, O0417, E05522]
keywords: [QK head norm, biased word, exponent ceiling, hidden root]

Before using any head certificate a short vector at exponent at
most five gives a valid input for the 53-bit recovery lemma.
-/
theorem coarse (p : Projection) (y : Head) (e : ∀ i, short (y i)) :
    low (2^53) (energy (restore p y)) ∧ energy (restore p y)≤2^47 := by
  have z : 0≤energy (restore p y) := sum_nonneg fun _ _ => sq_nonneg _
  have s : 0≤p.mul := by unfold Projection.mul; positivity
  have t : p.mul≤32 := pow_le_pow_right₀ (n:=5) (by decide : (1:ℤ)≤2) p.power
  suffices u : energy (restore p y)≤2^47 from ⟨⟨z,by omega⟩,u⟩
  refine le_trans (b:=∑ _ : J, ((2:ℤ)^20)^2) (sum_le_sum ?_) (by norm_num [J])
  intro i _
  have k : |restore p y i|≤2^20 := by
    unfold restore
    rw [abs_mul,abs_of_nonneg s]
    obtain ⟨a,b⟩ := e i
    exact mul_le_mul t (show |y i|≤32768 by rw [abs_le]; omega) (abs_nonneg _) (by decide)
  simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) k 2

def Shaped (S d : ℤ) := ∃ h q s b r,
  RootBySlacks.square S h ∧ BandCode.ref h q s b r ∧ d=128*h+r

open Classical in
noncomputable def divisor (S : ℤ) : ℤ :=
  if u : ∃ d, Shaped S d then choose u else 1

/--
id: F5863
from: [I0782, E05522, F2751]
keywords: [shaped scale, floor square root, band boundary, deterministic denominator]

For every covered head the floor, band, code and denominator
are fixed by its integer squared length.
-/
theorem canonical (S d : ℤ) (ok : Shaped S d) : divisor S=d := by
  have e : ∃ u, Shaped S u := ⟨d,ok⟩
  rw [divisor,dif_pos e]
  obtain ⟨h,q,s,b,r,⟨a,l,u⟩,f,y⟩ := ok
  obtain ⟨h',q',s',b',r',⟨a',l',u'⟩,f',y'⟩ := Classical.choose_spec e
  have same : h'=h := by
    rcases lt_trichotomy h' h with t|t|t
    · have := pow_le_pow_left₀ (by omega : 0≤h'+1) (by omega : h'+1≤h) 2
      omega
    · exact t
    · have := pow_le_pow_left₀ (by omega : 0≤h+1) (by omega : h+1≤h') 2
      omega
  subst h'
  rw [y,y']
  rcases f with ⟨hi,_,_,_,rf⟩|⟨hi,_,i,_,w,z,k,eq⟩ <;>
    rcases f' with ⟨hi',_,_,_,rf'⟩|⟨hi',_,j,_,w',z',k',eq'⟩
  · omega
  · omega
  · omega
  have ij := MassGrid.unique _ _ _ w w'
  rw [eq,eq',k,k',z,z',ij]

def mate (i : J) : J := ⟨(i.val+64)%128,by omega⟩
def index (i : J) : Fin 64 := ⟨i.val%64,by omega⟩

structure Phase where
  gain : Head
  cosine : Fin 64 → ℤ
  sine : Fin 64 → ℤ
  gains : ∀ i, |gain i|≤3585
  circle : ∀ i, (cosine i)^2+(sine i)^2≤65889

def Phase.g (r : Phase) (i : J) := r.gain i*r.cosine (index i)
def Phase.f (r : Phase) (i : J) :=
  r.gain (mate i)*r.sine (index i)*(if i.val<64 then -1 else 1)

def numerator (r : Phase) (x : Head) (i : J) := r.g i*x i+r.f i*x (mate i)
noncomputable def turn (r : Phase) (x : Head) : Head :=
  fun i => rn (numerator r x i) (divisor (energy x))

def Checks (r : Phase) (x o : Head) :=
  ∃ (A C L U q v b t w : ℤ) (s z : Z),
    DyadicHead.certificate (energy x) A C L U q v b t w s z ∧
    ∀ i, short (o i) ∧ TwoRotary.accept (64*((A:Z)+C)+t)
      (2*(b:Z)+1-s) s z (numerator r x i) (o i)

/--
id: F5864
from: [I0782, E05522, O0417, F4493, F5863]
keywords: [rotary embedding, paired channels, hidden scale, virtual words, denominators]

Turn all 128 lanes using one hidden certificate and a shared
direct or shifted denominator. The sign changes at lane 64.
-/
theorem rotary (r : Phase) (x o : Head) (s : low (2^53) (energy x))
    (e : Checks r x o) : turn r x=o := by
  obtain ⟨A,C,L,U,q,v,b,t,w,i,z,c,d⟩ := e
  have each (j : J) : (x j)^2≤energy x :=
    single_le_sum (f:=fun k => (x k)^2) (fun _ _ => sq_nonneg _) (mem_univ j)
  funext j
  have height : |o j|≤32768 := by
    obtain ⟨a,h⟩ := (d j).1
    rw [abs_le]
    omega
  have coeff : |r.g j|+|r.f j|≤16777216 := by
    have cs := r.circle (index j)
    have g := r.gains j
    have f := r.gains (mate j)
    have u : |r.cosine (index j)|≤256 := by
      nlinarith only [cs,sq_abs (r.cosine (index j)),sq_nonneg (r.sine (index j)),
        show 0≤|r.cosine (index j)| from abs_nonneg _]
    have a : |r.sine (index j)|≤256 := by
      nlinarith only [cs,sq_abs (r.sine (index j)),sq_nonneg (r.cosine (index j)),
        show 0≤|r.sine (index j)| from abs_nonneg _]
    have b₁ := mul_le_mul g u (abs_nonneg _) (by decide)
    have b₂ := mul_le_mul f a (abs_nonneg _) (by decide)
    unfold Phase.g Phase.f
    simp only [abs_mul]
    split <;> simp only [abs_neg,abs_one,mul_one] <;> omega
  obtain ⟨h,a,l,m,_,eq⟩ := TwoRotary.head _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
    s c ⟨each j,each (mate j)⟩ coeff height
  have de := canonical (energy x) (128*h+t) ⟨h,q,a,b,t,l,m,rfl⟩
  unfold turn
  rw [de]
  exact eq.mp (d j).2

/--
id: F5865
from: [I0782, F5861, F5862, F5864]
keywords: [normalized query, normalized key, RoPE, Q40, field identity]

The two modular checks identify one reference Q or K head and
give a short physical word bound for score recovery.
-/
theorem full (p : Projection) (r : Phase) (h : Row) (y o : Head)
    (s : energy h≤High) (w : Words p h y) (c : Checks r (restore p y) o) :
    turn r (project p h)=o ∧ ∀ i, |o i|≤32768 := by
  rw [← (projected p h y s w).1]
  refine ⟨rotary r _ _ (coarse p y (fun i => (w i).1)).1 c,?_⟩
  obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,d⟩ := c
  intro i
  obtain ⟨a,b⟩ := (d i).1
  rw [abs_le]
  omega

end Akita.Q4Head
