import Akita.Q4Cover
import Akita.Q4Semantics
import Akita.Q4Powers

/-! I0789. Use the physical signed source even before it is known
that any of its coefficients are short. -/
namespace Akita.Q4Raw
open Q4Field Q4Packing Q4Digits Q4Words SharedDivisor
open scoped Q4Field
noncomputable section

abbrev Raw := Fin 2048 → Pos → Lane → Base
abbrev Channel := Fin 2560
abbrev Layer := Fin 36
def idx (n : ℕ) {d : ℕ} [NeZero d] : Fin d := ⟨n%d,Nat.mod_lt _ (NeZero.pos _)⟩
def signed (x : Raw) (p t j : ℕ) := x (idx p) (idx t) (idx j)
def word (x : Raw) (p t j : ℕ) := signed x p t j+32768
def byte (x : Raw) (p t j : ℕ) : ℤ := (word x p t j).val
def small (x : Raw) (p t j : ℕ) := byte x p t j-32768
def site (p t j : ℕ) : Q4Words.Site := (idx p,idx t,idx j)
def Direct (p t : ℕ) :=
  p<1522 ∨ (1882≤p ∧ p<1946 ∧ (p≠1945 ∨ t%1024<928 ∨ 960≤t%1024)) ∨
    (2014≤p ∧ p<2028)

def ext (x : Raw) : Q4Early.Data :=
  fun j i => word x 1945 (32*j.val+i.val/512) i.val

structure Linked (x : Raw) (z : Source) : Prop where
  direct : ∀ p t j, Direct p t → z.word (site p t j)=word x p t j
  virtual : ∀ i, z.word (Q4Words.ext 29 i)=1023-ext x 28 i

/--
id: F6015
from: [I0789, F5921]
keywords: [biased residues, canonical lift, unsigned, arbitrary field coefficient]

The canonical lift is compatible with the signed source before
shortness of the digit has been proved.
-/
theorem rep (x : Raw) (p t j : ℕ) :
    (byte x p t j:Base)=word x p t j ∧ (small x p t j:Base)=signed x p t j := by
  have a : (byte x p t j:Base)=word x p t j := by
    rw [byte,Int.cast_natCast,ZMod.natCast_zmod_val]
  exact ⟨a,by rw [small,Int.cast_sub,a,word,Int.cast_ofNat,add_sub_cancel_right]⟩

/--
id: F6016
from: [I0789, F5921, F0058]
keywords: [unsigned field representative, canonical integer, digit range]

The two alphabets are far inside the prime. A bounded lift is
necessarily the chosen nonnegative representative.
-/
theorem canonical {d : ℤ} (h : d≤2^20) {y : Base} (c : Q4Early.Lift d y) :
    low d (y.val:ℤ) := by
  obtain ⟨a,b,rfl⟩ := c
  have e : (a:Base)=(a.toNat:Base) := by
    rw [← Int.cast_natCast,Int.toNat_of_nonneg b.1]
  rw [e,ZMod.val_natCast_of_lt (by unfold RoundTie.P; unfold low at b; omega),
    Int.toNat_of_nonneg b.1]
  exact b

variable {x : Raw} {z : Source}

/--
id: F6017
from: [I0789, F6016, F5924]
keywords: [direct plane, signed-16, range product, short source]

An aligned direct site is short, without a signed-digit assumption
on any physical coefficient outside the tested planes.
-/
theorem narrow (link : Linked x z) (ok : valid z) (p t j : ℕ) (d : Direct p t) :
    low B (byte x p t j) ∧ Q4Head.short (small x p t j) := by
  have size : p<3069 := by unfold Direct at d; omega
  have m : wide (site p t j)=false := by
    simp only [wide,site,idx,Nat.mod_eq_of_lt (show p<4096 by omega),decide_eq_false_iff_not]
    omega
  have q := ok (site p t j)
  rw [m,link.direct _ _ _ d] at q
  have a : low B (byte x p t j) := canonical (by decide : B≤2^20) q
  refine ⟨a,?_⟩
  unfold Q4Head.short small
  unfold low B at a
  omega

/--
id: F6018
from: [I0789, F5925, F6017]
keywords: [EXT, slices, positive remainder, after range, totalization]

The 29 true physical slices precede the virtual complement.
The unused stored copy has no role in this implication.
-/
theorem bounded (link : Linked x z) (ok : valid z) :
    Q4Early.Bounded (ext x) ∧ ∀ r, Q4Early.Stable r (ext x) := by
  refine Q4Words.after z (ext x) ok ?_ link.virtual
  intro j hj i
  have ht : 32*j.val+i.val/512<928 := by omega
  have m : (32*j.val+i.val/512)%1024=32*j.val+i.val/512 := Nat.mod_eq_of_lt (by omega)
  have d : Direct 1945 (32*j.val+i.val/512) := .inr (.inl
    ⟨by decide,by decide,.inr (.inl (by omega))⟩)
  have e : Q4Words.ext j i=site 1945 (32*j.val+i.val/512) i.val := by
    simp only [Q4Words.ext,site,idx,m]
    rfl
  rw [e,link.direct _ _ _ d]
  rfl

abbrev Edits := ℕ → ℕ → Channel → ℤ
def Edited (δ : Edits) := ∀ s t j, δ s t j=0 ∨ δ s t j=B ∨ δ s t j= -B
def height (x : Raw) (δ : Edits) (s t : ℕ) : Row :=
  fun j => small x (5*s+j.val/512) t j.val+δ s t j
def y (x : Raw) (l : Layer) (a t : ℕ) : Q4Head.Head :=
  fun i => small x (730+12*l.val+a/4) t (128*a+i.val)
def rot (x : Raw) (l : Layer) (a t : ℕ) : Q4Head.Head :=
  fun i => small x (1162+10*l.val+a/4) t (128*a+i.val)
def ap (h : Head) (r : ℕ) := 1918+3*r+(32*h.1.val+h.2.val)/512
def att (x : Raw) (h : Head) (t r : ℕ) := word x (ap h r) t (32*h.1.val+h.2.val)
def ad (x : Raw) (h : Head) (t r : ℕ) := byte x (ap h r) t (32*h.1.val+h.2.val)

/--
id: F6019
from: [I0789, F6017, F5843, F5861, F5865]
keywords: [height edit, head, rotary, mass slack, four physical planes]

The same direct membership certificate gives the edited height,
all 48 split heads per layer, 40 rotary heads and 4 shift or slack
words per query and position.
-/
theorem reads (link : Linked x z) (ok : valid z) (δ : Edits) (e : Edited δ) (t : ℕ) :
    (∀ s≤72, ∀ j, edit (height x δ s t j)) ∧
    (∀ l a, a<48 → ∀ i, Q4Head.short (y x l a t i)) ∧
    (∀ l a, a<40 → ∀ i, Q4Head.short (rot x l a t i)) ∧
    ∀ h r, r<4 → low B (ad x h t r) ∧ (ad x h t r:Base)=att x h t r := by
  refine ⟨?_,?_,?_,?_⟩
  · intro s hs j
    exact ⟨_,_,(narrow link ok (5*s+j.val/512) t j.val (.inl (by omega))).1,e s t j,rfl⟩
  · intro l a ha i
    exact (narrow link ok (730+12*l.val+a/4) t (128*a+i.val) (.inl (by omega))).2
  · intro l a ha i
    exact (narrow link ok (1162+10*l.val+a/4) t (128*a+i.val) (.inl (by omega))).2
  · intro h r hr
    have d : Direct (ap h r) t := by unfold Direct ap; omega
    exact ⟨(narrow link ok _ _ _ d).1,(rep _ _ _ _).1⟩

end
end Akita.Q4Raw
