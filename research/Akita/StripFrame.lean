import Akita.StripEnds

/-! I0697. Add two possible copies to an arbitrary family of
strict residuals, using one direction translation for each copy. -/
namespace Akita.StripFrame
open StripStep StripEnds NearComparison
variable {I : Type}

def half (a : ℤ) := (a-1)/2

structure Frame (ok : I → Prop) (y d : I → ℤ) (a b v L U : ℤ) : Prop where
  small : ∀ i, ok i → |2*y i|<a
  onto : ∀ r, |2*r|<a → ∃ i, ok i ∧ y i=r
  band : ∀ i, ok i → L ≤ d i ∧ d i ≤ U
  law : ∀ i, ok i → along b v (y i+half a) (d i)
  pin : ∀ i j, ok i → ok j → y i=y j → |y j|=half a → d i=d j

def live (a E e : ℤ) := ∃ h, mark a E h e

def extremal (a e y : ℤ) := e=0 ∨ 2*(y+e)=e*a

def run (a b v H K E e y t : ℤ) :=
  along b v (y+e) t ∧
  (∀ h, path b K t h → |h| ≤ 2*(b*K) ∧ edges a E h (y+e)) ∧
  (∀ h, |h| ≤ H → mark a E h e → extremal a e y →
    along b v (y+e) h → path b K t h)

/--
id: F4932
from: [I0696, I0697, F4894, F4895, F4897, F4931, E04929]
keywords: [extreme representative, strict interval, shifted endpoint, signed tie]

An accepted ordinate uses the ordinary bank or a copy at
its extreme. This holds even if interior witnesses overlap.
-/
theorem split (a E h r : ℤ) (ha : 0 < a) (ok : edges a E h r) :
    ∃ e, mark a E h e ∧ |2*(r-e)|<a ∧ extremal a e (r-e) := by
  unfold edges at ok
  unfold mark extremal
  by_cases l : 2*r= -a
  · exact ⟨-1,by omega,abs_lt.mpr (by omega),by norm_num; omega⟩
  by_cases u : 2*r=a
  · exact ⟨1,by omega,abs_lt.mpr (by omega),by norm_num; omega⟩
  exact ⟨0,Or.inl rfl,abs_lt.mpr (by omega),Or.inl rfl⟩

/--
id: F4933
from: [I0696, I0697, F4895, F4897, F4932, E04923, E04929]
keywords: [even numerator, enabled offsets, pinning, extreme residual]

At each active nonzero copy exactly one strict ordinate can
reach the outer boundary.
-/
theorem extreme (a E e : ℤ) (ha : 0 < a) (ne : e ≠ 0) (onCopy : live a E e) :
    ∃ r, |2*r|<a ∧ |r|=half a ∧ ∀ y, extremal a e y ↔ y=r := by
  obtain ⟨k,ok⟩ := onCopy
  unfold mark at ok
  have s : e= -1 ∨ e=1 := by omega
  have ev : a%2=0 := by omega
  unfold extremal half
  rcases s with rfl|rfl
  · exact ⟨-((a-1)/2),abs_lt.mpr (by omega),abs_of_nonpos (by omega) |>.trans
      (by omega),fun y => by norm_num; omega⟩
  · exact ⟨(a-1)/2,abs_lt.mpr (by omega),abs_of_nonneg (by omega),
      fun y => by norm_num; omega⟩

/--
id: F4934
from: [I0268, I0696, I0697, F4895, F4927, E04919, E04928, E04929]
keywords: [common direction translate, ordinary positions, exact compensation, strict core]

One row constant serves the entire strict bank.
-/
theorem ordinary (ok : I → Prop) (y d : I → ℤ) (a b v H K E L U : ℤ)
    (f : Frame ok y d a b v L U) (hb : 0 < b) (hh : 0 ≤ H)
    (room : 2*H+1+(U-L) ≤ b*K) :
    ∃ z, ∀ i, ok i → run a b v H K E 0 (y i) (z+d i) := by
  refine ⟨anchor b (v*(-half a)) (b-1-H-U),fun i hi => ?_⟩
  obtain ⟨al,toPath,cap⟩ := spread b K v H L U (-half a) (d i) _ hb hh room
    (f.band i hi) (f.law i hi)
  rw [show -half a+(y i+half a)=y i+0 by ring] at al toPath
  refine ⟨al,fun h hit => ⟨?_,?_⟩,fun h bd _ _ rep => toPath h bd rep⟩
  · have := cap h hit
    have := abs_nonneg h
    omega
  · exact (translated _ _ _ _ ((abs_nonneg _).trans_lt (f.small i hi))).mpr
      ⟨0,Or.inl rfl,by simpa using f.small i hi⟩

/--
id: F4935
from: [I0268, I0696, I0697, F4927, F4930, F4931, F4933, E04923, E04928, E04929]
keywords: [conditional endpoint, translated progression, direction variation, forced displacement]

At each copied extreme one additional row constant enforces
the endpoint sign. Non-extreme uses remain safe with only
one extra spread in the preliminary direction bound.
-/
theorem translatedEnd (ok : I → Prop) (y d : I → ℤ) (a b v H K E L U e : ℤ)
    (f : Frame ok y d a b v L U) (ha : 0 < a) (hb : 0 < b) (hh : 0 ≤ H)
    (room : 2*H+1+(U-L) ≤ b*K) (ne : e ≠ 0) (onCopy : live a E e) :
    ∃ z, ∀ i, ok i → run a b v H K E e (y i) (z+d i) := by
  obtain ⟨r,strict,mag,only⟩ := extreme a E e ha ne onCopy
  obtain ⟨j,jok,je⟩ := f.onto r strict
  have jb := f.band j jok
  have q : 2*H+1 ≤ b*K := by omega
  obtain ⟨t,al,cov,cap⟩ := endpoint b K v H (r+e) a E e hb hh q ne onCopy
  refine ⟨t-d j,fun i hi => ?_⟩
  have pin (u : extremal a e (y i)) : d i=d j :=
    f.pin i j hi jok (((only _).mp u).trans je.symm) (by rw [je,mag])
  have ib := f.band i hi
  have alj := f.law j jok
  rw [je] at alj
  have ali := f.law i hi
  have okShift : along b v (y i+e) (t-d j+d i) := by
    unfold along
    rw [show t-d j+d i-v*(y i+e) =
      (t-v*(r+e))-(d j-v*(r+half a))+(d i-v*(y i+half a)) by ring]
    exact dvd_add (dvd_sub al alj) ali
  refine ⟨okShift,?_,?_⟩
  · rintro h ⟨k,bk,eq⟩
    obtain ⟨bh,mh⟩ := cap (t+b*k) ⟨k,bk,rfl⟩
    rw [abs_le] at bh
    refine ⟨abs_le.mpr (by omega),StripEnds.copy a E e h _ (f.small i hi) onCopy ?_⟩
    intro tie
    have := pin (Or.inr tie)
    rwa [show h=t+b*k by omega]
  · intro h bd use ex rep
    rw [pin ex,sub_add_cancel]
    rw [(only _).mp ex] at rep
    exact cov h bd use rep

/--
id: F4936
from: [I0268, I0696, I0697, F4934, F4935, E04923, E04928, E04929]
keywords: [joint direction, constant per copy, arbitrary frame, three translates]

All shifts are fixed once per row. The index i is absent
from their choice.
-/
theorem shifts (ok : I → Prop) (y d : I → ℤ) (a b v H K E L U : ℤ)
    (f : Frame ok y d a b v L U) (ha : 0 < a) (hb : 0 < b) (hh : 0 ≤ H)
    (room : 2*H+1+(U-L) ≤ b*K) :
    ∃ z : ℤ → ℤ, ∀ e, live a E e → ∀ i, ok i →
      run a b v H K E e (y i) (z e+d i) := by
  have one (e : ℤ) : ∃ t, live a E e → ∀ i, ok i →
      run a b v H K E e (y i) (t+d i) := by
    by_cases active : live a E e
    · by_cases ne : e=0
      · subst e
        obtain ⟨z,h⟩ := ordinary ok y d a b v H K E L U f hb hh room
        exact ⟨z,fun _ => h⟩
      obtain ⟨z,h⟩ := translatedEnd ok y d a b v H K E L U e f ha hb hh room ne active
      exact ⟨z,fun _ => h⟩
    exact ⟨0,fun bad => (active bad).elim⟩
  exact ⟨fun e => Classical.choose (one e),fun e => Classical.choose_spec (one e)⟩

end Akita.StripFrame
