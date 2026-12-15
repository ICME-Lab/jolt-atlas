import Akita.CubicKeys

/-! I0344. Classify the first quadratic and rule out folding its
image again by another quadratic on an exact interval. -/
namespace Akita.SecondPair
open Finset PairedKeys CubicKeys
noncomputable section
variable {F : Type*} [Field F] {C p : ℕ}

def val (C i : ℕ) := i*(C-i)
def peak (C : ℕ) := val C (C/2)
def quad (a b c x : F) := a*x^2+b*x+c

/--
id: F2403
from: [I0344, F2382, E02602]
keywords: [reflected alphabet, quadratic normalization, extension coefficients]

Every genuine quadratic has the reflected form after an affine
output change.
-/
theorem normal (a b c x : F) (nz : a≠0) :
    quad a b c x=c-a*key (-b/a) x := by
  unfold quad key
  field_simp
  ring

/--
id: F2404
from: [I0344, E02602]
keywords: [integer parabola, first gap, maximum, last gap]

The integer image starts with a large gap. At the other end
the last gap is either one or two.
-/
theorem gaps (wide : 4≤C) :
    (∀ i, i≤C → val C i ≤ peak C ∧ (val C i=0 ∨ C-1 ≤ val C i)) ∧
    val C (C/2-1)<peak C ∧ peak C ≤ val C (C/2-1)+2 := by
  have mono (i j : ℕ) (h : i≤j) (k : i+j≤C) : val C i≤val C j := by
    have hi : i≤C := by omega
    have hj : j≤C := by omega
    unfold val
    zify [hi,hj]
    nlinarith [mul_nonneg (show (0:ℤ)≤j-i by omega) (show (0:ℤ)≤C-i-j by omega)]
  constructor
  · intro i hi
    constructor
    · by_cases l : i≤C/2
      · exact mono _ _ l (by omega)
      · have h := mono (C-i) (C/2) (by omega) (by omega)
        unfold peak val at *
        rwa [Nat.sub_sub_self hi,mul_comm (C-i)] at h
    · by_cases k : i=0 ∨ i=C
      · rcases k with rfl|rfl <;> simp [val]
      exact .inr (by simpa [val] using mono 1 i (by omega) (by omega))
  · let m := C/2
    have a : val C (m-1)+C+1=val C m+2*m := by
      have hm : m≤C := by unfold m; omega
      have h1 : 1≤m := by unfold m; omega
      have h2 : m-1≤C := by omega
      unfold val
      zify [hm,h1,h2]
      ring
    unfold peak
    unfold m at a
    omega

/--
id: F2405
from: [I0344, F2404, E02602]
keywords: [asymmetric support, arithmetic gap, second reflection]

No integer reflection preserves the entire parabolic image.
-/
theorem mismatch (wide : 4≤C) (r : ℕ)
    (symm : ∀ i, i≤C → ∃ j, j≤C ∧ val C i+val C j=r) : False := by
  obtain ⟨all,lo,hi⟩ := gaps wide
  obtain ⟨u,hu,eu⟩ := symm 0 (by omega)
  obtain ⟨v,hv,ev⟩ := symm (C/2) (by omega)
  obtain ⟨w,hw,ew⟩ := symm (C/2-1) (by omega)
  have top := (all u hu).1
  have bot := (all w hw).2
  have z : val C 0=0 := by simp [val]
  change peak C + val C v = r at ev
  omega

variable [CharP F p]

/--
id: F2406
from: [I0344, F2382, F2403, E02602]
keywords: [endpoint constraints, closed preimage, inner quadratic, uniqueness]

Any later test seeing only an inner quadratic forces the center
of its reflection to be the actual interval endpoint parameter.
-/
theorem center (a b c : F) (nz : a≠0) (small : 2*C<p) (test : F → Prop)
    (ok : ∀ x, test (quad a b c x) ↔ inside C x) : -b/a=(C:F) := by
  let T := -b/a
  have paired (x : F) (h : inside C x) : inside C (T-x) := by
    apply (ok _).mp
    have e : key T (T-x)=key T x := (fiber _ _ _).mpr (.inr rfl)
    have k := (ok _).mpr h
    rw [normal _ _ _ _ nz] at k ⊢
    change test (c-a*key T (T-x))
    rwa [e]
  obtain ⟨i,hi,ei⟩ := paired 0 ⟨0,by omega,by simp⟩
  obtain ⟨j,hj,ej⟩ := paired C ⟨C,le_rfl,rfl⟩
  rw [sub_zero] at ei
  have eq : (i:F)=(↑(j+C):F) := by rw [← ei,Nat.cast_add,← ej]; ring
  have g := ((CharP.natCast_eq_natCast F p).mp eq).eq_of_lt_of_lt (by omega) (by omega)
  change T=(C:F)
  rw [ei,show i=C by omega]

variable [Fintype F]

/--
id: F2407
from: [I0344, F2400, E02602]
keywords: [quadratic extension, Frobenius fixed, reachability, reflected target]

All targets in the prime field have a field preimage under
the paired quadratic in an odd quadratic extension.
-/
theorem reaches (odd : p≠2) (size : Fintype.card F=p^2) (C : ℕ) (t : F)
    (fix : t^p=t) : ∃ x : F, key (C:F) x=t := by
  letI : Fact p.Prime := ⟨CharP.char_is_prime F p⟩
  rw [← frobenius_def] at fix
  have f4 : frobenius F p (4:F) = 4 := by simpa using map_natCast (frobenius F p) 4
  have sq := square odd size ((C:F)^2-4*t) (by rw [← frobenius_def]; simp [f4,fix])
  obtain ⟨d,e⟩ := (isSquare_iff_exists_sq _).mp sq
  have two : (2:F)≠0 := by
    have g := (CharP.char_is_prime F p).two_le
    norm_cast
    exact (CharP.cast_eq_zero_iff F p 2).not.mpr (Nat.not_dvd_of_pos_of_lt (by decide) (by omega))
  refine ⟨(C+d)/2,?_⟩
  unfold key
  field_simp
  linear_combination e

/--
id: F2408
from: [I0344, F2404, F2405, F2407, E02602]
keywords: [reflection obstruction, image set, modular lift, two quadratics]

A field reflection preserving membership after the inner key
cannot have its center parameter in the prime subfield.
-/
theorem noMirror (wide : 4≤C) (small : 2*C<p) (limit : 2*peak C<p)
    (size : Fintype.card F=p^2) (test : F → Prop)
    (ok : ∀ x, test (key (C:F) x) ↔ inside C x)
    (T : F) (fix : T^p=T) (symm : ∀ y, test y → test (T-y)) : False := by
  letI : Fact p.Prime := ⟨CharP.char_is_prime F p⟩
  rw [← frobenius_def] at fix
  have all (i : ℕ) (hi : i≤C) : ∃ j : ℕ, j≤C ∧ (↑(val C i+val C j):F)=T := by
    obtain ⟨x,hx⟩ := reaches (by omega) size C (T-key (C:F) i)
      (by rw [← frobenius_def]; simp [key,fix])
    have h := symm _ ((ok i).mpr ⟨i,hi,rfl⟩)
    rw [← hx] at h
    obtain ⟨j,hj,rfl⟩ := (ok x).mp h
    refine ⟨j,hj,?_⟩
    unfold val
    rw [Nat.cast_add,Nat.cast_mul,Nat.cast_mul,Nat.cast_sub hi,Nat.cast_sub hj]
    unfold key at hx
    linear_combination hx
  obtain ⟨j,hj,e⟩ := all 0 (by omega)
  apply mismatch wide (val C 0+val C j)
  intro i hi
  obtain ⟨k,hk,g⟩ := all i hi
  refine ⟨k,hk,?_⟩
  have m (z : ℕ) (l : z≤C) := ((gaps wide).1 z l).1
  exact ((CharP.natCast_eq_natCast F p).mp (g.trans e.symm)).eq_of_lt_of_lt
    (by have := m i hi; have := m k hk; omega)
    (by have := m 0 (by omega); have := m j hj; omega)

variable [DecidableEq F]

/--
id: F2409
from: [I0344, F2382, F2384, F2403, F2408, E02602]
keywords: [second quadratic, interval lookup, irreducible table size]

No second quadratic merges two different entries of the first
paired table while preserving exact membership on the whole field.
-/
theorem outer (a b c : F) (nz : a≠0) (D : Finset F)
    (wide : 4≤C) (small : 2*C<p) (limit : 2*peak C<p)
    (size : Fintype.card F=p^2)
    (ok : ∀ x, quad a b c (key (C:F) x) ∈ D ↔ inside C x) :
    C/2+1≤D.card := by
  letI : Fact p.Prime := ⟨CharP.char_is_prime F p⟩
  have valid (x : F) (hx : x∈keys F C) :
      quad a b c x ∈ D ∧ frobenius F p x=x := by
    obtain ⟨i,hi,rfl⟩ := mem_image.mp hx
    exact ⟨(ok i).mpr ⟨i,by have := mem_range.mp hi; omega,rfl⟩,by simp [key]⟩
  have inj : Set.InjOn (quad a b c) ↑(keys F C) := by
    intro x hx y hy e
    by_contra bad
    let T := -b/a
    have k : key T x=key T y := by
      rw [normal _ _ _ _ nz,normal _ _ _ _ nz,sub_right_inj] at e
      exact mul_left_cancel₀ nz e
    have r := ((fiber _ _ _).mp k).resolve_left bad
    refine noMirror wide small limit size (fun z => quad a b c z ∈ D) ok T ?_ ?_
    · have eq : T=x+y := by rw [r]; ring
      rw [← frobenius_def,eq,map_add,(valid x hx).2,(valid y hy).2]
    · intro z h
      have q : key T (T-z)=key T z := (fiber _ _ _).mpr (.inr rfl)
      change quad a b c (T-z) ∈ D
      rw [normal _ _ _ _ nz] at h ⊢
      exact q ▸ h
  have sub : (keys F C).image (quad a b c) ⊆ D := by
    intro x hx
    obtain ⟨y,hy,rfl⟩ := mem_image.mp hx
    exact (valid y hy).1
  have h := card_le_card sub
  rwa [card_image_iff.mpr inj,count F (show C<p by omega)] at h

/--
id: F2410
from: [I0344, F2403, F2406, F2409, E02602]
keywords: [quadratic composition, lookup compression, exact minimum, admissible interval]

Even choosing both quadratics freely in the extension gives
no smaller dictionary than the single reflected construction.
-/
theorem twice (a b c d e f : F) (na : a≠0) (nd : d≠0) (D : Finset F)
    (wide : 4≤C) (small : 2*C<p) (limit : 2*peak C<p)
    (size : Fintype.card F=p^2)
    (ok : ∀ x, quad d e f (quad a b c x) ∈ D ↔ inside C x) :
    C/2+1≤D.card := by
  have eq := center a b c na small (fun z => quad d e f z ∈ D) ok
  apply outer (d*a^2) (-a*(2*d*c+e)) (d*c^2+e*c+f) (mul_ne_zero nd (pow_ne_zero 2 na))
    D wide small limit size
  intro x
  have h : quad d e f (quad a b c x) =
      quad (d*a^2) (-a*(2*d*c+e)) (d*c^2+e*c+f) (key (C:F) x) := by
    rw [normal a b c x na,eq]
    unfold quad
    ring
  rw [← h,ok]

end
end Akita.SecondPair
