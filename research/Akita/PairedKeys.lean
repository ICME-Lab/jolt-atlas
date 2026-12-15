import Akita.AffineLookup

/-! I0341. Pair roots as in Akita's range test. Lift an arbitrary
weighted function of the original field element through a single
late histogram on representatives, using both linear moments. -/
namespace Akita.PairedKeys
open Finset DirectBins AffineLookup
noncomputable section
variable {F I J K : Type*} [Field F]

def key (C x : F) := x*(C-x)

/--
id: F2382
from: [I0341, F0109, E02594, E02595]
keywords: [paired roots, field preimage, involution, quadratic key]

The entire field preimage is the reflected pair, with a single
point at a possible fixed point.
-/
theorem fiber (C x y : F) : key C x = key C y ↔ x=y ∨ x=C-y := by
  have k : key C x - key C y = (x-y)*(C-y-x) := by unfold key; ring
  rw [← sub_eq_zero,k,mul_eq_zero,sub_eq_zero,sub_eq_zero,eq_comm (a:=C-y)]

variable [DecidableEq F]

def keys (F : Type*) [Field F] [DecidableEq F] (C : ℕ) : Finset F :=
  (range (C/2+1)).image fun i : ℕ => key (C:F) (i:F)

/--
id: F2383
from: [I0341, F2382, E02594]
keywords: [interval, paired alphabet, field membership, untrusted key]

Membership holds exactly for one of the original integers, including
a singleton midpoint if the alphabet has odd size.
-/
theorem covers (C : ℕ) (x : F) :
    key (C:F) x ∈ keys F C ↔ ∃ i : ℕ, i ≤ C ∧ x = i := by
  simp only [keys,mem_image,mem_range]
  constructor
  · rintro ⟨i,hi,e⟩
    rcases (fiber _ _ _).mp e.symm with h|h
    · exact ⟨i,by omega,h⟩
    · exact ⟨C-i,by omega,by rw [Nat.cast_sub (by omega),h]⟩
  · rintro ⟨i,hi,rfl⟩
    by_cases h : i≤C/2
    · exact ⟨i,by omega,rfl⟩
    · exact ⟨C-i,by omega,(fiber _ _ _).mpr (.inr (Nat.cast_sub hi))⟩

/--
id: F2384
from: [I0341, F2382, E02594]
keywords: [exact table size, paired range, characteristic, injection]

Below the characteristic all chosen representatives are distinct.
-/
theorem count (F : Type*) [Field F] [DecidableEq F] {C p : ℕ} [CharP F p]
    (small : C<p) : (keys F C).card=C/2+1 := by
  have inj (i j : ℕ) (hi : i≤C) (hj : j≤C) (h : (i:F)=j) : i=j := by
    have t := (CharP.natCast_eq_natCast F p).mp h
    unfold Nat.ModEq at t
    rwa [Nat.mod_eq_of_lt (hi.trans_lt small),Nat.mod_eq_of_lt (hj.trans_lt small)] at t
  unfold keys
  rw [card_image_iff.mpr,card_range]
  intro i hi j hj h
  simp only [mem_coe,mem_range] at hi hj
  rcases (fiber _ _ _).mp h with e|e
  · exact inj i j (by omega) (by omega) e
  · rw [← Nat.cast_sub (show j≤C by omega)] at e
    have := inj i (C-j) (by omega) (by omega) e
    omega

omit [DecidableEq F] in
/--
id: F2385
from: [I0341, F0110, F2382, E02594, E02595]
keywords: [pair interpolation, asymmetric label, singleton, linear moment]

An arbitrary output has an affine formula on each pair. At a fixed
point the slope can be set to zero.
-/
theorem line (C x a : F) (f : F → F) (same : key C x=key C a) :
    f x=f a + (x-a)*((f (C-a)-f a)/(C-a-a)) := by
  rcases (fiber _ _ _).mp same with h|h
  · simp [h]
  · rw [h]
    by_cases z : C-a=a
    · simp [z]
    · rw [mul_div_cancel₀ _ (sub_ne_zero.mpr z)]
      ring

def slope (C : F) (f : F → F) (t : F) :=
  let a := Function.invFun (key C) t
  (f (C-a)-f a)/(C-a-a)

def parts (C : F) (f : K → F → F) (k : K × Bool) (t : F) :=
  let a := Function.invFun (key C) t
  let v := slope C (f k.1) t
  if k.2 then v else f k.1 a-a*v

def weights (x : I → F) (w : J → I → F) (j : J × Bool) (i : I) :=
  if j.2 then x i*w j.1 i else w j.1 i

omit [DecidableEq F] in
/--
id: F2386
from: [I0341, F2385, E02594]
keywords: [weighted lookup, reflected key, affine recovery, diagonal]

The sum of the diagonal entries of the expanded matrix recovers
each original target without disclosing a branch bit.
-/
theorem recover (C : F) (s : Finset I) (x : I → F) (w : J → I → F)
    (f : K → F → F) (k : K) (j : J) :
    read s x (w j) (f k) =
      read s (key C ∘ x) (weights x w (j,false)) (parts C f (k,false)) +
      read s (key C ∘ x) (weights x w (j,true)) (parts C f (k,true)) := by
  unfold AffineLookup.read dot
  rw [← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  have h := line C (x i) (Function.invFun (key C) (key C (x i))) (f k)
    (Function.invFun_eq ⟨x i,rfl⟩).symm
  simp only [Function.comp_apply,parts,slope,weights,Bool.false_eq_true,↓reduceIte]
  rw [h]
  ring

variable [Fintype F] [Fintype J] [DecidableEq J] {p : ℕ} [CharP F p]

/--
id: F2387
from: [I0341, F1967, F2383, F2384, F2386, E02594, E02595]
keywords: [affine projection, guard, reflected histogram, independent poles, soundness]

The fixed-prefix comparison cost uses only half as many table
entries rounded up. The adaptive table must precede both poles.
-/
theorem risk (C : ℕ) (smallC : C<p) (s : Finset I) (small : s.card<p)
    (x : I → F) (w : J → I → F) (g : J) (unit : ∀ i ∈ s, w g i=1)
    (f : K → F → F) (t : K × Bool → J × Bool → F)
    (bad : (∃ i ∈ s, ¬∃ n : ℕ, n≤C ∧ x i=n) ∨
      ∃ k j, t (k,false) (j,false) + t (k,true) (j,true) ≠ read s x (w j) (f k))
    (c : (J × Bool → F) → F → F)
    (a : Finset ((J × Bool → F) × F × F))
    (table : ∀ z ∈ a, ∀ l, DirectBins.fold z.1 0 (t l) =
      dot (keys F C) (c z.1) (parts (C:F) f l))
    (poles : ∀ z ∈ a, ColumnLookup.passes s (key (C:F) ∘ x)
      (column (fun _ => 0) z.1 (weights x w)) (keys F C) (c z.1) z.2.1 ∧
      ColumnLookup.passes s (key (C:F) ∘ x)
      (column (fun _ => 0) z.1 (weights x w)) (keys F C) (c z.1) z.2.2) :
    Suffix.bound (Suffix.Q F*Suffix.Q F)
      (Suffix.Q F+(s.card+(C/2+1)-1)*(s.card+(C/2+1)-1)) a := by
  rw [← count F smallC]
  apply AffineLookup.risk s (keys F C) (key (C:F) ∘ x) (fun _ => 0) (weights x w)
    (g,false) (fun i hi => unit i hi) small (parts (C:F) f) (fun _ => 0) t _ c a table poles
  rcases bad with ⟨i,hi,h⟩|⟨k,j,h⟩
  · exact Or.inl ⟨i,hi,fun e => h ((covers C (x i)).mp e)⟩
  · rw [recover (C:F)] at h
    by_cases z : t (k,false) (j,false) =
        read s (key (C:F) ∘ x) (weights x w (j,false)) (parts (C:F) f (k,false))
    · refine .inr ⟨(k,true),.inr ⟨(j,true),fun e => h ?_⟩⟩
      exact congrArg₂ (·+·) z e
    · exact .inr ⟨(k,false),.inr ⟨(j,false),z⟩⟩

end
end Akita.PairedKeys
