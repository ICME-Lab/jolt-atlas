import Akita.BoxPrice

/-! I0704. A common clipped quotient suffices even at widths
where no affine projection of independent words can work. -/
namespace Akita.TernaryPrice
open BoxPrice LongerWord LongerInterval MidpointBox
open SharedDivisor (low)

def dict (P : ℕ) (_ : Fin 1) (s : ℤ) : ZMod P := f 21844 3 s
def size (d : ℤ) : ℕ := if 65535 ∣ d-1 then 0 else 1

/--
id: F5122
from: [I0703, I0704, F5108, F5113, F5118, E04997, E05006]
keywords: [single quotient, ordinary word, linear output, arbitrary characteristic]

Use the very same function across all widths. No inverse or
large modulus is needed for this direction.
-/
theorem upper (P : ℕ) (d : ℤ) (lo : 109222≤d) (hi : d≤3340646626) :
    covers 65536 d (dict P) := by
  obtain ⟨c,r,_,_,im⟩ := ternary.1 d lo hi
  let start (i : ℤ) := c*f 21844 3 i+r*g 21844 3 i
  refine ⟨fun x => start (x 0)+x 1,fun y => ?_,?_⟩
  · rw [← im]
    constructor
    · rintro ⟨x,h,rfl⟩
      refine ⟨x 0,h 0,?_⟩
      rw [show start (x 0)+x 1-c*f 21844 3 (x 0)-r*g 21844 3 (x 0)=x 1 by
        unfold start; ring]
      exact h 1
    · rintro ⟨i,l,v⟩
      refine ⟨![i,y-start i],?_,?_⟩
      · intro j
        fin_cases j
        · exact l
        · change low 65536 (y-start i)
          rwa [show y-start i=y-c*f 21844 3 i-r*g 21844 3 i by unfold start; ring]
      · change start i+(y-start i)=y
        ring
  · refine ⟨0,![r,1],![(fun _ => c-3*(r:ZMod P)),(fun _ => 0)],fun x _ => ?_⟩
    simp [Fin.sum_univ_two,start,dict,g]
    ring

/--
id: F5123
from: [I0514, I0703, I0704, F5119, F5121, F5122, E05003, E05006]
keywords: [least size, pointwise price, exact divisibility, scalar residual]

The extra-function price for a single width is zero or one
according to the divisibility of the diameter.
-/
theorem price (P : ℕ) (d : ℤ) (lo : 109222≤d) (hi : d≤3340646626)
    (room : 2*(d-1)<P) :
    IsLeast {n : ℕ | ∃ T : Fin n → ℤ → ZMod P, covers 65536 d T} (size d) := by
  have raw (T : Fin 0 → ℤ → ZMod P) : covers 65536 d T ↔ 65535 ∣ d-1 :=
    criterion (by decide) (by omega) (by omega) room T
  unfold size
  split
  · rename_i h
    let T := fun (_ : Fin 0) (_ : ℤ) => (0:ZMod P)
    exact ⟨⟨T,(raw T).mpr h⟩,fun _ _ => Nat.zero_le _⟩
  · rename_i h
    refine ⟨⟨_,upper P d lo hi⟩,?_⟩
    rintro n ⟨T,t⟩
    cases n with
    | zero => exact (h ((raw T).mp t)).elim
    | succ => omega

/--
id: F5124
from: [I0514, I0695, I0703, I0704, F3464, F5120, F5122, F5123, E05006]
keywords: [one common function, normalization band, independent low word, fixed alphabet]

The common scalar price on the intended band is exactly one.
This counts a decoder of the residual, without a predecessor.
-/
theorem common :
    let P : ℕ := 2^64-59
    IsLeast {n : ℕ | ∃ T : Fin n → ℤ → ZMod P, ∀ d : ℤ,
      720995226≤d → d<805224406 → covers 65536 d T} 1 := by
  dsimp only
  refine ⟨⟨_,fun d a b => upper _ d (by omega) (by omega)⟩,?_⟩
  rintro n ⟨T,t⟩
  cases n with
  | zero =>
    obtain ⟨f,h,r⟩ := t (65536*11600) (by decide) (by decide)
    exact (multiples (k:=11600) (by decide) (by decide) T h r).elim
  | succ => omega

end Akita.TernaryPrice
