import Akita.ReadingClasses
import Mathlib.Data.Int.ModEq

/-! I0665. Fix all side information before applying a fiber criterion.
The decoder sees only the listed residues. -/
namespace Akita.ResidueQueries
open Function

variable {X A I Q Y Z : Type*}

/--
id: F4551
from: [I0665, F4521, E04724]
keywords: [residue separation, arbitrary support, channel selection, difference set, side information]

Every pair that differs in a required answer and has the same prior
must have a difference missed by at least one selected divisor.
The channels need not be coprime.
-/
theorem separate (z : X → ℤ) (prior : X → A) (m : I → ℤ)
    (read : Q → X → Y) (label : X → Z)
    (same : ∀ x y, (∀ q, read q x = read q y) ↔ label x = label y) :
    (∀ q, FactorsThrough (read q) (fun x => (prior x, fun i => z x % m i))) ↔
      ∀ x y, prior x = prior y → label x ≠ label y → ∃ i, ¬ m i ∣ z y-z x := by
  rw [ReadingClasses.sufficient _ _ _ same]
  constructor
  · intro ok x y hp ne
    by_contra! h
    exact ne (ok (Prod.ext hp (funext fun i => Int.modEq_of_dvd (h i))))
  · intro hit x y h
    by_contra ne
    obtain ⟨i,miss⟩ := hit x y (congrArg Prod.fst h) ne
    exact miss (Int.modEq_iff_dvd.mp (congrFun (congrArg Prod.snd h) i))

def exactOn (L U : ℤ) (answer : ℤ → Y) (state : ℤ → A) :=
  ∀ x y : ℤ, L ≤ x ∧ x ≤ U → L ≤ y ∧ y ≤ U → state x = state y → answer x = answer y

/--
id: F4552
from: [I0665, F4543, E04724]
keywords: [convex fiber, residue window, complete interval, monotone answer, rounding threshold]

If equal answers at two points force the same answer between them,
even a nonconstant binary answer requires the entire window.
-/
theorem window (L U P : ℤ) (hp : 0 < P) (f : ℤ → Y)
    (flat : ∀ a b c, L ≤ a → a ≤ b → b ≤ c → c ≤ U → f a = f c → f a = f b) :
    exactOn L U f (fun x => x % P) ↔ U-L < P ∨ f L = f U := by
  constructor
  · intro ok
    by_cases width : U-L < P
    · exact Or.inl width
    right
    have eq : f L = f (L+P) := ok _ _ (by omega) (by omega) (by simp)
    let t := (U-L)%P
    have ht : 0 ≤ t := Int.emod_nonneg _ hp.ne'
    have lt : t < P := Int.emod_lt_of_pos _ hp
    have hit : (L+t)%P = U%P := by
      dsimp [t]
      rw [Int.add_emod_emod,add_sub_cancel]
    exact (flat L (L+t) (L+P) le_rfl (by omega) (by omega) (by omega) eq).trans
      (ok _ _ (by omega) (by omega) hit)
  · rintro (width|eq) x y hx hy he
    · have sub : y-x = 0 := Int.eq_zero_of_dvd_of_natAbs_lt_natAbs
        (Int.modEq_iff_dvd.mp he) (by omega)
      exact congrArg f (by omega)
    · exact (flat L x U le_rfl hx.1 hx.2 le_rfl eq).symm.trans
        (flat L y U le_rfl hy.1 hy.2 le_rfl eq)

/--
id: F4553
from: [I0665, E04724]
keywords: [effective modulus, arithmetic progression, residue alias, common divisor]

Cancellation on the progression loses exactly the gcd part.
-/
theorem stride (P g b x y : ℤ) (hp : 0 < P) :
    (b+g*x)%P = (b+g*y)%P ↔ x%(P/Int.gcd P g) = y%(P/Int.gcd P g) := by
  change b+g*x ≡ b+g*y [ZMOD P] ↔ x ≡ y [ZMOD P/Int.gcd P g]
  constructor
  · intro h
    exact Int.ModEq.cancel_left_div_gcd hp (Int.ModEq.add_left_cancel' b h)
  · intro h
    have e := h.mul_left' (c := (Int.gcd P g : ℤ))
    rw [Int.mul_ediv_cancel' (Int.gcd_dvd_left P g)] at e
    obtain ⟨k,hk⟩ := Int.gcd_dvd_right P g
    apply Int.ModEq.add_left
    rw [hk,mul_comm _ k,mul_assoc,mul_assoc]
    exact e.mul_left k

/--
id: F4554
from: [I0665, F4552, F4553, E04724]
keywords: [arithmetic progression, monotone decoder, side information, sharp CRT window]

The effective window counts progression steps. The answer is
expressed as a function of the index, including any fixed bias.
-/
theorem progression [PartialOrder Y] (L U P g b : ℤ) (hp : 0 < P)
    (f : ℤ → Y) (mono : Monotone f) :
    exactOn L U f (fun u => (b+g*u)%P) ↔
      U-L < P/Int.gcd P g ∨ f L = f U := by
  have pos := Int.ediv_pos_of_pos_of_dvd hp (Int.natCast_nonneg _) (Int.gcd_dvd_left P g)
  rw [← window L U _ pos f (fun a t c _ at' tc _ eq =>
    le_antisymm (mono at') ((mono tc).trans_eq eq.symm))]
  unfold exactOn
  simp only [stride _ _ _ _ _ hp]

/--
id: F4555
from: [I0665, F4523, F4554, E04724]
keywords: [all shifted quotients, reachable threshold, progression, residue channels]

Either no permitted threshold crosses the support or every index
must be determined. The family can be known only after encoding.
-/
theorem thresholds (L U P g b : ℤ) (hp : 0 < P) (hg : 0 ≤ g) (live : L ≤ U)
    (a d : Q → ℤ) (hd : ∀ q, 0 < d q) :
    exactOn L U (fun i q => ReadingClasses.readAt a d q (b+g*i))
        (fun i => (b+g*i)%P) ↔
      U-L < P/Int.gcd P g ∨
        ¬ ∃ t, ReadingClasses.reachable a d t ∧ b+g*L < t ∧ t ≤ b+g*U := by
  have mono : Monotone (fun i q => ReadingClasses.readAt a d q (b+g*i)) := by
    intro x y xy q
    apply Int.ediv_le_ediv (hd q)
    gcongr
  rw [progression L U P g b hp _ mono]
  apply or_congr Iff.rfl
  rw [funext_iff,ReadingClasses.cuts _ _ hd]
  have ord : b+g*L ≤ b+g*U := by gcongr
  constructor
  · rintro ok ⟨t,hit,lo,hi⟩
    exact (not_le.mpr lo) ((ok t hit).mpr hi)
  · intro none t hit
    exact ⟨fun le => le.trans ord,fun le => le_of_not_gt fun gt => none ⟨t,hit,gt,le⟩⟩

end Akita.ResidueQueries
