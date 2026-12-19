import Akita.Q4WitnessShape

/-! I0811. Direct response norm checks at two stages and the
clear terminal. This concerns integer interpretation only. -/
namespace Akita.Q4NormBound
open Q4Carriers Q4Anchor Q4Field Finset
open scoped Q4Field
noncomputable section
set_option maxRecDepth 4096
set_option exponentiation.threshold 2048

def envelope (r : ℕ) := 4*((8^r-1)/7)
def cap (g : Group) := width g * envelope g.response ^ 2
def checks : List (Group × ℕ) := [(e,95976275),(f,66734028),(t,50972725)]

/--
id: F6701
from: [I0811, F6592, F6693]
keywords: [balanced digit envelope, radix eight, negative binary, scan alphabet]

Opening and quotient digits cover the modulus. The signed
digit set contains the two compression digits. The recursive
integer bound uses the full scanned alphabet.
-/
theorem digits :
    8^21<RoundTie.P ∧ RoundTie.P<8^22 ∧
    2^63<RoundTie.P ∧ RoundTie.P<2^64 ∧
    digit 8 (-1) ∧ digit 8 0 ∧
    (∀ z, digit 8 z → |z|≤4) ∧
    ((∑ i ∈ range 3, 8^i*4)=envelope 3) ∧
    ((∑ i ∈ range 4, 8^i*4)=envelope 4) := by
  refine ⟨by decide,by decide,by decide,by decide,?_,?_,?_,?_,?_⟩
  · unfold digit
    decide
  · unfold digit
    decide
  · intro z h
    rw [abs_le]
    unfold digit at h
    omega
  · norm_num [sum_range_succ,envelope]
  · norm_num [sum_range_succ,envelope]

/--
id: F6702
from: [I0811, F6693, F6698, F6701]
keywords: [integer squared norm, direct certificate, physical length, terminal response]

The complete direct vector has 32768 coordinates. Both
sides of (85) have nonnegative lifts below the prime.
-/
theorem limits :
    checks.map (fun p => cap p.1)=[179424460800,2793930752,2793930752] ∧
    (∀ p ∈ checks, width p.1=32768 ∧ (p.1.response=3 ∨ p.1.response=4) ∧
      cap p.1<RoundTie.P ∧ p.2<RoundTie.P) := by
  have u : checks.all (fun p => decide (width p.1=32768 ∧
      (p.1.response=3 ∨ p.1.response=4) ∧ cap p.1<RoundTie.P ∧ p.2<RoundTie.P))=true := by decide
  exact ⟨by decide,by simpa only [List.all_eq_true,decide_eq_true_eq] using u⟩

def lift (r : ℕ) (v : ℕ → ℤ) := ∑ i ∈ range r, (8:ℤ)^i*v i

/--
id: F6703
from: [I0811, F6701, F6702]
keywords: [response coefficient, digit map, arbitrary signed vector, absolute envelope]

Every represented integer uses all of its digits even when
the digit vector was selected without a norm guarantee.
-/
theorem bound (r : ℕ) (hr : r=3 ∨ r=4) (v : ℕ → ℤ)
    (h : ∀ i<r, digit 8 (v i)) : |lift r v|≤(envelope r:ℤ) := by
  have eq : (∑ i ∈ range r, 8^i*4)=envelope r := by
    rcases hr with rfl|rfl
    · exact digits.2.2.2.2.2.2.2.1
    exact digits.2.2.2.2.2.2.2.2
  rw [← eq,Nat.cast_sum]
  refine le_trans (Finset.abs_sum_le_sum_abs _ _) (sum_le_sum ?_)
  intro i hi
  rw [abs_mul,abs_of_nonneg (by positivity : (0:ℤ)≤8^i)]
  push_cast
  exact mul_le_mul_of_nonneg_left (digits.2.2.2.2.2.2.1 _ (h i (mem_range.mp hi))) (by positivity)

/--
id: F6704
from: [I0811, F6702, F6703]
keywords: [integer lifting, canonical norm report, full response, equality in base field]

A public norm in the allowed interval and a field equality
recover the integer sum for each of the three profiles.
-/
theorem exactNorm (p : Group × ℕ) (hp : p ∈ checks) (z : Fin (width p.1) → ℕ → ℤ)
    (h : ∀ i j, j<p.1.response → digit 8 (z i j)) (u : ℕ) (hu : u≤p.2)
    (q : (↑(∑ i, (lift p.1.response (z i))^2) : Base)=(u:Base)) :
    (∑ i, (lift p.1.response (z i))^2)=(u:ℤ) := by
  obtain ⟨_,r,l,t⟩ := limits.2 p hp
  have le : (∑ i, (lift p.1.response (z i))^2)≤(cap p.1:ℤ) := by
    calc
      _ ≤ ∑ _i : Fin (width p.1), (envelope p.1.response : ℤ)^2 := by
        apply sum_le_sum
        intro i _
        rw [← sq_abs]
        exact pow_le_pow_left₀ (abs_nonneg _) (bound _ r _ (h i)) _
      _ = _ := by simp [cap]
  have nn : 0≤∑ i, (lift p.1.response (z i))^2 := sum_nonneg fun _ _ => sq_nonneg _
  have lt := le.trans_lt (Int.ofNat_lt.mpr l)
  have hx := congrArg ZMod.val q
  rw [ZMod.val_natCast_of_lt (hu.trans_lt t)] at hx
  have hz := congrArg (fun n : ℕ => (n:ℤ)) hx
  dsimp only at hz
  rw [ZMod.val_intCast,Int.emod_eq_of_lt nn lt] at hz
  exact hz

end
end Akita.Q4NormBound
