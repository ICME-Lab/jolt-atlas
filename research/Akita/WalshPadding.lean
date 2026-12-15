import Akita.WalshDistance

/-! I0319. Systematic integer corrections for exact dyadic division
after a Walsh transform. The converse concerns binary information. -/
namespace Akita.WalshPadding
open Finset Fintype WalshDistance
noncomputable section
variable {n h : ℕ}

def bits (i : Cube n) := ∑ k, if i k then 1 else (0:ℕ)
abbrev Free (n h : ℕ) := {i : Cube n // h ≤ bits i}
def good (h : ℕ) (v : Cube n → ℤ) := ∀ i, (2:ℤ)^h ∣ H v i
def rad : ℕ → ℤ
  | 0 => 0
  | k+1 => 2^k

private theorem splitBits (b : Bool) (i : Cube n) :
    bits (head n (b,i)) = bits i + (if b then 1 else 0) := by
  simp [bits,head,Fin.sum_univ_succ,add_comm]

private theorem hadd (v w : Cube n → ℤ) : H (v+w) = H v + H w := by
  ext; simp [H,VisibleComponent.code,mul_add,sum_add_distrib]

private theorem hsub (v w : Cube n → ℤ) : H (v-w) = H v - H w := by
  ext; simp [H,VisibleComponent.code,mul_sub,sum_sub_distrib]

private theorem oddHalf (a b : ℤ) :
    ((2:ℤ)^(h+1) ∣ a+b ∧ (2:ℤ)^(h+1) ∣ a-b) ↔
      2^h ∣ b ∧ (2:ℤ)^(h+1) ∣ a+b := by
  rw [pow_succ']
  constructor
  · rintro ⟨u,v⟩
    have d := dvd_sub u v
    rw [show a+b-(a-b)=2*b by ring] at d
    exact ⟨(mul_dvd_mul_iff_left (by norm_num : (2:ℤ) ≠ 0)).mp d,u⟩
  · rintro ⟨u,v⟩
    refine ⟨v,?_⟩
    rw [show a-b=a+b-2*b by ring]
    exact dvd_sub v (mul_dvd_mul_left 2 u)

/--
id: F2269
from: [I0319, F2254, E02514, E02516]
keywords: [Walsh transform, integer lattice, dyadic division, recursive split]

The second half needs one fewer factor of two. The sum of the two
halves retains the full divisibility requirement.
-/
theorem split (v : Cube (n+1) → ℤ) :
    good (h+1) v ↔ good h (part v true) ∧ good (h+1) (part v false+part v true) := by
  have pair : good (h+1) v ↔ ∀ i, 2^(h+1) ∣ part (H v) false i ∧
      2^(h+1) ∣ part (H v) true i := by
    constructor
    · exact fun hv _ => ⟨hv _,hv _⟩
    intro hh i
    obtain ⟨⟨b,j⟩,rfl⟩ := (head n).surjective i
    cases b
    · exact (hh j).1
    · exact (hh j).2
  rw [pair,(halves v).1,(halves v).2]
  simp only [good,Pi.add_apply,Pi.sub_apply,oddHalf,hadd,forall_and]

private def paste (x y : Cube n → ℤ) (i : Cube (n+1)) :=
  let p := (head n).symm i
  if p.1 then y p.2 else x p.2

private theorem parts (x y : Cube n → ℤ) :
    part (paste x y) false = x ∧ part (paste x y) true = y := by
  constructor <;> funext i <;> simp [part,paste]

private theorem round (a : ℤ) (h : ℕ) :
    ∃ z : ℤ, 2^(h+1) ∣ z ∧ |z-a| ≤ (2:ℤ)^h := by
  let d := (2:ℤ)^h
  have pos : 0 < 2*d := by dsimp [d]; positivity
  rw [pow_succ']
  refine ⟨(2*d)*((a+d)/(2*d)),dvd_mul_right _ _,?_⟩
  have h0 := Int.emod_nonneg (a+d) pos.ne'
  have h1 := Int.emod_lt_of_pos (a+d) pos
  have h2 := Int.emod_add_mul_ediv (a+d) (2*d)
  rw [abs_le]
  change -d ≤ _ ∧ _ ≤ d
  constructor <;> omega

/--
id: F2270
from: [I0319, F2269, E02514, E02516]
keywords: [bounded correction, systematic positions, lattice rounding, Walsh transform]

Round any integer target into the lattice. The error is zero on
the high-weight indices and at most half the local modulus elsewhere.
-/
theorem near (h : ℕ) (w : Cube n → ℤ) :
    ∃ v, good h v ∧ ∀ i, |v i - w i| ≤ rad (h - bits i) := by
  induction n generalizing h with
  | zero =>
    cases h with
    | zero => exact ⟨w,by simp [good],by simp [rad]⟩
    | succ h =>
      obtain ⟨z,d,e⟩ := round (w default) h
      refine ⟨fun _ => z,by simpa [good,H,VisibleComponent.code,sign] using d,fun i => ?_⟩
      rw [Subsingleton.elim i default]
      simpa [bits,rad] using e
  | succ n ih =>
    cases h with
    | zero => exact ⟨w,by simp [good],by simp [rad]⟩
    | succ h =>
      obtain ⟨y,hy,ey⟩ := ih h (part w true)
      obtain ⟨z,hz,ez⟩ := ih (h+1) (part w false + y)
      refine ⟨paste (z-y) y, (split _).mpr ?_, ?_⟩
      · rw [(parts _ _).1,(parts _ _).2,sub_add_cancel]
        exact ⟨hy,hz⟩
      intro j
      obtain ⟨⟨b,i⟩,rfl⟩ := (head n).surjective j
      rw [splitBits]
      cases b
      · have h0 := ez i
        simp only [Pi.add_apply,sub_add_eq_sub_sub_swap] at h0
        simpa [paste,part] using h0
      · simpa [paste,part] using ey i

/--
id: F2271
from: [I0319, F2270, E02514]
keywords: [systematic padding, integer representation, short digit, exact division]

Store arbitrary digits on all free coordinates. Only the others
carry bounded auxiliary data, independently of the input range.
-/
theorem encode (w : Free n h → ℤ) :
    ∃ v, good h v ∧ (∀ i : Free n h, v i.val = w i) ∧
      ∀ i, bits i < h → |v i| ≤ rad (h - bits i) := by
  obtain ⟨v,hv,e⟩ := near h (fun i : Cube n => if a : h ≤ bits i then w ⟨i,a⟩ else 0)
  refine ⟨v,hv,fun i => ?_,fun i hi => ?_⟩
  · have b := e i.val
    simp [i.property,Nat.sub_eq_zero_of_le i.property,rad] at b
    exact sub_eq_zero.mp b
  · simpa [not_le.mpr hi] using e i

/--
id: F2272
from: [I0319, F2269, E02516]
keywords: [parity constraints, divisibility, Walsh transform, information set]

The free coordinates determine the parity of every correction.
-/
theorem even (v : Cube n → ℤ) (hv : good h v)
    (hf : ∀ i, h ≤ bits i → 2 ∣ v i) : ∀ i, 2 ∣ v i := by
  induction n generalizing h with
  | zero =>
    cases h with
    | zero => exact fun i => hf i (by omega)
    | succ h =>
      intro i
      have b : (2:ℤ)^(h+1) ∣ v i := by
        have e := hv i
        simp [H,VisibleComponent.code,sign] at e
        convert e using 2
      exact dvd_trans (dvd_pow_self _ (by omega)) b
  | succ n ih =>
    cases h with
    | zero => exact fun i => hf i (by omega)
    | succ h =>
      obtain ⟨hy,hz⟩ := (split v).mp hv
      have ey := ih _ hy (fun i hi => hf (head n (true,i)) (by simpa [splitBits]))
      have ez := ih _ hz (fun i hi => dvd_add
        (hf (head n (false,i)) (by simpa [splitBits])) (ey i))
      intro j
      obtain ⟨⟨b,i⟩,rfl⟩ := (head n).surjective j
      cases b
      · have a := dvd_sub (ez i) (ey i)
        rw [Pi.add_apply,add_sub_cancel_right] at a
        exact a
      · exact ey i

def parity (v : Cube n → ℤ) (i : Cube n) := (v i : ZMod 2)

/--
id: F2273
from: [I0319, F2272, E02516]
keywords: [parity recovery, systematic encoder, information set, Walsh]

Two admissible inputs with the same free parities have the same
binary vector throughout the block.
-/
theorem determined {v w : Cube n → ℤ} (hv : good h v) (hw : good h w)
    (eq : ∀ i : Free n h, parity v i = parity w i) : parity v = parity w := by
  have d : good h (w-v) := by
    intro i
    rw [hsub,Pi.sub_apply]
    exact dvd_sub (hw i) (hv i)
  funext j
  unfold parity
  rw [ZMod.intCast_eq_intCast_iff_dvd_sub]
  have ee := even _ d (fun i hi => by
    have e := (ZMod.intCast_eq_intCast_iff_dvd_sub (v i) (w i) 2).mp (eq ⟨i,hi⟩)
    simpa using e) j
  simpa using ee

/--
id: F2274
from: [I0319, F2273, E02516]
keywords: [binary capacity, Walsh lattice, parity decoder, counting bound]

Any decoder receiving just the parity vector cannot supply more
independent binary labels than the number of free coordinates.
-/
theorem capacity {J : Type} [Fintype J] [DecidableEq J]
    (read : (Cube n → ZMod 2) → J → ZMod 2)
    (all : ∀ x, ∃ v, good h v ∧ read (parity v) = x) :
    Fintype.card J ≤ Fintype.card (Free n h) := by
  choose v hv val using all
  let f := fun x (i : Free n h) => parity (v x) i
  have inj : Function.Injective f := by
    intro x y e
    have p := determined (hv x) (hv y) (congrFun e)
    rw [← val x,p,val y]
  have a := Fintype.card_le_of_injective f inj
  rw [Fintype.card_fun,Fintype.card_fun,ZMod.card] at a
  exact (Nat.pow_le_pow_iff_right (by decide : 1 < 2)).mp a

def slots : ℕ → ℕ → ℕ
  | 0,0 => 1
  | 0,_+1 => 0
  | n+1,0 => 2^(n+1)
  | n+1,h+1 => slots n (h+1) + slots n h

/--
id: F2275
from: [I0319, E02514, E02516]
keywords: [Boolean cube, systematic rate, binomial sum, parity capacity]

The number of unrestricted digits obeys a Pascal recurrence.
-/
theorem count (n h : ℕ) : Fintype.card (Free n h) = slots n h := by
  have eq (k q : ℕ) : Fintype.card (Free k q) =
      ∑ i : Cube k, if q ≤ bits i then 1 else (0:ℕ) := by
    simp [Free,Fintype.card_subtype]
  induction n generalizing h with
  | zero => cases h <;> simp [eq,bits,slots]
  | succ n ih =>
    cases h with
    | zero => simp [eq,slots]
    | succ h =>
      rw [slots,← ih,← ih,eq,eq n,eq n,← (head n).sum_comp,
          Fintype.sum_prod_type,Fintype.sum_bool,add_comm]
      simp [splitBits]

/--
id: F2276
from: [I0319, F2271, F2274, F2275, E02514]
keywords: [seven bits, 128 positions, exact division, padding rate]

For division by eight on 128 entries the free count is 99.
-/
theorem exampleCount : Fintype.card (Free 7 3) = 99 := by
  rw [count]
  decide

end
end Akita.WalshPadding
