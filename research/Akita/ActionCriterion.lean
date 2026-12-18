import Akita.EqualityEdge
import Akita.UniversalAtoms

/-! I0680. An exact coefficient budget for this particular public
action, not just a worst case across all weight layouts. -/
namespace Akita.ActionCriterion
open Finset CenteredAction BiasTemplates UniversalAtoms

/--
id: F4708
from: [I0680, F2733, F4704, E04798]
keywords: [lowest digit, radix decomposition, Euclidean remainder]

Decompose a signed positional word into its lowest digit and
a smaller word. Negative digits may occur in either part.
-/
theorem head {n : ℕ} (u : Fin (n+1) → ℤ) :
    BiasRecomposition.read 24 u =
      u 0 + 24*BiasRecomposition.read 24 (fun i : Fin n => u i.succ) := by
  simp [BiasRecomposition.read,Fin.sum_univ_succ,pow_succ',mul_assoc,mul_sum]

/--
id: F4709
from: [I0680, F4699, F4704, F4708, E04798]
keywords: [three low digits, signed alphabet, unique low word, centered field input]

Every ordered triple of signed digits can be forced by a small
centered input. No freedom in higher positions changes these three.
-/
theorem force (u : Fin 14 → ℤ) (hu : legal u) (a b c : ℤ)
    (ha : -12 ≤ a ∧ a < 12) (hb : -12 ≤ b ∧ b < 12) (hc : -12 ≤ c ∧ c < 12)
    (eq : BiasRecomposition.read 24 u = a+24*(b+24*c)) :
    u 0=a ∧ u 1=b ∧ u 2=c := by
  rw [head,head,head] at eq
  change u 0 + 24*(u 1 + 24*(u 2 + 24*_)) = _ at eq
  have h0 := hu.1 0
  have h1 := hu.1 1
  have h2 := hu.1 2
  omega

/--
id: F4710
from: [I0680, F2154, F4701, F4705, E04798]
keywords: [reverse low digits, third diagonal, inner convolution]

Position two multiplies all weight digits by distinct low digits.
-/
theorem three (w : Fin 3 → ℤ) (u : Fin 14 → ℤ) :
    (∑ j : Fin 3, ∑ k : Fin 14, if j.val+k.val=2 then w j * u k else 0) =
      w 0*u 2 + w 1*u 1 + w 2*u 0 := by
  rw [Fin.sum_univ_three]
  have h (j : Fin 3) (b : Fin 14) (eq : j.val+b.val=2) :
      (∑ k : Fin 14, if j.val+k.val=2 then w j * u k else 0) = w j*u b := by
    rw [sum_eq_single b]
    · rw [if_pos eq]
    · exact fun i _ ne => if_neg fun e => ne (Fin.ext (Nat.add_left_cancel (e.trans eq.symm)))
    · simp
  rw [h 0 2 rfl,h 1 1 rfl,h 2 0 rfl]

variable {I : Type} [Fintype I]

def admits (w : I → Fin 3 → ℤ) :=
  ∃ b : Fin 16 → ℤ, ∀ x : I → ℤ, (∀ i, |x i| ≤ (2^64-60)/2) →
    ∃ u : I → Fin 14 → ℤ, (∀ i, legal (u i) ∧ BiasRecomposition.read 24 (u i) = x i) ∧
      (∀ h, -32768 ≤ response w u h+b h ∧ response w u h+b h ≤ 32767) ∧
      BiasRecomposition.read 24 (response w u+b) % prime =
        (∑ i, BiasRecomposition.read 24 (w i)*x i) % prime

/--
id: F4711
from: [I0680, F4669, F4703, F4709, F4710, E04798]
keywords: [exact mass criterion, zero correction, all inputs, static shift, signed 16-bit]

For each fixed digit table and the complete centered input domain,
the signed mass test is both necessary and sufficient.
-/
theorem iff_mass (w : I → Fin 3 → ℤ) : admits w ↔ ∑ j, masses w j ≤ 2849 := by
  refine ⟨?_,action w⟩
  rintro ⟨b,ok⟩
  let W (e : I × Fin 3) := w e.1 e.2
  have fits : BiasWindow.fits 12 (-32768) 32767 W (b 2) := by
    intro d hd
    let x (i : I) := d (i,2)+24*(d (i,1)+24*d (i,0))
    have small (i : I) : |x i| ≤ (2^64-60)/2 := by
      have a := hd (i,2)
      have v := hd (i,1)
      have c := hd (i,0)
      rw [abs_le]
      unfold x
      omega
    obtain ⟨u,legalU,safe,_⟩ := ok x small
    have hit : ∑ e, W e*d e = response w u 2 := by
      rw [Fintype.sum_prod_type]
      refine sum_congr rfl fun i _ => ?_
      obtain ⟨a,v,c⟩ := force _ (legalU i).1 _ _ _ (hd (i,2)) (hd (i,1)) (hd (i,0))
        (legalU i).2
      simpa only [a,v,c,Fin.sum_univ_three,W] using (three (w i) (u i)).symm
    rw [hit]
    exact safe 2
  have lim := (BiasWindow.capacity W _ (.inl rfl)).mp ⟨_,fits⟩
  rw [Fintype.sum_prod_type,sum_comm] at lim
  exact lim

def layout (z : I → Triple) (i : I) (j : Fin 3) :=
  ![(z i).1,(z i).2.1,(z i).2.2] j

/--
id: F4712
from: [I0676, I0680, F4647, F4711, E04798]
keywords: [three-place quantizer, exact feasible set, budget equivalence]

The full signed action constraint is precisely the common
integer budget on signed triples, without a per-place cap.
-/
theorem feasible (z : I → Triple) : admits (layout z) ↔ permitted 2849 z := by
  rw [iff_mass]
  have h : (∑ j, masses (layout z) j) =
      ((∑ i, (GreedyRadius.mass (z i).1 (z i).2.1 (z i).2.2).toNat : ℕ) : ℤ) := by
    unfold masses
    rw [sum_comm,Nat.cast_sum]
    refine sum_congr rfl fun i _ => ?_
    rw [Int.toNat_of_nonneg (by unfold GreedyRadius.mass; positivity),Fin.sum_univ_three]
    rfl
  rw [h]
  unfold permitted
  omega

/--
id: F4713
from: [I0409, I0676, I0680, F4648, F4712, E04798]
keywords: [universal quantizer, centered action, upper tails, quadratic optimum]

For a fixed scale, optimizing least squares directly under
the centered action predicate minimizes all hinge sums at once.
-/
theorem optimum [Nonempty I] (x : I → ℝ) (z : I → Triple) :
    bestSquares (fun w => admits (layout w)) (error x) z ↔
      least (fun w => admits (layout w)) (error x) z := by
  rw [show (fun w : I → Triple => admits (layout w)) = permitted 2849 from
    funext fun w => propext (feasible w)]
  exact equivalence x 2849 z

end Akita.ActionCriterion
