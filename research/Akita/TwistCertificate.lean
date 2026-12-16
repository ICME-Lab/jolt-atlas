import Akita.TwistEnergy

/-! I0388. A lag table for a known-source response norm.
Use a characteristic-zero lift for the intended integer energy. -/
namespace Akita.TwistCertificate
open Fold Finset TwistedChannels
noncomputable section
variable {D : ℕ} {R J A I : Type*} [CommRing R] [AddCommGroup A] [Fintype J] [Fintype I]
  (σ : ℕ → R →+* R) (adj : R →+* R) (ct : R →+ A)

def rev (w : Block D → J → R) := fun i j => adj (w i j)
def cross (x y : J → R) := ct (∑ j, adj (x j)*y j)

def certificate (w : I → Block D → J → R) (i h : I) :=
  lag σ (w h) (rev adj (w i))

def evaluate (y : I → R) (g : I → I → Fin (2*D+1) → R) :=
  ∑ i, ∑ h, ct (σ D (adj (y i)) * ∑ l, σ l.val (y h)*g i h l)

omit [Fintype J] in
/--
id: F2641
from: [I0388, F2617, F2619, E02750]
keywords: [twisted weights, row selector, channel groups, response]

After row contraction each source panel uses the product
of its row symbol and the common final symbol. -/
theorem rows (a : I → R) (c : R) (w : I → Block D → J → R) :
    TwistedChannels.fold σ c (response a w) =
      ∑ i, TwistedChannels.fold σ (c*a i) (w i) := by
  funext j
  simp only [TwistedChannels.fold,twist,response,sum_apply,Pi.smul_apply,smul_eq_mul,
    map_sum,map_mul,mul_sum,mul_assoc]
  exact sum_comm

variable (law : ∀ m n x, σ m (σ n x)=σ (m+n) x)
  (comm : ∀ m x, adj (σ m x)=σ m (adj x)) (inv : ∀ m x, ct (σ m x)=ct x)

include law comm inv in
/--
id: F2642
from: [I0388, F2091, F2617, E02750]
keywords: [adjoint, twisted read, constant term, invariant functional]

Pairing any vector with the first response uses exactly
the earlier lag reading on the adjoint source. -/
theorem pairRead (c : R) (w : Block D → J → R) (y : J → R) :
    cross adj ct (TwistedChannels.fold σ c w) y =
      ct (σ D (adj c)*TwistedChannels.read σ (rev adj w) y) := by
  simp only [cross,TwistedChannels.fold,response,twist,sum_apply,Pi.smul_apply,
    smul_eq_mul,map_sum,map_mul,sum_mul,TwistedChannels.read,rev,mul_sum]
  rw [sum_comm]
  refine sum_congr rfl fun i _ => sum_congr rfl fun j _ => ?_
  rw [comm,comm,← inv (D-i.val),(σ (D-i.val)).map_mul,(σ (D-i.val)).map_mul,law,law,
    Nat.sub_add_cancel (Nat.le_of_lt_succ i.isLt)]
  congr 1
  ring

include law comm inv in
/--
id: F2643
from: [I0388, F2617, F2642, E02750]
keywords: [Gram entry, relative twist, cross-correlation, known-source preprocessing]

The source vector length disappears from a cross reading
after registration of the relative lags. -/
theorem pair (a b : R) (w x : Block D → J → R) :
    cross adj ct (TwistedChannels.fold σ a w) (TwistedChannels.fold σ b x) =
      ct (σ D (adj a)*∑ l, σ l.val b*lag σ x (rev adj w) l) := by
  rw [pairRead σ adj ct law comm inv,expand σ law]

include law comm inv in
/--
id: F2644
from: [I0388, F0811, F2635, F2641, F2643, E02746, E02750]
keywords: [lag certificate, exact norm, registered model, squared length]

The registered table recovers the full lift energy by
public evaluation on the two challenge vectors. -/
theorem total (a : I → R) (c : R) (w : I → Block D → J → R) :
    let z := TwistedChannels.fold σ c (response a w)
    cross adj ct z z = evaluate σ adj ct (fun i => c*a i) (certificate σ adj w) := by
  intro z
  let y := fun i => TwistedChannels.fold σ (c*a i) (w i)
  have eq : z=∑ i, y i := rows σ a c w
  have bil : cross adj ct (∑ i, y i) (∑ i, y i) =
      ∑ i, ∑ h, cross adj ct (y i) (y h) := by
    simp only [cross,sum_apply,map_sum,sum_mul_sum]
    rw [sum_comm]
    exact sum_congr rfl fun _ _ => sum_comm
  rw [eq,bil]
  exact sum_congr rfl fun i _ =>
    sum_congr rfl fun h _ => pair σ adj ct law comm inv _ _ _ _

/--
id: F2645
from: [I0388, F2644, E02746, E02750]
keywords: [relative lag, Gram size, amortization, storage crossover]

The full oriented lag table is smaller in scalar positions
than the source precisely past a channel-width threshold. -/
theorem crossover (g S d h : ℕ) (hg : 0<g) (hs : 0<S) :
    g^2*(2*d-1)*S < g*S*h ↔ g*(2*d-1) < h := by
  rw [show g^2*(2*d-1)*S=g*S*(g*(2*d-1)) by ring]
  exact Nat.mul_lt_mul_left (by positivity)

end
end Akita.TwistCertificate
