import Akita.Resident
import Akita.Tagged

/-! Two adaptive arithmetic checks on a shared tape. A branch
authenticates a local view up to hash collisions. There is no
noninteractive security claim or privacy theorem here. -/

namespace Akita.Clients
open Finset Tagged

variable {F D T : Type*} [Field F]

def order (right : Bool) (own peer : D) : D × D :=
  if right then (peer,own) else (own,peer)

/--
id: F0299
from: [I0017, I0106]
keywords: [multi-client verification, shared challenges, owner slots]

Both views supply the same ordered pair. The owner's slot
always contains the locally computed object, regardless of its peer.
-/
theorem slots (x y : D) (right : Bool) :
    order false x y = order true y x ∧
    (if right then (order right x y).2 else (order right x y).1) = x := by
  cases right <;> simp [order]

/- Chains are displayed most recent step first. Every new root
binds the previous root as well as both current leaf digests. -/
def chain (h : T × D × D → T) (init : T) : List (D × D) → T
  | [] => init
  | v::vs => h (chain h init vs,v)

/--
id: F0300
from: [I0106, F0299]
keywords: [multi-client verification, shared challenges, sequence collision]

A different sequence with the same number of steps and final
root gives a concrete collision in the compression map. This
does not assume global injectivity of a fixed-width hash.
-/
theorem clash (h : T × D × D → T) (init : T) (x y : List (D × D))
    (size : x.length = y.length) (different : x ≠ y)
    (same : chain h init x = chain h init y) :
    ∃ a b, a ≠ b ∧ h a = h b := by
  induction x generalizing y with
  | nil => cases y <;> simp_all
  | cons p xs ih =>
    cases y with
    | nil => simp at size
    | cons q ys =>
      by_cases he : (chain h init xs,p) = (chain h init ys,q)
      · obtain ⟨ht,rfl⟩ := Prod.mk.inj he
        exact ih ys (by simpa using size) (fun e => different (by rw [e])) ht
      · exact ⟨_,_,he,same⟩

omit [Field F] in
/--
id: F0301
from: [I0106, F0289, F0299]
keywords: [multi-client verification, shared challenges, root reconstruction]

Both clients reconstruct the same root claims without
transmitting the other client's first fourteen coordinates.
-/
theorem restore (r u s t : List F) (w : List F) (x y : List F)
    (rlen : r.length = 10) (ulen : u.length = 14) :
    let a := (u.take 10 ++ r ++ u.drop 10,w)
    let d := (u ++ s,x)
    let e := (u ++ t,y)
    (a,order false d e) = (a,order true e d) ∧
    (u.take 10 ++ r ++ u.drop 10).length = 24 ∧
    (u ++ t).take 14 = u := by
  have cut : (u++t).take 14 = u := by rw [← ulen, List.take_left]
  simp [order,ulen,rlen,cut]

/--
id: F0302
from: [I0106, F0175]
keywords: [multi-client verification, shared challenges, error cancellation]

The shortcut of checking only the sum of local errors is invalid.
-/
theorem cancellation : (1:F) + (-1) = 0 ∧ (1:F) ≠ 0 := by simp

/--
id: F0303
from: [I0106, F0178]
keywords: [multi-client verification, shared challenges, early challenge]

Knowing the next challenge before sending the polynomial
permits an arbitrary false difference at the sum. A quadratic is
enough even at the midpoint.
-/
theorem early (r δ : F) :
    ∃ a b : F, let z := fun t => (t-r)*(a*t+b)
      z 0 + z 1 = δ ∧ z r = 0 := by
  by_cases hr : r = 1
  · refine ⟨0,-δ,?_⟩
    simp [hr]
  · refine ⟨δ/(1-r),0,?_⟩
    have nz : 1-r ≠ 0 := sub_ne_zero.mpr (Ne.symm hr)
    simp [mul_div_cancel₀ _ nz]

variable {n d : ℕ} [Fintype F] [DecidableEq F]

/--
id: F0304
from: [I0106, F0178]
keywords: [multi-client verification, shared challenges, adaptive union bound]

A union bound for different adaptive trees driven by the very
same random tape. No independence of their error events is needed.
-/
theorem either (a b : Play F d n) :
    (∑ x, max (miss a x) (miss b x))*Fintype.card F ≤
      2*n*d*Fintype.card F^n := by
  have hh : (∑ x, max (miss a x) (miss b x)) ≤
      ∑ x, (miss a x + miss b x) := sum_le_sum fun _ _ => by omega
  rw [sum_add_distrib] at hh
  refine (Nat.mul_le_mul_right (Fintype.card F) hh).trans ?_
  rw [add_mul]
  exact (Nat.add_le_add (adaptive a) (adaptive b)).trans (le_of_eq (by ring))

/--
id: F0305
from: [I0106, F0258, F0304]
keywords: [multi-client verification, shared challenges, interactive soundness]

With the stated per-request assumptions the elementary bound
for any false acceptance is under 2^-119, but does not give 2^-120.
-/
theorem bound :
    let e := (255:ℚ)/(18446744073709551557^2) + 42/2^161
    e < 1/2^120 ∧ 1/2^120 < 2*e ∧ 2*e < 1/2^119 := by norm_num

/--
id: F0306
from: [I0106, F0293, F0301]
keywords: [multi-client verification, shared challenges, opening payload]

Native precommitted groups, transient coordinates, opening
payload beyond the local packet, and the two first successors.
-/
theorem cost :
    (38+14:ℕ) = 52 ∧
    (38*8192+13*4096+2048:ℕ)=366592 ∧
    (366592*16:ℕ) = 5865472 ∧
    (25*32 + (10+7)*16 + 7*256:ℕ) = 2864 ∧
    (207122432*2-226839552:ℕ) = 187405312 := by decide

end Akita.Clients
