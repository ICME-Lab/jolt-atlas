import Akita.NearLift

/-! I0696. The two representations have identical acceptance for
every permitted approximation. The choice may depend on public data. -/
namespace Akita.NearPacket
open Finset NearTable NearLift NearComparison RatioDirection
open HeadCover (dot)

def key (wide : Bool) (a E h y : ℤ) : Prop :=
  if wide then ∃ w : ℤ, |w| ≤ radius a E ∧
    ((2*y:ℤ):ZMod m)=((w+shift a E h:ℤ):ZMod m)
  else ∃ j u : ℤ, slot h j ∧ |2*u|<a ∧
    (y:ZMod m)=((u+offset a E h j:ℤ):ZMod m)

def err (S P a b : ℤ) := b*(2*P)-a*(A+S)

def allowed (S P a b : ℤ) :=
  0 < a ∧ a ≤ M*C ∧ 0 < b ∧ b ≤ M ∧ M*|err S P a b| < A+S

def packet (wide : Bool) (x h : Row) (S P a b : ℤ) :=
  totals x h S P ∧ allowed S P a b ∧ RatioBox.bounded h 8192 ∧
    ∀ i, key wide a (err S P a b) (h i) (b*x i-a*h i)

/--
id: F4917
from: [I0696, F4895, F4904, F4907, F4916, E04910, E04917]
keywords: [direction slots, signed core, doubled key, single modulus, arithmetic equivalence]

Both key types have the intended meaning. The second case
requires no independent parity check on the witness.
-/
theorem keyExact (wide : Bool) (a E h y : ℤ) (ha : 0 < a) (lim : a ≤ M*C)
    (small : |y| ≤ L) : key wide a E h y ↔ core a E h y := by
  cases wide
  · simp only [key,Bool.false_eq_true,if_false]
    constructor
    · rintro ⟨j,u,sl,bd,eq⟩
      have ok := (table a E h (offset a E h j)).mpr ⟨j,sl,rfl⟩
      have cap : |u+offset a E h j| ≤ M*C+1 := by
        rw [abs_lt] at bd
        unfold mark at ok
        rw [abs_le]
        omega
      have t := localLift y 1 _ small (by decide) cap (by simpa using eq)
      rw [one_mul] at t
      exact ⟨offset a E h j,ok,by rwa [t,add_sub_cancel_right]⟩
    · rintro ⟨e,marke,bd⟩
      obtain ⟨j,s,rfl⟩ := (table a E h e).mp marke
      exact ⟨j,y-offset a E h j,s,bd,by rw [sub_add_cancel]⟩
  · simp only [key,if_true]
    rw [← translated a E h y ha,doubled]
    constructor
    · rintro ⟨w,bd,eq⟩
      have sh : |shift a E h| ≤ 1 := by
        unfold shift direction
        rw [abs_le]
        split_ifs <;> omega
      have cap : |w+shift a E h| ≤ M*C+1 := by
        apply (abs_add_le _ _).trans
        exact add_le_add (bd.trans (by unfold radius; split <;> omega)) sh
      have t := localLift y 2 _ small (by decide) cap eq
      rwa [t,add_sub_cancel_right]
    · exact fun bd => ⟨2*y-shift a E h,bd,by rw [sub_add_cancel]⟩

/--
id: F4918
from: [I0684, I0696, F4754, F4896, F4913, F4915, F4917, E04917]
keywords: [full arithmetic reader, local comparison, public representative, exact scale]

Accepting either representation forces the exact canonical
code at the public original fraction.
-/
theorem accepted (wide : Bool) (x h : Row) (S P a b : ℤ)
    (src : ∀ i, |x i| ≤ J) (ok : packet wide x h S P a b) :
    cert x h 8192 (2*P) (A+S) := by
  obtain ⟨tot,⟨ha,al,hb,bl,fit⟩,cap,w⟩ := ok
  obtain ⟨rfl,rfl⟩ := recover _ _ _ _ src cap tot
  have hn : 0 < num x h := mul_pos (by decide) tot.2.1
  have hd := positive 8192 h (by decide)
  change cert x h 8192 (num x h) (den 8192 h)
  refine ⟨hn,hd,mul_comm _ _,funext fun i => ?_⟩
  let E := err (RatioDirection.norm h) (dot x h) a b
  have small := raw x h b a E i src (cap i) tot.1 hb bl rfl fit
  exact (exactCore _ _ _ _ _ _ E _ hn ha hb rfl (cap i) fit).mpr
    ((keyExact wide _ _ _ _ ha al small).mp (w i))

/--
id: F4919
from: [I0684, I0696, F4756, F4761, F4896, F4899, F4914, F4915, F4917, E04917]
keywords: [honest representation, arbitrary approximation, uniform acceptance, dense ties]

Given the two true totals, every allowed representative
works for either key and all endpoints.
-/
theorem covered (wide : Bool) (x h : Row) (p q a b : ℤ)
    (src : ∀ i, |x i| ≤ J) (ok : cert x h 8192 p q)
    (good : allowed (RatioDirection.norm h) (dot x h) a b) :
    packet wide x h (RatioDirection.norm h) (dot x h) a b := by
  have cap : RatioBox.bounded h 8192 := by
    rw [← ok.2.2.2]
    exact RatioBox.closed _ _ _ _ (by decide) ok.1 (fun z _ => upper _ _ _ _ _ ok z)
  have tot := supply _ _ _ _ src ok
  refine ⟨tot,good,cap,fun i => ?_⟩
  obtain ⟨ha,al,hb,bl,fit⟩ := good
  let E := err (RatioDirection.norm h) (dot x h) a b
  have real := NearRatio.full _ _ _ _ _ (by decide) ok
  have small := raw x h b a E i src (cap i) tot.1 hb bl rfl fit
  exact (keyExact wide _ _ _ _ ha al small).mpr
    ((exactCore _ _ _ _ _ _ E _ real.1 ha hb rfl (cap i) fit).mp
      (congrFun real.2.2.2 i))

/--
id: F4920
from: [I0684, I0696, F4754, F4902, F4911, F4918, F4919, E04917]
keywords: [equivalence, signed integer inference, no directory, shared direction table, uniform row]

For any independently bounded input, the arithmetic reader
in either mode recognizes exactly the positive-scale relation.
-/
theorem exactPacket (wide : Bool) (x h : Row) (src : ∀ i, |x i| ≤ J) :
    (∃ S P a b, packet wide x h S P a b) ↔ ∃ p q, cert x h 8192 p q := by
  constructor
  · rintro ⟨S,P,a,b,ok⟩
    exact ⟨_,_,accepted wide x h S P a b src ok⟩
  · rintro ⟨p,q,ok⟩
    have en : RatioDirection.norm x ≤ 8192^2*C^2 := by
      apply (NearProjection.box x J src).trans
      rw [Fintype.card_fin]
      decide
    obtain ⟨a,b,E,ha,al,hb,bl,eq,bd,_⟩ := NearRatio.represent x h 8192 p q C
      (by decide) (by decide) ok en
    refine ⟨_,_,a,b,covered wide x h p q a b src ok ⟨ha,al,hb,bl,?_⟩⟩
    change M*|b*num x h-a*den 8192 h| < den 8192 h
    rw [← eq]
    rcases (abs_nonneg E).eq_or_lt with z|u
    · rw [← z,mul_zero]
      exact positive _ _ (by decide)
    exact lt_of_lt_of_le (mul_lt_mul_of_pos_right (by decide) u) bd

end Akita.NearPacket
