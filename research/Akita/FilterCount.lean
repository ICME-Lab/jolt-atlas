import Akita.RowDivisibility

/-! I0461. Count challenges admitting any bounded response, even an
answer selected after seeing both independent filter families. -/
namespace Akita.FilterCount
open Finset Polynomial RowDivisibility
noncomputable section
variable {I J D : Type} [Fintype I] [Fintype J] {p q b : ℕ}

def mix (R : I → J → ZMod p) (f : I → Bits b) (g : J → Bits b) :=
  ∑ i, red p (word (f i)) * ∑ j, C (R i j) * red p (word (g j))

def pass (K : ℤ) (R : I → J → ZMod p) (f : I → Bits b) (g : J → Bits b) :=
  ∃ a : ℤ[X], (∀ k, |a.coeff k| ≤ K) ∧ red p a = mix R f g

/--
id: F3159
from: [I0461, F3151, F3157, E03267, E03276]
keywords: [matrix projection, binary polynomial filter, conditional difference, row isolation]

The two full responses give exactly the difference identity
needed for a lift involving just one reduced row. -/
theorem difference (R : I → J → ZMod p) (f h : I → Bits b) (g : J → Bits b)
    (a d : ℤ[X]) (i : I) (r : ℕ) (v : J → ℤ)
    (row : ∀ j, (r:ZMod p)*R i j=v j)
    (rest : ∀ k, k ≠ i → f k=h k)
    (ha : red p a=mix R f g) (hd : red p d=mix R h g) :
    red p (C (r:ℤ)*(a-d)) = red p ((word (f i)-word (h i))*polyRow v g) := by
  have e : mix R f g-mix R h g =
      (red p (word (f i))-red p (word (h i))) *
        ∑ j, C (R i j)*red p (word (g j)) := by
    unfold mix
    rw [←sum_sub_distrib,sum_eq_single_of_mem i (mem_univ _),sub_mul]
    intro k _ hki
    rw [rest k hki,sub_self]
  have scale : red p (C (r:ℤ)) * (∑ j, C (R i j)*red p (word (g j))) =
      red p (polyRow v g) := by
    unfold polyRow
    rw [mul_sum,_root_.map_sum]
    apply sum_congr rfl
    intro j _
    rw [← mul_assoc,map_mul]
    congr 1
    change Polynomial.map _ (C (r:ℤ)) * C (R i j) = Polynomial.map _ (C (v j))
    rw [Polynomial.map_C,Polynomial.map_C,← map_mul]
    simp only [Int.coe_castRingHom,Int.cast_natCast,row]
  rw [map_mul,map_sub,ha,hd,e,mul_left_comm,scale,map_mul,map_sub]

abbrev Pair (I J D : Type) := (I → D) × (J → D)

private theorem eraseEq {T : Type} [DecidableEq T] {i : T} {f h : T → D} {a d : D}
    (eq : Function.update f i a = Function.update h i d) :
    a=d ∧ ∀ k, k ≠ i → f k = h k := by
  constructor
  · simpa using congrFun eq i
  · intro k hk
    simpa [hk] using congrFun eq k

variable [Fintype D] [DecidableEq I] [DecidableEq J]

/--
id: F3160
from: [I0461, F3156, F3158, E03272, E03276]
keywords: [finite counting, exceptional column, injective erasure, filter alphabet]

At most a 2/card D fraction of filter pairs pass when either
one column or one row is determined by all the other words. -/
theorem erase (s : Finset (Pair I J D)) (i : I) (j : J) (bad : (J → D) → Prop)
    (col : ∀ g h, bad g → bad h → (∀ k, k ≠ j → g k=h k) → g=h)
    (row : ∀ f h g, ¬bad g → (f,g) ∈ s → (h,g) ∈ s → (∀ k, k ≠ i → f k=h k) → f=h) :
    s.card * Fintype.card D ≤ 2 * Fintype.card (Pair I J D) := by
  classical
  let pack : (↥s × D) → Pair I J D ⊕ Pair I J D := fun x =>
    if bad x.1.val.2 then Sum.inl (x.1.val.1,Function.update x.1.val.2 j x.2)
    else Sum.inr (Function.update x.1.val.1 i x.2,x.1.val.2)
  have hinj : Function.Injective pack := by
    rintro ⟨⟨⟨f,g⟩,u⟩,a⟩ ⟨⟨⟨h,t⟩,w⟩,d⟩
    dsimp only [pack]
    by_cases bg : bad g <;> by_cases bt : bad t
    · rw [if_pos bg,if_pos bt]
      intro eq
      obtain ⟨rfl,ej⟩ := Prod.mk.inj (Sum.inl.inj eq)
      obtain ⟨rfl,rest⟩ := eraseEq ej
      obtain rfl := col g t bg bt rest
      rfl
    · simp [bg,bt]
    · simp [bg,bt]
    · rw [if_neg bg,if_neg bt]
      intro eq
      obtain ⟨ei,rfl⟩ := Prod.mk.inj (Sum.inr.inj eq)
      obtain ⟨rfl,rest⟩ := eraseEq ei
      obtain rfl := row f h g bg u w rest
      rfl
  simpa only [Fintype.card_prod,Fintype.card_coe,Fintype.card_sum,two_mul]
    using Fintype.card_le_of_injective pack hinj

/--
id: F3161
from: [I0461, F3156, F3158, F3159, F3160, E03272, E03276]
keywords: [binary filters, adaptive response, unreduced polynomial, finite soundness]

Any finite selection of passing challenges obeys the count.
An alphabet with distinct binary words can impose correlations
within each word. Row and column encodings may differ. -/
theorem reduced [Fact q.Prime] (R : I → J → ZMod p) (i : I) (j : J) (r : ℕ)
    (v : J → ℤ) (K : ℤ) (div : q ∣ r) (bad : ¬(q:ℤ) ∣ v j)
    (row : ∀ k, (r:ZMod p)*R i k=v k) (small : 2*K*r + (b:ℤ)*mass v < p)
    (F G : D → Bits b) (fi : Function.Injective F) (gi : Function.Injective G)
    (s : Finset (Pair I J D)) (hs : ∀ x ∈ s, pass K R (F ∘ x.1) (G ∘ x.2)) :
    s.card * Fintype.card D ≤ 2 * Fintype.card (Pair I J D) := by
  apply erase s i j (fun g => red q (polyRow v (G ∘ g))=0)
  · intro g h a d rest
    have e := column (q:=q) v (G ∘ g) (G ∘ h) j bad
      (fun k hk => congrArg G (rest k hk)) a d
    exact funext fun k => gi (congrFun e k)
  · intro f h g nz sf sh rest
    obtain ⟨a,ha,ea⟩ := hs (f,g) sf
    obtain ⟨d,hd,ed⟩ := hs (h,g) sh
    have e := difference R (F ∘ f) (F ∘ h) (G ∘ g) a d i r v row
      (fun k hk => congrArg F (rest k hk)) ea ed
    have eq := RowDivisibility.unique r v (G ∘ g) (F (f i)) (F (h i))
      K a d div nz ha hd small e
    funext k
    by_cases hk : k=i
    · subst k
      exact fi eq
    · exact rest k hk

/--
id: F3162
from: [I0461, F3150, F3151, F3161, E03267, E03269, E03276]
keywords: [varying denominators, polynomial convolution, divisibility, prime field, challenge count]

One bad row in the original integer representation suffices.
The inequality can be checked on its unreduced data. -/
theorem count [Fact p.Prime] (R : I → J → ZMod p) (i : I) (t : ℕ) (W : J → ℤ)
    (K : ℤ) (hK : 0 ≤ K) (ht : 0<t) (nz : (t:ZMod p) ≠ 0)
    (row : ∀ k, (t:ZMod p)*R i k=W k) (bad : ∃ k, ¬(t:ℤ) ∣ W k)
    (small : 2*K*t + (b:ℤ)*mass W < p)
    (F G : D → Bits b) (fi : Function.Injective F) (gi : Function.Injective G)
    (s : Finset (Pair I J D)) (hs : ∀ x ∈ s, pass K R (F ∘ x.1) (G ∘ x.2)) :
    s.card * Fintype.card D ≤ 2 * Fintype.card (Pair I J D) := by
  obtain ⟨q,r,c,v,hq,dv,hr,hc,eq,hw,j,hj⟩ := primitive t W ht bad
  letI : Fact q.Prime := ⟨hq⟩
  have nr : (c:ZMod p)*r ≠ 0 := by rwa [← Nat.cast_mul,←eq]
  have scaled : ∀ k, (r:ZMod p)*R i k=v k := by
    intro k
    apply RowDivisibility.cancel r c (v k) _ nr
    rw [← Nat.cast_mul,←eq,row,hw,Int.cast_mul,Int.cast_natCast]
  refine reduced (q:=q) R i j r v K dv hj scaled ?_ F G fi gi s hs
  apply lt_of_le_of_lt _ small
  have rt : (r:ℤ) ≤ t := by
    exact_mod_cast (show r ≤ t by rw [eq]; nlinarith)
  refine add_le_add (mul_le_mul_of_nonneg_left rt (by positivity))
    (mul_le_mul_of_nonneg_left ?_ (Nat.cast_nonneg _))
  unfold mass
  apply sum_le_sum
  intro k _
  rw [hw k,abs_mul,abs_of_nonneg (Nat.cast_nonneg c : (0:ℤ) ≤ c)]
  exact le_mul_of_one_le_left (abs_nonneg _) (by exact_mod_cast hc)

/--
id: F3163
from: [I0461, F3162, E03267, E03269]
keywords: [binary challenges, 129 coefficients, divisibility, soundness error]

The complete binary alphabet at length 129 has a 2^-128
counting bound for the coefficient test alone. -/
theorem binary [Fact p.Prime] (R : I → J → ZMod p) (i : I) (t : ℕ) (W : J → ℤ)
    (K : ℤ) (hK : 0 ≤ K) (ht : 0<t) (nz : (t:ZMod p) ≠ 0)
    (row : ∀ k, (t:ZMod p)*R i k=W k) (bad : ∃ k, ¬(t:ℤ) ∣ W k)
    (small : 2*K*t + 129*mass W < p)
    (s : Finset (Pair I J (Bits 129))) (hs : ∀ x ∈ s, pass K R x.1 x.2) :
    s.card * 2^128 ≤ Fintype.card (Pair I J (Bits 129)) := by
  have z := count (b:=129) R i t W K hK ht nz row bad (by simpa)
    id id Function.injective_id Function.injective_id s hs
  have card : Fintype.card (Bits 129) = 2^128 * 2 := by
    rw [show 2^128*2=(2:ℕ)^129 by rfl]
    simp [Bits]
  rw [card,←mul_assoc,mul_comm 2] at z
  exact le_of_mul_le_mul_right z (by decide)

end
end Akita.FilterCount
