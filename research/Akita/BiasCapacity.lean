import Akita.BiasBlocks

/-! I0680. Sufficiency of the four bias profiles for every mass
distribution. No representative is chosen adaptively. -/
namespace Akita.BiasCapacity
open Finset BiasBlocks BiasTemplates

def within (L U : ℕ → ℤ) (i : ℕ) (z : ℤ) := L i ≤ z ∧ z ≤ U i

set_option maxHeartbeats 700000 in
/--
id: F4695
from: [I0680, F4688, F4689, F4690, F4692, F4693, F4694, O0363, E04791, E04793]
keywords: [four profiles, edge slack, static correction, digit mass distribution]

If the endpoints have the stated slack, the correction vanishes
after recomposition for any distribution of 2849 weight units.
-/
theorem assemble (L U : ℕ → ℤ) (a K R : ℤ)
    (kn : 0 ≤ K) (lo : -1429 ≤ a) (hi : a ≤ 1420) (kr : 2849 ≤ K+R)
    (ordinary : ∀ i, i ≤ 14 → L i ≤ a ∧ a+8 ≤ U i)
    (one : ∀ v, |v| ≤ 11*R → within L U 0 (a+v))
    (two : ∀ v, |v| ≤ 11*(2849-K) → within L U 1 (a+v))
    (first : 2849-R ≤ U 13 - L 13 - 8)
    (second : K ≤ U 14 - L 14 - 8)
    (last : ∀ z, |z| ≤ 1428+11*K → within L U 15 z) :
    wins (within L U) := by
  obtain ⟨p,q,r,s⟩ := allFour a lo hi
  have mid (m : ℕ) (hm : m ≤ 2) (i : Fin 13) (z : ℤ) (lz : a ≤ z) (uz : z ≤ a+8) :
      within L U (m+i.val) z := by
    have h := ordinary (m+i.val) (by omega)
    exact ⟨h.1.trans lz,uz.trans h.2⟩
  have tail (z : ℤ) (hz : |z| ≤ 1428+11*K) : block (within L U) 15 1 z :=
    single _ _ _ (last z hz)
  have head (v : ℤ) (hv : |v| ≤ 11*R) :
      block (within L U) 0 1 (v + a*MassAxes.span 24 1) := by
    simpa [MassAxes.span,add_comm] using single _ _ _ (one v hv)
  by_cases few : K < 15
  · refine bridge _ 2 1 _ _ _ rfl r ?_ (mid 2 le_rfl) ?_
    · intro v hv
      obtain ⟨x,y,hx,hy,eq⟩ := pair (-31185) 31185 (-31185) 31185 v
        (by decide) (by decide) (by rw [abs_le] at hv; omega) (by rw [abs_le] at hv; omega)
      have h := join (within L U) 0 1 1 (a+x) (a+y)
        (single _ _ _ (one _ (by rw [abs_le]; omega)))
        (single _ _ _ (two _ (by rw [abs_le]; omega)))
      rw [← eq,show x+24*y + a*MassAxes.span 24 2 = a+x+24^1*(a+y) by
        norm_num [MassAxes.span]; ring]
      exact h
    · intro t ht
      exact tail t (by omega)
  have u := ordinary 14 (by decide)
  have high := prepend (within L U) 14 1 (L 14) (U 14) (1428+11*K)
    (fun _ l h => ⟨l,h⟩) (by omega) (by omega) (by omega) (by omega) tail
  by_cases many : K < 2300
  · refine bridge _ 1 2 _ _ _ rfl q ?_ (mid 1 (by decide)) ?_
    · exact fun v hv => head v (by omega)
    · exact fun t ht => high t (by omega)
  by_cases narrow : R < 7
  · have l := ordinary 13 (by decide)
    have full := prepend (within L U) 13 2 (L 13) (U 13) (24*(1428+11*K)-1429)
      (fun _ ll hh => ⟨ll,hh⟩) (by omega) (by omega) (by omega) (by omega) high
    refine bridge _ 0 3 _ _ _ rfl p ?_ (mid 0 (by decide)) ?_
    · intro v hv
      have z : v=0 := by rw [abs_le] at hv; omega
      exact ⟨fun _ => 0,fun i => Fin.elim0 i,by simp [BiasRecomposition.read,z,MassAxes.span]⟩
    · exact fun t ht => full t (by omega)
  refine bridge _ 1 2 _ _ _ rfl s ?_ (mid 1 (by decide)) ?_
  · exact fun v hv => head v (by omega)
  · exact fun t ht => high t (by omega)

/- A positive debit on either side of a weight place. -/
def charge (j h : ℕ) (m v : ℤ) :=
  if j ≤ h ∧ h < j+13 then v else if h=j+13 then 11*m else 0

def total (m v : Fin 3 → ℤ) (h : ℕ) :=
  ∑ j, charge j.val h (m j) (v j)

def upper (m v : Fin 3 → ℤ) (h : ℕ) :=
  32767 - total m (fun j => 23*m j-v j) h

def lower (m v : Fin 3 → ℤ) (h : ℕ) := -32768 + total m v h

/--
id: F4696
from: [I0680, F4668, E04788, E04789]
keywords: [zero padding, smaller high digit, coordinate cap, relative debit]

Each missing place contributes zero. The smaller high digit
requires at most the debit of an ordinary place on each side.
-/
theorem below (m v : Fin 3 → ℤ) (h : ℕ)
    (ok : ∀ j, 11*m j ≤ v j ∧ v j ≤ 12*m j) :
    total m v h ≤ ∑ j, v j := by
  refine Finset.sum_le_sum fun j _ => ?_
  have p := ok j
  unfold charge
  split_ifs <;> omega

set_option maxHeartbeats 600000 in
/--
id: F4697
from: [I0680, F4695, F4696, E04791, E04793]
keywords: [universal response schedule, signed places, per-degree range, sharp digit budget]

Every signed split with exact mass 2849 admits a vanishing correction
when the last input digit has a symmetric cap of eleven.
-/
theorem exactBudget (m v : Fin 3 → ℤ) (size : ∑ j, m j = 2849)
    (ok : ∀ j, 11*m j ≤ v j ∧ v j ≤ 12*m j) :
    wins (within (lower m v) (upper m v)) := by
  have p := ok 0
  have q := ok 1
  have r := ok 2
  rw [Fin.sum_univ_three] at size
  let a := -32768 + (v 0+v 1+v 2)
  refine assemble _ _ a (m 0+m 1) (m 1+m 2) (by omega)
    (by unfold a; omega) (by unfold a; omega) (by omega) ?_ ?_ ?_ ?_ ?_ ?_
  · intro i _
    have h := below m v i ok
    have e := below m (fun j => 23*m j-v j) i (fun j => by have := ok j; dsimp only; omega)
    rw [Fin.sum_univ_three] at h e
    unfold upper lower a
    omega
  · intro z hz
    rw [abs_le] at hz
    norm_num [within,lower,upper,total,Fin.sum_univ_three,charge,a]
    omega
  · intro z hz
    rw [abs_le] at hz
    norm_num [within,lower,upper,total,Fin.sum_univ_three,charge,a]
    omega
  · norm_num [lower,upper,total,Fin.sum_univ_three,charge]
    omega
  · norm_num [lower,upper,total,Fin.sum_univ_three,charge]
    omega
  · intro z hz
    rw [abs_le] at hz
    norm_num [within,lower,upper,total,Fin.sum_univ_three,charge]
    omega

/--
id: F4698
from: [I0680, F4668, F4677, F4697, E04788]
keywords: [monotone padding, coefficient mass, nonuniform endpoints, smaller budgets]

A smaller mass can be completed using artificial units in place
zero. Removing them weakens both endpoint requirements.
-/
theorem budget (m v : Fin 3 → ℤ) (size : ∑ j, m j ≤ 2849)
    (ok : ∀ j, 11*m j ≤ v j ∧ v j ≤ 12*m j) :
    wins (within (lower m v) (upper m v)) := by
  let pad (j : Fin 3) := if j=0 then 2849-∑ i, m i else 0
  let m' (j) := m j + pad j
  let v' (j) := v j + 11*pad j
  have nn (j) : 0 ≤ pad j := by unfold pad; split <;> omega
  have size' : ∑ j, m' j = 2849 := by simp [m',Finset.sum_add_distrib,pad]
  have ok' (j) : 11*m' j ≤ v' j ∧ v' j ≤ 12*m' j := by
    have p := ok j
    have h := nn j
    unfold m' v'
    omega
  have mono (x y : Fin 3 → ℤ) (h : ℕ) (xy : ∀ j, x j ≤ y j) :
      total m x h ≤ total m' y h := by
    refine Finset.sum_le_sum fun j _ => ?_
    have hv := xy j
    have he := nn j
    unfold charge m'
    split_ifs <;> omega
  obtain ⟨z,⟨b,box,val⟩,dv⟩ := exactBudget m' v' size' ok'
  refine ⟨z,⟨b,fun i => ?_,val⟩,dv⟩
  have hup := mono v v' (0+i.val) fun j => by have := nn j; unfold v'; omega
  have hdn := mono (fun j => 23*m j-v j) (fun j => 23*m' j-v' j)
    (0+i.val) fun j => by have := nn j; dsimp only [m',v']; omega
  have hh := box i
  unfold within lower upper at *
  omega

end Akita.BiasCapacity
