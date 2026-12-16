import Akita.CoarseWinner

/-! I0486. Optimize the transferable integer threshold at a coarse anchor. -/
namespace Akita.DirectionalCover
open HeadCover HeadThreshold Finset
variable {D : Type*} [Fintype D]

/--
id: F3307
from: [I0486, F0543, F0544, F0563, E03449]
keywords: [Gram determinant, orthogonal complement, integer Cauchy, vocabulary cover]

Use the integer residuals after projecting both vectors away from y.
-/
theorem gram (y w u : D → ℤ) (pos : 0 < HeadCover.sq y) :
    (HeadCover.sq y * dot w u - dot y w * dot y u)^2 ≤
    (HeadCover.sq y * HeadCover.sq w - dot y w^2) *
    (HeadCover.sq y * HeadCover.sq u - dot y u^2) := by
  let A := HeadCover.sq y
  let f := fun x => diff A (dot y x) x y
  have eq (x) : HeadCover.sq (f x) = A*(A * HeadCover.sq x - dot y x^2) := by
    dsimp [f]
    rw [distance]
    dsimp [A]
    ring
  have comm (x z : D → ℤ) : dot x z = dot z x :=
    sum_congr rfl fun i _ => mul_comm _ _
  have same : dot y y = A := by simp only [A, dot, HeadCover.sq, pow_two]
  have p : dot (f w) (f u) = A * (A * dot w u - dot y w * dot y u) := by
    dsimp [f]
    rw [error,comm _ u,comm _ y,error,error,comm u w,comm u y,same]
    ring
  have q : dot (f w) (f u)^2 ≤ HeadCover.sq (f w) * HeadCover.sq (f u) :=
    sum_mul_sq_le_sq_mul_sq univ _ _
  rw [p,eq,eq,mul_pow,mul_mul_mul_comm A _ A,←pow_two] at q
  exact le_of_mul_le_mul_left q (pow_pos pos 2)

/--
id: F3308
from: [I0486, F3307, E03449, E03450]
keywords: [one-sided comparison, norm bucket, integer failure, near tie]

A violating integer score must reach H. Its remaining orthogonal budget
can only shrink as it goes further past this nonnegative threshold.
-/
theorem necessary (y w u : D → ℤ) (E H : ℤ)
    (ha : 0 < HeadCover.sq y) (hb : 0 ≤ dot y u)
    (he : HeadCover.sq w ≤ E) (hh : 0 ≤ H) (bad : H ≤ dot y w) :
    H^2 ≤ HeadCover.sq y * E ∧
    H * dot y u - HeadCover.sq y * dot w u ≤
      (Nat.sqrt (((HeadCover.sq y * E - H^2) *
        (HeadCover.sq y * HeadCover.sq u - dot y u^2)).toNat) : ℤ) := by
  have cs (v : D → ℤ) : dot y v^2 ≤ HeadCover.sq y * HeadCover.sq v :=
    sum_mul_sq_le_sq_mul_sq univ y v
  have hw := pow_le_pow_left₀ hh bad 2
  have ee := mul_le_mul_of_nonneg_left he ha.le
  have room := hw.trans ((cs w).trans ee)
  refine ⟨room,?_⟩
  let z := HeadCover.sq y * dot w u - dot y w * dot y u
  let M := (HeadCover.sq y * E - H^2) * (HeadCover.sq y * HeadCover.sq u - dot y u^2)
  have dz : z^2 ≤ M := (gram y w u ha).trans
    (mul_le_mul_of_nonneg_right (sub_le_sub ee hw) (sub_nonneg.mpr (cs u)))
  have dm := (sq_nonneg z).trans dz
  have root : z.natAbs ≤ M.toNat.sqrt := by
    rw [Nat.le_sqrt']
    have g : (z.natAbs : ℤ)^2 ≤ (M.toNat : ℤ) := by
      rw [Int.natCast_natAbs,sq_abs,Int.toNat_of_nonneg dm]
      exact dz
    exact_mod_cast g
  have lim : |z| ≤ (M.toNat.sqrt : ℤ) := by
    rw [← Int.natCast_natAbs]
    exact_mod_cast root
  change _ ≤ (M.toNat.sqrt : ℤ)
  have v := (abs_le.mp lim).1
  dsimp [z] at v
  linarith [mul_le_mul_of_nonneg_right bad hb]

def cap (A B C E H : ℤ) : ℤ :=
  (H*B - (Nat.sqrt (((A*E-H^2)*(A*C-B^2)).toNat) : ℤ) - 1) / A

/--
id: F3309
from: [I0486, F3308, E03450]
keywords: [directional cover, exact floor, integer slack, coarse vocabulary]

A small radius can exclude a failure on its own. The other case uses
two floors and the unit gap on the integer projection.
-/
theorem exclude (y w u : D → ℤ) (E H : ℤ)
    (ha : 0 < HeadCover.sq y) (hb : 0 ≤ dot y u)
    (he : HeadCover.sq w ≤ E) (hh : 0 ≤ H)
    (ok : H^2 ≤ HeadCover.sq y * E →
      dot w u ≤ cap (HeadCover.sq y) (dot y u) (HeadCover.sq u) E H) :
    dot y w < H := by
  by_contra! h
  obtain ⟨room,low⟩ := necessary y w u E H ha hb he hh h
  have top := (Int.le_ediv_iff_mul_le ha).mp (ok room)
  rw [mul_comm (dot w u)] at top
  omega

/--
id: F3310
from: [I0486, F3303, F3304, F3309, E03453]
keywords: [negative displacement, group minimum, selective incidence, exception comparison]

A lower cap and one signed displacement suffice for many queries.
Even a negative displacement needs an exact check only for members
that fail the relaxed cap.
-/
theorem member (y w u : D → ℤ) (E H L r a : ℤ)
    (ha : 0 < HeadCover.sq y) (hb : 0 ≤ dot y u)
    (he : HeadCover.sq w ≤ E) (hh : 0 ≤ H)
    (link : L - dot w u = r + a) (lo : 0 ≤ r)
    (direct : H^2 ≤ HeadCover.sq y * E →
      cap (HeadCover.sq y) (dot y u) (HeadCover.sq u) E H < L - a → dot y w < H) :
    dot y w < H := by
  by_cases room : H^2 ≤ HeadCover.sq y * E
  · by_cases good : L-a ≤ cap (HeadCover.sq y) (dot y u) (HeadCover.sq u) E H
    · exact exclude y w u E H ha hb he hh (fun _ => by omega)
    exact direct room (lt_of_not_ge good)
  exact exclude y w u E H ha hb he hh (fun h => (room h).elim)

/--
id: F3311
from: [I0486, F3309, E03450]
keywords: [one-dimensional counterexample, zero discriminant, strict upper bound]

Dropping the minus one accepts a forbidden equality even at an exact anchor.
-/
theorem strict : cap 1 1 1 1 1 = 0 ∧
    ∃ y w u : Fin 1 → ℤ, dot y w = 1 ∧ dot w u = 1 ∧ HeadCover.sq w = 1 ∧
    HeadCover.sq y = 1 ∧ dot y u = 1 ∧ HeadCover.sq u = 1 := by
  refine ⟨by decide,fun _ => 1,fun _ => 1,fun _ => 1,?_⟩
  norm_num [HeadCover.sq,dot]

end Akita.DirectionalCover
