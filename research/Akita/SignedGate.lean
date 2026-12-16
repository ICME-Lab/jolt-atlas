import Akita.FFNGram

/-! I0458. Signed bounds on the two ends of a gate sum and
asymmetric lifting with a single signed output word. -/
namespace Akita.SignedGate
open Finset AffineChannels FFNGram
variable {I J : Type*} [Fintype I] [Fintype J]

/--
id: F3132
from: [I0458, F3124, E03239]
keywords: [SiLU, signed grid, half slope, nearest integer, identity tail]

Use the segment between zero and the rounded address. -/
theorem segment (g f : ℤ)
    (h : min 0 ((g+32)/64) ≤ f ∧ f ≤ max 0 ((g+32)/64)) :
    |128*f-g| ≤ |g|+64 := by
  simp only [abs_eq_max_neg] at *
  omega

/--
id: F3133
from: [I0458, E03239, E03242]
keywords: [Young inequality, dyadic coefficients, cross term, diagonal scaling]

A pair of positive dyadic multipliers can cover the cross term
without forming a square root in the inference relation. -/
theorem young (u g a b k : ℤ) (ha : 0 ≤ a) (hb : 0 ≤ b)
    (h : k^2 ≤ a*b) : 2*k * |u| * |g| ≤ a*u^2+b*g^2 := by
  apply le_of_sq_le_sq _ (by positivity)
  have t := mul_le_mul_of_nonneg_right h (show 0 ≤ u^2*g^2 by positivity)
  simp only [mul_pow,sq_abs]
  nlinarith only [t,sq_nonneg (a*u^2-b*g^2)]

def quad (k d a b u g : ℤ) := |d| * (a*u^2+b*g^2)+2*k*d*u*g

/--
id: F3134
from: [I0458, F3132, F3133, E03239, E03242]
keywords: [one-sided bound, signed Down, gate product, quadratic form]

Set d to the signed Down weight or its negation. Only the
rounding correction uses the absolute Up value separately. -/
theorem term (k d a b u g f : ℤ) (hk : 0 ≤ k) (ha : 0 ≤ a) (hb : 0 ≤ b)
    (hc : k^2 ≤ a*b)
    (hf : min 0 ((g+32)/64) ≤ f ∧ f ≤ max 0 ((g+32)/64)) :
    256*k*(d*(u*f)) ≤ quad k d a b u g + 128*k*(|d| * |u|) := by
  have h := (le_abs_self (d*u*(128*f-g))).trans (by
    rw [abs_mul,abs_mul]
    exact mul_le_mul_of_nonneg_left (segment g f hf)
      (mul_nonneg (abs_nonneg _) (abs_nonneg _)) :
    |d*u*(128*f-g)| ≤ |d| * |u| * (|g|+64))
  have h₁ := mul_le_mul_of_nonneg_left h (show 0 ≤ 2*k by positivity)
  have h₂ := mul_le_mul_of_nonneg_left (young u g a b k ha hb hc) (abs_nonneg d)
  unfold quad
  linarith only [h₁,h₂]

def cell (k d a b : ℤ) (u g : I → ℤ) (p : I × I) :=
  |d| * (a*pair u u p + b*pair g g p) + k*d*(pair u g p + pair g u p)

def mat (k : ℤ) (d a b : J → ℤ) (u g : J → I → ℤ) (p : I × I) :=
  ∑ j, cell k (d j) (a j) (b j) (u j) (g j) p

private theorem add (x y z : I → ℤ) :
    dot x (fun i => y i+z i) = dot x y + dot x z := by
  simp only [dot,mul_add,sum_add_distrib]

private theorem scale (x y : I → ℤ) (a : ℤ) :
    dot x (fun i => a*y i) = a*dot x y := by
  simp only [dot,mul_sum]
  exact sum_congr rfl fun _ _ => by ring

/--
id: F3135
from: [I0458, F3119, F3129, F3134, E03239]
keywords: [integer matrix, Frobenius norm, signed Up and Gate, register weights]

The whole quadratic contribution is one product against an
outer square. It uses both orientations of the mixed pair. -/
theorem combine (k : ℤ) (d a b : J → ℤ) (u g : J → I → ℤ) (x : I → ℤ) :
    dot (pair x x) (mat k d a b u g) =
    ∑ j, quad k (d j) (a j) (b j) (dot x (u j)) (dot x (g j)) := by
  have e : dot (pair x x) (mat k d a b u g) =
      ∑ j, dot (pair x x) (cell k (d j) (a j) (b j) (u j) (g j)) := by
    simp only [dot,mat,mul_sum]
    rw [sum_comm]
  rw [e]
  apply sum_congr rfl
  intro j _
  unfold cell quad
  simp only [add,scale,tensor]
  ring

/--
id: F3136
from: [I0458, F3020, F3119, F3135, E03239, E03243]
keywords: [Frobenius upper bound, symmetric matrix, integer certificate, common radius]

A sum of squares of registered matrix entries bounds the entire
quadratic. The claimed integer bound can use a floor root. -/
theorem frobenius (x : I → ℤ) (w : I × I → ℤ) (L P : ℤ) (hp : 0 ≤ P)
    (hx : dot x x ≤ L^2) (hw : L^4 * dot w w < (P+1)^2) :
    dot (pair x x) w ≤ P := by
  have row : dot (pair x x) (pair x x) ≤ L^4 := by
    rw [tensor,← pow_two]
    have e := pow_le_pow_left₀ (show 0 ≤ dot x x from
      sum_nonneg fun _ _ => mul_self_nonneg _) hx 2
    rw [← pow_mul] at e
    exact e
  have h : dot (pair x x) w ^ 2 ≤ dot (pair x x) (pair x x) * dot w w := by
    simpa only [dot,pow_two] using sum_mul_sq_le_sq_mul_sq univ (pair x x) w
  have t := h.trans_lt ((mul_le_mul_of_nonneg_right row
    (show 0 ≤ dot w w from sum_nonneg fun _ _ => mul_self_nonneg _)).trans_lt hw)
  by_contra! ne
  exact t.not_ge (pow_le_pow_left₀ (by omega : 0 ≤ P+1) (by omega) 2)

/--
id: F3137
from: [I0458, F3121, F3134, F3135, F3136, E03239, E03242, E03243]
keywords: [one-sided envelope, integer projection, common input, signed matrix]

Combine the symmetric matrix and a bound on absolute Up mass.
Changing d to its negation gives the other end independently. -/
theorem upper (k L P M : ℤ) (d a b f : J → ℤ) (u g : J → I → ℤ) (x : I → ℤ)
    (hk : 0 ≤ k) (hp : 0 ≤ P) (hx : dot x x ≤ L^2)
    (ha : ∀ j, 0 ≤ a j) (hb : ∀ j, 0 ≤ b j) (hc : ∀ j, k^2 ≤ a j*b j)
    (hf : ∀ j, min 0 ((dot x (g j)+32)/64) ≤ f j ∧ f j ≤ max 0 ((dot x (g j)+32)/64))
    (hm : (∑ j, |d j| * |dot x (u j)|) ≤ M)
    (hw : L^4 * dot (mat k d a b u g) (mat k d a b u g) < (P+1)^2) :
    256*k*(∑ j, d j*(dot x (u j)*f j)) ≤ P + 128*k*M := by
  have h := frobenius x (mat k d a b u g) L P hp hx hw
  rw [combine] at h
  apply le_trans _ (add_le_add h (mul_le_mul_of_nonneg_left hm (by positivity : 0 ≤ 128*k)))
  rw [mul_sum,mul_sum,← sum_add_distrib]
  exact sum_le_sum fun j _ => term _ _ _ _ _ _ _ hk (ha j) (hb j) (hc j) (hf j)

/--
id: F3138
from: [I0458, F0058, F0333, F3026, E03238, E03242, E03244]
keywords: [asymmetric lift, interval overlap, opposite endpoints, modulus]

Distinct intervals for the computed and reconstructed integers
can even permit a full machine word of reconstructions. -/
theorem intervals {p : ℕ} (x y a b c d : ℤ)
    (hx : a ≤ x ∧ x ≤ b) (hy : c ≤ y ∧ y ≤ d)
    (l : b-c < p) (r : d-a < p)
    (e : (x : ZMod p) = (y : ZMod p)) : x=y := by
  have hd := (ZMod.intCast_eq_intCast_iff_dvd_sub _ _ p).mp e
  have z := Int.eq_zero_of_dvd_of_natAbs_lt_natAbs hd (by omega)
  omega

/--
id: F3139
from: [I0458, F3026, F3138, E03243, E03245]
keywords: [signed bias, two short remainders, fp64, exact quotient, rounding]

Shift the quotient by 2^28 into a signed 32-bit word. Two full
16-bit remainder pieces suffice over the given signed envelope. -/
theorem lift (x y a b : ℤ)
    (hx : -10157667644275083161 ≤ x ∧ x ≤ 6228066523695970725)
    (hy : -(2^31) ≤ y ∧ y < 2^31)
    (ha : 0 ≤ a ∧ a < 65536) (hb : 0 ≤ b ∧ b < 65536)
    (e : (x : ZMod RoundTie.P) =
      ((2^32*(y-2^28)+a+65536*b-2^31 : ℤ) : ZMod RoundTie.P)) :
    y-2^28=(x+2^31)/2^32 ∧ a+65536*b=(x+2^31)%2^32 := by
  have t := intervals x _ _ _ (2^32*(-(2^31)-2^28)-2^31)
    (2^32*(2^31-2^28)-2^31-1) hx (by omega) (by decide) (by decide) e
  omega

/--
id: F3140
from: [I0458, F3027, F3139, E03243, E03245]
keywords: [signed quotient completeness, interval shift, rounding]

Every numerator covered by this envelope has an admitted word. -/
theorem complete (x : ℤ)
    (hx : -10157667644275083161 ≤ x ∧ x ≤ 6228066523695970725) :
    -(2^31) ≤ (x+2^31)/2^32+2^28 ∧ (x+2^31)/2^32+2^28 < 2^31 := by
  omega

/--
id: F3141
from: [I0458, F3028, F3135, F3136, E03247]
keywords: [cleared input, integer quadratic, signed matrix, diagonal multiplier]

Use the matrix on a common integer multiple of the normalized
row. Remove both factors before rounding the upper bound. -/
theorem clear (k C L P : ℤ) (d a b U G : J → ℤ) (u g : J → I → ℤ) (x : I → ℤ)
    (hc : 0 < C) (hp : 0 ≤ P) (hx : dot x x ≤ (C*L)^2)
    (hu : ∀ j, dot x (u j) = C*U j) (hg : ∀ j, dot x (g j) = C*G j)
    (hw : L^4 * dot (mat k d a b u g) (mat k d a b u g) < (P+1)^2) :
    (∑ j, quad k (d j) (a j) (b j) (U j) (G j)) ≤ P := by
  have eq : dot (pair x x) (mat k d a b u g) =
      C^2 * ∑ j, quad k (d j) (a j) (b j) (U j) (G j) := by
    rw [combine,mul_sum]
    apply sum_congr rfl
    intro j _
    rw [hu,hg]
    unfold quad
    ring
  have bound : (C*L)^4 * dot (mat k d a b u g) (mat k d a b u g) <
      (C^2*(P+1)-1+1)^2 := by
    rw [sub_add_cancel,mul_pow,mul_pow,← pow_mul,mul_assoc]
    exact mul_lt_mul_of_pos_left hw (by positivity)
  have t := frobenius x _ (C*L) (C^2*(P+1)-1)
    (by
      have he : 0 < C^2*(P+1) := by positivity
      omega) hx bound
  rw [eq] at t
  by_contra! bad
  have n := mul_le_mul_of_nonneg_left (Int.add_one_le_iff.mpr bad) (sq_nonneg C)
  omega

/--
id: F3142
from: [I0458, F3028, F3134, F3137, F3141, E03247]
keywords: [diagonal SwiGLU, one-sided bound, physical projection, nearest table]

The cleared certificate tests the actual integer addresses and
unscaled raw Up values consumed by the activation rule. -/
theorem original (k C L P M : ℤ) (d a b U G f : J → ℤ) (u g : J → I → ℤ) (x : I → ℤ)
    (hk : 0 ≤ k) (hc : 0 < C) (hp : 0 ≤ P) (hx : dot x x ≤ (C*L)^2)
    (hu : ∀ j, dot x (u j) = C*U j) (hg : ∀ j, dot x (g j) = C*G j)
    (ha : ∀ j, 0 ≤ a j) (hb : ∀ j, 0 ≤ b j) (hab : ∀ j, k^2 ≤ a j*b j)
    (hf : ∀ j, min 0 ((G j+32)/64) ≤ f j ∧ f j ≤ max 0 ((G j+32)/64))
    (hm : (∑ j, |d j| * |U j|) ≤ M)
    (hw : L^4 * dot (mat k d a b u g) (mat k d a b u g) < (P+1)^2) :
    256*k*(∑ j, d j*(U j*f j)) ≤ P + 128*k*M := by
  have h := clear k C L P d a b U G u g x hc hp hx hu hg hw
  apply le_trans _ (add_le_add h (mul_le_mul_of_nonneg_left hm (by positivity : 0 ≤ 128*k)))
  rw [mul_sum,mul_sum,← sum_add_distrib]
  exact sum_le_sum fun j _ => term _ _ _ _ _ _ _ hk (ha j) (hb j) (hab j) (hf j)

end Akita.SignedGate
