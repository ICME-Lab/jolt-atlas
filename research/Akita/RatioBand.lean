import Akita.RatioReader

/-! I0695. An entire scale band with ordinary 15, 16, 16 bit
coordinates and one 14 bit moment. The directory can be dense. -/
namespace Akita.RatioBand
open CoarseCells CoarseMoment RatioDirection

abbrev Row := Fin 1024 → ℤ
abbrev modulus : ℕ := 2^64-59
abbrev A : ℤ := 2^26

def band (p q : ℤ) := 720995226*q ≤ p ∧ p < 805224406*q

def packet (x h : Row) :=
  ∃ p q c B t : ℤ, ∃ u l : Row,
    band p q ∧ 0 < q ∧ q ≤ 2*A+262656 ∧ |2*(p-c*q)| ≤ q ∧
    11000 ≤ B ∧ B ≤ 12284 ∧ |c-2*B*32774| ≤ 32774 ∧
    (∀ i, -16384 ≤ h i ∧ h i < 16384) ∧ -8192 ≤ t ∧ t < 8192 ∧
    (∀ i, RatioKeys.test p q c B 32774 32768 32768 (h i) (u i) (l i)) ∧
    (∀ i, (x i : ZMod modulus)=((c*h i+B*u i+l i : ℤ) : ZMod modulus)) ∧
    (moment h u 32774 A : ZMod modulus)=(t : ZMod modulus) ∧
    ((q*num x h : ℤ) : ZMod modulus)=((p*D h A : ℤ) : ZMod modulus)

/--
id: F4888
from: [I0691, I0693, I0695, F4838, F4883, E04902]
keywords: [scale band, worst-case low envelope, 1024 coordinates, public guard]

The enlarged low and signed reader alphabets allow the chosen
guard over the entire stride band.
-/
theorem window (c B : ℤ) (first : 11000 ≤ B) (last : B ≤ 12284)
    (fit : |c-2*B*32774| ≤ 32774) :
    Window (Fintype.card (Fin 1024)) A c B 32774 16384 32774
      (3*32768) 262656 8192 256 452 := by
  rw [Fintype.card_fin]
  have := abs_le.mp fit
  unfold A
  constructor <;> first | decide | omega

/--
id: F4889
from: [I0684, I0695, F4886, F4888, E04902, E04903]
keywords: [full reader, 64-bit modulus, signed bounds, exact half tie]

A bounded independent source and every integer or modular
check in the packet imply the canonical scale and code.
-/
theorem accepted (x h : Row) (src : ∀ i, |x i| ≤ 2^62) (ok : packet x h) :
    ∃ p q, valid x h A p q ∧ band p q := by
  obtain ⟨p,q,c,B,t,u,l,r,hq,limit,center,f,z,fit,hdir,tl,th,key,rep,mt,eq⟩ := ok
  refine ⟨p,q,?_,r⟩
  have := abs_le.mp fit
  have low := r.1
  apply RatioReader.verify x h u l (2^62) t p q (window c B f z fit) src
    (fun i => abs_le.mpr (by have := hdir i; omega)) key (abs_le.mpr (by omega)) rep mt
    _ _ (by omega) hq center limit (by omega) (by omega) eq
  · decide
  · norm_num [modulus]
    omega
  · rw [Fintype.card_fin]
    decide

/--
id: F4890
from: [I0684, I0692, I0695, F3039, F4756, F4761, F4844, F4850, F4887, F4888, E04902, E04903]
keywords: [full author, 64-bit modulus, canonical input, scale band, signed alphabet]

All exact ratio codes in the band have packets, with no
assumptions on the multiplicity of endpoint positions.
-/
theorem covered (x h : Row) (p q : ℤ) (ok : valid x h A p q) (reg : band p q) :
    packet x h := by
  have hq := ok.2.1
  have cert : RatioDirection.cert x h 8192 p q := ok
  have cap : RatioBox.bounded h 8192 := by
    rw [← ok.2.2.2]
    exact RatioBox.closed _ _ _ _ (by decide) ok.1 (fun z _ => upper _ _ _ _ _ cert z)
  let c := RadiusCrossing.rn p q
  let B := RadiusCrossing.rn p (2*32774*q)
  have hb := (RadiusCrossing.nearest p (2*32774*q) B (by omega)).mp rfl
  obtain ⟨low,high⟩ := reg
  have f : 11000 ≤ B := by
    by_contra! bad
    linarith only [hb.2,low,mul_le_mul_of_nonneg_right (show B ≤ 10999 by omega) hq.le,hq]
  have z : B ≤ 12284 := by
    by_contra! bad
    linarith only [hb.1,high,mul_le_mul_of_nonneg_right (show 12285 ≤ B by omega) hq.le]
  have fit : |p-2*B*32774*q| ≤ 32774*q := by
    rw [abs_le]
    constructor <;> linarith only [hb.1,hb.2]
  have prod := CoarseStride.integer p q _ _ hq fit
  have cent : |2*(p-c*q)| ≤ q := by
    rw [mul_comm c q]
    exact CoarseAuthor.half p q c hq rfl
  obtain ⟨u,l,rep,mt,v,limit,off,key⟩ := RatioReader.supply x h p q 8192 32774 32768 ok
    (window c B f z prod) (by decide) cap cent fit (by omega) (by decide)
  refine ⟨num x h,D h A,c,B,moment h u 32774 A,u,l,?_,v.2.1,limit,off,f,z,prod,
    fun i => ?_,?_,?_,key,fun i => ?_,rfl,?_⟩
  · have r := ok.2.2.1
    constructor
    · apply le_of_mul_le_mul_left _ hq
      linarith only [r,mul_le_mul_of_nonneg_right low v.2.1.le]
    · apply lt_of_mul_lt_mul_left _ hq.le
      linarith only [r,mul_lt_mul_of_pos_right high v.2.1]
  · have := abs_le.mp (cap i)
    omega
  · have := abs_le.mp mt
    omega
  · have := abs_le.mp mt
    omega
  · exact congrArg (fun y : ℤ => (y : ZMod modulus)) (rep i)
  · rw [mul_comm (D h A)]

/--
id: F4891
from: [I0684, I0695, F4889, F4890, E04902, E04903]
keywords: [equivalence, fixed scale band, canonical code, complete arithmetic reader]

The packet relation covers exactly the specified band for
independently bounded inputs. This equivalence is arithmetic.
-/
theorem exactBand (x h : Row) (src : ∀ i, |x i| ≤ 2^62) :
    packet x h ↔ ∃ p q, valid x h A p q ∧ band p q :=
  ⟨accepted x h src,fun ⟨p,q,v,b⟩ => covered x h p q v b⟩

end Akita.RatioBand
