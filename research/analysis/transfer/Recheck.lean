import Akita.CenteredLift
import Akita.BilinearUnits
import Akita.CubicRead
import Akita.ActivationControl
import Akita.FinePrefix

open Lean Meta Elab Command

-- Instantiate the original statement, ignoring its proof.
elab "signature% " target:ident : term => do
  let c ← getConstInfo target.getId
  return c.type.instantiateLevelParams c.levelParams (← mkFreshLevelMVars c.levelParams.length)

namespace Replay
open Akita Finset

open CenteredLift

theorem F0058 : signature% Akita.Parity.no_wrap := by
  intro p a b M ha hb small h
  apply distance a b 1 0 (by decide) h
  simp only [one_mul,sub_zero]
  linarith

theorem F0158 : signature% Akita.RoundTie.budget := by
  intro I inst w x hw hx
  apply cutoff _ 1 (2^24*2^29) _ (by decide) (by decide) _ (by decide)
  simpa using (project univ w x (∑ i, w i*x i) 1 0 _ _ (by simp) hw hx)

theorem F0544 : signature% Akita.HeadCover.bound := by
  intro D inst w v r b norm pos budget
  have h := project univ w v (HeadCover.dot w v) 1 0 r (HeadCover.sq v)
    (by simp [HeadCover.dot]) norm le_rfl
  rw [one_mul,sub_zero] at h
  have le := sq_le_sq.mp (h.trans budget)
  rw [abs_of_nonneg pos] at le
  exact (le_abs_self _).trans le

theorem F1114 : signature% Akita.ScoreBounds.cauchy := by
  intro I inst w v a b ha hb hw hv
  exact radii univ w v a b ha hb hw hv

theorem F2885 : signature% Akita.HeadBudget.score := by
  intro I inst x y R T hr ht hx hy
  exact radii univ x y R T hr ht hx hy

theorem F3020 : signature% Akita.VirtualSwiGLU.column := by
  intro L inst x w R m hm row bound
  apply cutoff _ 1 _ _ (by decide) hm _ (by rw [one_mul]; exact bound)
  simpa using (project univ x w (∑ i, x i*w i) 1 0 (R^2) (∑ i, w i^2)
    (by simp) row le_rfl)

theorem F3028 : signature% Akita.ActivationControl.cleared := by
  intro I inst h w c r M C L hc hm den row cert
  have rep : C*(∑ i, h i*w i)-0 = ∑ i, h i*r i*(w i*c i) := by
    rw [sub_zero,mul_sum]
    exact sum_congr rfl fun i _ => by rw [← den i]; ring
  have a := project univ (fun i => h i*r i) (fun i => w i*c i) _ C 0 _
    (∑ i, (w i*c i)^2) rep row le_rfl
  rw [sub_zero,mul_pow C L,mul_assoc] at a
  exact cutoff _ C _ _ hc hm a (by rw [mul_pow]; exact mul_lt_mul_of_pos_left cert (by positivity))

open AffineChannels BilinearUnits in
theorem F3100 : signature% Akita.BilinearUnits.product := by
  intro L inst x u g R m hm row bound
  have nn (z : L → ℤ) : 0 ≤ dot z z := sum_nonneg fun _ _ => mul_self_nonneg _
  have row' : ∑ i, (reflRow x u i)^2 ≤ (R^2)^2 * dot u u := by
    rw [show ∑ i, (reflRow x u i)^2 = dot (reflRow x u) (reflRow x u) by simp [pow_two,dot],
      reflection]
    exact mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (nn x) row 2) (nn u)
  have h := project univ (reflRow x u) g (dot (reflRow x u) g) 1 0 _ (dot g g)
    (by simp [dot]) row' (by simp [dot,pow_two])
  rw [sub_zero] at h
  have cap := cutoff _ 1 _ _ (by decide) hm h (by rw [one_mul]; exact bound)
  rw [← show |(2:ℤ)| = 2 by decide, ← abs_mul, chord]
  apply (abs_add_le ..).trans
  rw [abs_mul,abs_of_nonneg (nn x)]
  exact add_le_add cap (mul_le_mul_of_nonneg_right row (abs_nonneg _))

theorem F3197 : signature% Akita.WeakDivision.integer := by
  intro P q a z K B hz ha room eqn
  apply distance a ((q:ℤ)*z) 1 0 (by decide) (by push_cast; exact eqn)
  simp only [one_mul,sub_zero,abs_mul,abs_of_nonneg (by positivity : (0:ℤ) ≤ q)]
  exact (add_le_add ha (mul_le_mul_of_nonneg_left hz (by positivity))).trans_lt room

theorem F3325 : signature% Akita.CubicRead.component := by
  intro I inst d u x M V hd hv
  have row : ∑ i, (d i*u i)^2 ≤ M^2*∑ i, (u i)^2 := by
    rw [mul_sum]
    exact sum_le_sum fun i _ => by
      rw [mul_pow]
      exact mul_le_mul_of_nonneg_right (sq_le_sq.mpr ((hd i).trans (le_abs_self _))) (sq_nonneg _)
  simpa using (project univ (fun i => d i*u i) x (∑ i, d i*u i*x i) 1 0 _ _ (by simp) row hv)

theorem F4422 : signature% Akita.FinePrefix.bridge := by
  intro x y z C hx hy hz room eq
  apply distance x (y+z) 1 0 (by decide) eq
  simp only [one_mul,sub_zero]
  linarith only [hx,hy,hz,abs_add_le y z,room]

theorem F4425 : signature% Akita.FinePrefix.projection := by
  intro n x w cap b e h nb
  apply cutoff _ 1 _ _ (by decide) nb _ (by rw [one_mul]; exact h)
  simpa [SquaredRadius.dot] using (project univ x w (∑ i, x i*w i) 1 0 cap
    (SquaredRadius.energy w) (by simp) e le_rfl)

end Replay

-- Compare at arbitrary universe levels. Check every project helper, too.
set_option maxHeartbeats 0 in
run_cmd liftTermElabM do
  let targets := [
    (`Replay.F0058,`Akita.Parity.no_wrap),
    (`Replay.F0158,`Akita.RoundTie.budget),
    (`Replay.F0544,`Akita.HeadCover.bound),
    (`Replay.F1114,`Akita.ScoreBounds.cauchy),
    (`Replay.F2885,`Akita.HeadBudget.score),
    (`Replay.F3020,`Akita.VirtualSwiGLU.column),
    (`Replay.F3028,`Akita.ActivationControl.cleared),
    (`Replay.F3100,`Akita.BilinearUnits.product),
    (`Replay.F3197,`Akita.WeakDivision.integer),
    (`Replay.F3325,`Akita.CubicRead.component),
    (`Replay.F4422,`Akita.FinePrefix.bridge),
    (`Replay.F4425,`Akita.FinePrefix.projection)]
  let env ← getEnv
  for (fresh,old) in targets do
    let a ← getConstInfo fresh
    let b ← getConstInfo old
    unless a.levelParams.length == b.levelParams.length &&
      (← isDefEq a.type (b.type.instantiateLevelParams b.levelParams
        (a.levelParams.map Level.param))) do
      throwError "different signature {fresh}"
    let mut stack := [fresh]
    let mut seen : NameSet := {}
    while !stack.isEmpty do
      let n := stack.head!
      stack := stack.tail!
      if seen.contains n then continue
      seen := seen.insert n
      if targets.any (fun p => p.2 == n) then throwError "dependency on original {n}"
      let c ← getConstInfo n
      for j in c.getUsedConstantsAsSet do
        if let some idx := env.getModuleIdxFor? j then
          if !(`Akita).isPrefixOf env.header.modules[idx]!.module then continue
        stack := j :: stack
    let axioms ← collectAxioms fresh
    unless axioms.all (fun x => [`propext,`Classical.choice,`Quot.sound].contains x) do
      throwError "unexpected axioms {axioms}"
    let deps := seen.toList.filter (fun n => (`Akita.CenteredLift).isPrefixOf n)
    if deps.isEmpty then throwError "missing transfer {fresh}"
    IO.println s!"{fresh} = {old} via {deps} axioms {axioms}"
