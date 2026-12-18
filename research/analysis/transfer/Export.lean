import Akita

/- Emit tab-separated fields for the snapshot scan. Name resolution uses the
importing environment, including namespaces nested inside a source file. -/
open Lean

private def own (env : Environment) (n : Name) : Option Name := do
  let i ← env.getModuleIdxFor? n
  let mod ← env.header.modules[i]?
  let m := mod.module
  guard ((`Akita).isPrefixOf m)
  pure m

private def names (ns : Array Name) := String.intercalate " " (ns.toList.map toString)

-- Deliberately lossy tree for candidate discovery. Project definitions and
-- variables are holes. Preserve arithmetic operators and the lambda structure.
private partial def outline (e : Expr) : String := Id.run do
  if e.isForall then return "Q(" ++ outline e.bindingDomain! ++ "," ++ outline e.bindingBody! ++ ")"
  if e.isLambda then return "L(" ++ outline e.bindingBody! ++ ")"
  if let .letE _ _ v b _ := e then return "T(" ++ outline v ++ "," ++ outline b ++ ")"
  if let .mdata _ b := e then return outline b
  let args := e.getAppArgs
  let n := e.getAppFn.constName?.getD Name.anonymous
  if n == `OfNat.ofNat then return "#"
  let label := if n.isAnonymous || (`Akita).isPrefixOf n then "_" else n.toString
  let count := if [`Eq, `LE.le, `LT.lt, `Ne, `Iff, `And, `Or, `HAdd.hAdd, `HSub.hSub,
    `HMul.hMul, `HDiv.hDiv, `HPow.hPow, `Finset.sum, `Finset.prod, `Membership.mem].contains n
    then 2 else if [`Neg.neg, `Abs.abs, `Not, `Exists, `Inv.inv, `Int.cast, `Nat.cast].contains n
    then 1 else if label == "_" then 0 else min args.size 2
  if count == 0 then return label
  let shapes := ((args.extract (args.size-count) args.size).toList.map outline)
  return label ++ "(" ++ String.intercalate "," shapes ++ ")"

private partial def tailShape : Expr → String
  | .forallE _ _ b _ => tailShape b
  | .letE _ _ _ b _ => tailShape b
  | e => outline e

set_option maxHeartbeats 0 in
run_cmd do
  let env ← getEnv
  for (n,info) in env.constants do
    let some m := own env n | continue
    let refs := ((info.value? true).map Expr.getUsedConstants).getD #[]
    let localRefs := refs.filter (fun k => (own env k).isSome)
    let typeRefs := info.type.getUsedConstants.filter (fun k => (own env k).isSome)
    let isThm := match info with | .thmInfo _ => true | _ => false
    let external := refs.filter fun k => !(own env k).isSome && !k.isInternal &&
      ((env.find? k).map fun val => match val with | .thmInfo _ => true | _ => false).getD false
    let shape := if isThm && !n.isInternal then tailShape info.type else ""
    IO.println s!"{m}\t{n}\t{isThm}\t{names localRefs}\t{names typeRefs}\t{names external}\t{shape}"
