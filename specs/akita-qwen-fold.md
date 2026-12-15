# Akita による Qwen3 の第1層と因果的な応答の検証実験

| Field | Value |
|---|---|
| Author(s) | @ClankPan |
| Created | 2026-12-14 |
| Status | proposed |
| PR | |
| Depends on | — |
| Supersedes | — |

Status is `proposed` until merge and `implemented` at merge. The spec freezes at merge. The code is the source of truth for subsequent behavior.

## Summary

量子化で既に生じる短い整数をそのまま Akita の証人に使い、複数の行列の積を少数の開示にまとめられる条件を調べる。実験の対象は公開の Qwen3-0.6B の第1層と、短い応答の全28層である。以下の寸法、範囲、公開境界はこの実験の暫定条件とする。

## Intent

### Goal

既存の整数推論で1,024トークン目に得る第1層の出力を、重み行列にも証人表にもアクセスしない別プロセスで検証する。さらに、確定したトークン列の因果的な再計算で全層を一度通し、応答の各位置の貪欲選択を一つの証明にまとめる。検証に使う全ての多項式コミットメントは Akita とする。

### Invariants

- 基準は [QWEN3S13 の生成処理](../bench/qwen3_segment_input.py)、[順伝播](../cuda/qwen/forward.cu)、[Attention](../cuda/qwen/attention.cu)。この実験では通常の Atlas ONNX の演算、スケール、テーブル、パディング、証明形式を変更しない。Q10 変換、Q14 逆数、Q4 位置回転とゲート、除算の向き、表の飽和を独立の整数計算と照合する。
- モデルと依頼の固定は検証者の責任。カタログ、登録済み重みのコミットメント、第1層の実験では ID 列、ID 昇順の埋め込みと公開定数を検証者が選んだダイジェストに照合する。登録時のモデルの取得元と変換の正しさは外部で確認する。公開の入力を差し替えて別の問題の正しい証明を出すだけでは通らないようにする。
- 開示前に補助値、桁のコミットメントと最終出力を固定する。行ごとの混合と制約ごとの混合はその後に行う。読出し、範囲、積を束ね、重みと桁の終端それぞれの点・値を Akita の検証器に渡す。末尾データのある記録や標準形でない係数は拒否する。
- 同じトークンの集約は同じ入力に同じ演算を施す範囲に限る。K は位置ごとに回転してからスコアを計算する。V は ID ごとに指数を足し、ヘッドごとの分子を求めてから一度だけ丸める。分子と分母を元の順での計算と照合する。
- 体の上の等式を整数に戻す条件は [RoundTie](../research/Akita/RoundTie.lean)、桁と幅の条件は [Octal](../research/Akita/Octal.lean)で確認する。上限の外では拒否する。分岐の固定、Fiat–Shamir の構成、Akita の安全性への帰着は別途レビューを要する。

### Non-Goals

1,024トークンの28層証明、サンプリングや自然言語の正しさの保証、秘匿化、学習、別の量子化との精度比較、GPU での時間とピークメモリの同等性は後続の評価対象とする。制約を満たす全入力で短い補助値を送れるとは仮定しない。

## Evaluation

### Acceptance Criteria

- [x] 公開出力、順序を保った1点の出力読出し、第1層最終位置の3つを別の記録として検証できる。
- [x] 元の1,024行の直接計算と、ID を集約する計算で射影および Attention の整数結果が一致する。最後の1,024成分を固定した参照結果と比較する。
- [x] 2個の終端主張について点と値を別々に変える試験、登録と入力、補助値、出力、記録の変更を拒否する。丸めが同じでも元の整数が違えば、乱数を再計算した等式検査に失敗する。
- [x] 未変更の公開 Akita で再生成し、検証に必要なファイルを保存する。後段に送る桁数と実際に送信するバイト数、検証者が保持する登録情報を区別する。
- [x] 28層の英語と日本語で、逐次生成と既知の応答の一括処理を全射影と全語彙の内積で照合する。語彙の入力と出力を同じ登録に拘束し、検証者が先に決めた応答の全 ID を検査する。
- [x] 同じ登録と同じ桁容量で独立の1位置証明を作る。証明の全バイトと追加計算を比較する。
- [x] 既知のチャット応答を最初の EOS まで検証する。第10、20、28層と語彙射影の直後に別々の桁表をコミットし、4表の点を共有する。[停止条件](../research/intents/I0090-stop.md)と[同時実行の境界](../research/intents/I0091-stream.md)に従い、保存時とストリーム時の証明を比較する。
- [x] 同じ2件からゲートと up の中間値を外し、[量子化の整数条件](../research/intents/I0093-product.md)と[追加する表の条件](../research/intents/I0094-mlp.md)を検査する。符号付き桁の追加、帰着、開示と、減る通信と検証作業を両方記録する。
- [x] 元の桁を3ビットで保持し、途中の評価表を作らずに複数ラウンドを進める。同じ開示の全バイト、表の容量、走査と乱数依存の計算を比較する。
- [x] 固定重みから乱数に依存しないアドレスを得られる条件、語彙の再読込み、入力と応答の長さによる費用の違いを確認する。
- [x] 埋め込みと出力の語彙射影が同じ重みを使うことを利用して、行を先に検査する方式と後に検査する方式を同じ入力で比較する。
- [x] 同一の乱数と重みの行縮約について、短い整数の積和に変える条件を検証し、Apple GPU で分離した時間を比べる。全体の実行時間と混同しない。
- [x] 範囲検査のラウンドのうち最初に多数の積を実行する部分で、組の分布、モーメント、表の展開時点を比較し、追加処理も測る。

- [x] Akita の係数パッキングが使う途中の値を[LLM の帰着から直接渡す方式](../research/intents/I0103-aligned.md)について、実際のカタログの全群で標準計算と照合し、表の配置変更の費用を併記する。
- [x] [同じ重みの配置](../research/intents/I0105-shared-source.md)で Akita の登録と開示、選択済みの語彙区画の再利用、GPU での行縮約を行う。2件目に使う重みのファイルと複製を点検する。
- [x] [依頼ごとに検証できる2件の開示](../research/intents/I0106-pair.md)で、相手の依頼と中間値を持たない検証者が受理できることを確認する。位置、要約、評価、相手のコミットメントを変更し、共通部分の保存と配信の費用を分ける。
- [x] [正規化と位置回転の整数結果](../research/intents/I0110-rotation.md)を保ち、中間の商を送らない条件を検査する。2件で同じ配置の3枚の桁表について Akita の開示を実行し、Attention の算術の証明とは区別する。

- [x] [同じ点で開く複数の列](../research/intents/I0111-columns.md)を初めから同じ Akita の群に入れる。標準のプランナーで根と再帰の費用を求め、1件ずつ開いた推論の登録から独立検証までを日英で試す。各列の評価を元の順で拘束し、誤った値と順序を拒否する。
- [x] 群を変えても、行縮約と部分評価を Akita と共有できる配置を検討する。GPU の測定値と配列の大きさ、プロセス全体の費用を区別する。
- [x] [低ビットの重みと乱数の剰余類](../research/intents/I0112-lanes.md)から負巡回積の中間和の上限を求める。同一の実証明で GPU と Akita の応答を比較し、短い加算を使える範囲と効果を検査する。
- [x] [同じ重みで2件の検証を行う構成](../research/intents/I0113-bundle.md)で、重み1群と各依頼の桁1群ずつを一括開示する。開示の共有と各依頼の単独検証に必要な情報を別々に計測する。
- [x] [3ビットのまま保持した桁](../research/intents/I0114-packed-response.md)から GPU で根の応答を計算する。単独と2件の全配置で標準の開示と一致するかを確認する。
- [x] [2組の上位桁とゲート](../research/intents/I0115-paired-limbs.md)を同じ表で検査する。元の丸めと同一か、表1枚の削減と引き換えに何が増えるかを単独と2件で調べる。
- [x] [証明の段階とラウンド別の費用](../research/intents/I0116-profile.md)を同じ条件で比較し、常駐メモリと転送用の配列、GPU とプロセスの計測を区別する。
- [x] [下位桁の線形項を先に縮約](../research/intents/I0117-low-projection.md)する条件と限界を示す。範囲検査を含む実際の証明で、元の各ラウンドとの一致と時間、メモリを検査する。
- [x] [ゲートの第1ラウンドの整数格子](../research/intents/I0118-small-grid.md)と無限遠での係数を検証する。乱数を引いた後と処理を分け、証明と独立検証で照合する。
- [x] [入力を共有する重み検査](../research/intents/I0119-weight-basis.md)の成立条件と限界を確かめる。既存の2次式を使う対照と比べ、Akita で必要な値、証明と独立検証を照合する。
- [x] [Akita 開示の各段](../research/intents/I0120-opening.md)を実際の重みと桁で集計し、元の LLM の構造を利用できる費用と区別する。
- [x] [アプリケーションと開示の桁幅を分ける](../research/intents/I0121-opening-basis.md)条件を検証する。同じ重みと証人で公式の計画が許す形状と実費を比較する。
- [x] [新しい登録と開示](../research/intents/I0122-new-registration.md)で生じる配置の変更を検証する。証明生成、単独の検証、共同の両側の検証と測定で比較する。

- [x] [位置の重みとゲートの分割](../research/intents/I0123-panels.md)が全体の等式を保つ条件、境界をまたぐ相殺の反例と表の必要数を示す。
- [x] [長い因果列](../research/intents/I0124-prefill.md)で位置と重みの共有を保ち、実モデルの全層と複数出力を独立に検証する。実測とサイズからの推定を分ける。

- [x] [整数 Attention](../research/intents/I0125-exact-attention.md)で、丸めを変えずに省ける項と GPU 上での費用、独立した検証器での費用を調べる。

- [x] [2次拡大体で平方を使う範囲検査と4桁のゲート表](../research/intents/I0126-square-charts.md)を同一証明上で比較し、時間と追加領域の両方を測る。

- [x] [1,001個の連続予測](../research/intents/I0127-long-reply.md)を全語彙で検証する。固定長の主張と終了を含む主張を分けて拘束し、実際の表、計算量とメモリを照合する。

- [x] [桁とゲートで係数を共有する集計](../research/intents/I0128-shared-bins.md)を、並列化と分割に分けて比較し、元の証明と全バイト照合する。

- [x] [推論から3ビットの証人を直接作る経路](../research/intents/I0129-trace.md)で公開トークンから独立検証までを測り、元の全ての桁と証明に照合する。

- [x] [共通の末尾6座標の誤差](../research/intents/I0130-suffix.md)を場合分けして評価し、固定した表に対する1回の上界と、非対話化を含む全体の保証を区別する。

- [x] [既知の埋め込み行と語彙の上界](../research/intents/I0131-head-cover.md)を実際の長い出力で評価し、検証側の追加積数と代表位置の選定費を分ける。

- [x] [語彙の検査の代表と座標変換](../research/intents/I0132-head-metric.md)を同じ整数の上界で比較し、実際に省ける桁と追加の登録を区別する。

- [x] [同点処理を含む語彙の上界を直接検証する方式](../research/intents/I0133-certified-head.md)を登録から独立検証まで試す。割当と上界を信用しない。既存方式も残す。

- [x] [生成時の最大値を使う場合](../research/intents/I0134-decode-max.md)の生成への負担、証明で省ける積と、記録を渡さない独立検証を調べる。

- [x] [3ビットの内部コミット](../research/intents/I0135-inner.md)を標準の処理と照合し、変換準備を含む時間とピークを測る。

- [x] [極値の早期確定](../research/intents/I0136-extrema.md)と上流の厳密な範囲判定を比較し、2つの端が存在しない例も試す。

- [x] [3ラウンド目の分数による表引き](../research/intents/I0137-rational.md)と従来の加算・乗算で得る全ての標本を照合し、実際に減る処理とメモリを比較する。

- [x] [1,024個から次の1個の判定と重みの再使用](../research/intents/I0138-independent.md)を、終了トークン以外、順序を替えた依頼と他の開示の混入について検査する。

- [x] [途中で値を合流・確定させる24回の和の検査](../research/intents/I0139-transcript.md)を、適応的なメッセージと最後の開示の条件から評価する。

- [x] [共有する行の乱数を含めた初段](../research/intents/I0140-entry.md)で、入力の誤りとそれ以外の誤りを場合分けし、数値上界の仮定を減らす。

- [x] [Attention と正規化の出力の短い保持形式](../research/intents/I0141-hold.md)を、乱数決定後の元の縮約と照合し、再計算・速度・必要なメモリを比較する。

- [x] For [I0142](../research/intents/I0142-roomy.md), keep the official model operations, group the routed and shared down products before the only rounding, bind the hidden head gaps and all weights through two Akita groups, and verify the public 49- and four-token replies without matrix access. Test changed products, requests, weights and proof data.

- [x] [公開値の内訳と可逆な転送](../research/intents/I0143-traffic.md)で、入力の種類による差と復元後の証明の一致を確かめる。

- [x] [Attention の商と余り](../research/intents/I0144-quotient.md)を元の推論と照合し、検証の積数と追加の証人の規模を比較する。

- [x] [1ヘッドの出力評価](../research/intents/I0145-head-check.md)の証明と独立検証で、実際の1,024位置と不正な証人、転送量と作業量を調べる。

- [x] For [the H100 comparison](../research/intents/I0142-roomy.md), pair eight batches of two exact 49-response statements on the public model, cross-check the GPU output and independently verify both sides. Count all per-request files and separate cold start from throughput.

- [x] [残差更新と正規化](../research/intents/I0146-residual.md)の整数への復元条件を証明し、公開値と追加の証人、検証の演算数を既存モデルで調べる。

- [x] [57段の残差の照合](../research/intents/I0147-residual-product.md)で上位差の分布を測り、範囲の積と正規化を一つの Akita 開示へ帰着し、全推論の独立検証で計算・送受信の増減を比較する。

- [x] [FlashProve の共有表](../research/intents/I0148-existing-qa.md)に関する既存の式、Lean の前提、実証明の二つの読み手の係数を照合し、Akita 向けに残る検査を区別する。

- [x] [Shared causal reads](../research/intents/I0149-causal-reads.md) should match the original Q10 tensors, cover every valid pair once, recover the original key and value reads and count prover storage and verifier work.
- [x] [Full shared attention](../research/intents/I0150-shared-attention.md) should remove public QKV and quadratic verifier replay, bind both model read points, check all arithmetic with Akita and compare the same real requests including malformed cases.
- [x] [Public root intervals](../research/intents/I0151-root-interval.md) should recover the original integer multiplier, retain both distance checks and compare communication including the extra product reduction.
- [x] [Tree endpoint reuse](../research/intents/I0152-tree-endpoints.md) should preserve every challenge, message and opening in both trees, cover zero equality coordinates and measure prover work with identical inputs.
- [x] [Shared attention storage](../research/intents/I0153-shared-words.md) should retain the same low words for the application and Akita, cover centered reach and lifetime, and distinguish copy counts from measured process peaks.
- [x] [Weighted tree rounds](../research/intents/I0154-weighted-rounds.md) should bind both transcripts independently, agree with the reference equality functional at every coordinate and count the unmasked endpoint savings separately.
- [x] [Shared embedding projection](../research/intents/I0155-embedding-link.md) should replace the public input rows with one value attached to both the existing row-first and residual checks, cover padding and repeat verification without the model matrices.
- [x] [Grouped lookup trees](../research/intents/I0156-paired-trees.md) should preserve all three terminal readers, prove the scalar and fraction identities, compare predicted and measured savings and test whether the largest allocations suffice.
- [x] [Signed high corrections](../research/intents/I0157-channel-defaults.md) should compare the original sparse lists, channel grouping and a majority default under identical integer bounds and reversible transport.
- [x] [First lookup fold](../research/intents/I0158-key-fold.md) should reuse the projected keys and small quotient differences at the same challenges while preserving every transmitted field, including the selected-key cases.
- [x] [Quotient reads](../research/intents/I0159-quotient-reads.md) should use both early linear projections during sumcheck, return to all ordered Akita evaluations at the final point and count both complete passes.
- [x] [Early channel reduction](../research/intents/I0160-channel-cut.md) should keep energy squares separate, contract linear terms over time and rotary terms over heads, and restore every individual time vector at the same channel point.
- [x] [Residual storage](../research/intents/I0161-state-words.md) should share all signed planes with Akita, preserve the corrected nonlinear reads and compare peak intervals and public files.
- [x] [Quadratic channel window](../research/intents/I0162-energy-window.md) should reproduce the first three messages and the return to individual rows, include the signed bounds and charge the additional products and reads.
- [x] [Attention during prefill](../research/intents/I0163-prefill-witness.md) should preserve the same gap and slack checks, handle ties and padding, include tracing and peak memory, and match the existing verifier.
- [x] [Range tree leaves](../research/intents/I0164-product-leaves.md) should handle the common shift, recover both original rounds and restore the same tables, with signed bounds and all costs included.
- [x] [Committed norm rows](../research/intents/I0165-norm-rows.md) should prove the four integer comparisons, bind the two reductions in order and charge the altered catalog, packets and witness lifetime.
- [x] [Winning key addresses](../research/intents/I0166-selected-keys.md) should use the same index for all three reads, prove causal eligibility and charge the additional reductions and state planes.
- [x] [Lookup multiplicities](../research/intents/I0167-multiplicities.md) should bind each count and the weighted support before their respective draws, preserve distinct block challenges and compare raw and compressed cost.
- [x] [High-word channels](../research/intents/I0168-channel-slots.md) should enforce the signed bounds on values and residual changes, tie the earlier and terminal projections together and account for the extra commitment.
- [x] [Packed product trees](../research/intents/I0169-packed-forest.md) should preserve histogram boundaries and the signed quotient checks while reducing messages. Check both claim binding and peak memory.
- [x] [Residual normalization](../research/intents/I0170-reciprocals.md) should bind the exact root and scale in the spare row and high capacities, account for the later query and check that public energies disappear.
- [x] [The grouped opening](../research/intents/I0171-one-root.md) should retain the ordering, profiles and distinct points of every local group. Check separate, three-group and full-batch cost including the lifetimes of private witnesses.
- [x] [The late table](../research/intents/I0172-late-residues.md) should bind the unshifted exponential query before the pole, retain membership even for zero weights, and price the net cost including its final group.
- [x] [Verifier setup](../research/intents/I0173-verifier-setup.md) should compare every setup element with the upstream schedule-specific object and measure actual verifier memory with unchanged proof files.
- [x] [Terminal coefficients](../research/intents/I0174-terminal-weights.md) should preserve both coefficient axes and the paired rotation, check reference folds, and measure the change in verifier time and footprint.
- [x] [Joining histogram roots](../research/intents/I0175-multiple-roots.md) should preserve all per-block shifts and products while sharing the smaller trees and count panels. Check the predicted lengths, reference coefficients, terminal weights and an independently verified full request.
- [x] [Public setup pages](../research/intents/I0176-public-pages.md) should replay the same seven direct queries from the pinned seed with compression and terminal setup checked locally. Compare all obligations and account for added regeneration and factor storage.
- [x] [Digit coefficients](../research/intents/I0177-terminal-digits.md) should be recoverable at the final point from public tags and short octal runs. Test split words, global time, sparse winner tags, the representative cover and padding against the original tables.
- [x] [Checkpointed products](../research/intents/I0178-checkpoint.md) should reduce communication for the largest calls. Compare the identical full-depth proof with retained and regenerated pair products. Price recomputation and peak memory.
- [x] [Paired slacks](../research/intents/I0180-slack-weights.md) should remove the quotient counters while preserving the live support test and a separate padding check. Compare verified bytes, trace costs and total time with the same range trees.
- [x] [Linear terminal](../research/intents/I0182-linear-planes.md) should replace the individually exposed linear values by a two-round sumcheck. Verify all original scale reads and polynomial positions.
- [x] [Upper slack words](../research/intents/I0183-slack-carries.md) should cover wider rounded rows while retaining the original directory length and authenticated remainder planes. Check overflow, capacity and the private trace encoding.
- [x] [Score bounds](../research/intents/I0184-score-bounds.md) should separate a certificate for arbitrary raw signed inputs from an obstruction to the 32-bit format under the local hypotheses.
- [x] [Saturated gaps](../research/intents/I0185-saturated-gaps.md) should authenticate a sparse 33rd bit against the existing exponential lookup, including fresh wrong-shift tests and a full independent replay.
- [x] [The product tree cut](../research/intents/I0186-cut-forest.md) should preserve the four original comparisons, check both endpoints with public unit padding, bind local pairs before a new fold and test time, memory and packet cost against the ten-tree baseline.
- [x] [The fraction cut](../research/intents/I0187-cut-fractions.md) should bind both coordinates before mixing, preserve all lookup claims, reject modified endpoints and measure the additional scan on complete public examples.
- [x] [Channel and time digits](../research/intents/I0188-slot-axes.md) should preserve all addresses and factored projections. Compare occupancy and width against the original wide slots.
- [x] [Time windows](../research/intents/I0189-slot-windows.md) should preserve residual differences, scale reads and physical order. Include the public masks, compressed bytes and additional slot coefficients.
- [ ] [Quarter slots](../research/intents/I0190-quarter-proof.md) should use the smaller pinned layouts, check exceptional carries and independent verification, and separate directory encoding from prover work.
- [ ] [Gate projection](../research/intents/I0191-gate-projection.md) should reduce the gate totals at the existing low point, preserve all signed openings and independent replay, and test both interpolation and the degree bound.
- [ ] [One residual product](../research/intents/I0192-stage-product.md) should preserve the genuine count, authenticate the zero stages, reconstruct the same proof from short words and check space, communication and verifier cost.
- [ ] [Score batches](../research/intents/I0193-block-scores.md) should preserve original call weights and selected keys while ending each tree's score checks at two values. Test partial batches, invalid endpoints, time and peak storage.
- [ ] [Last two levels](../research/intents/I0196-shared-suffix.md) should keep large round tables local, batch unequal suffix points with a cubic, switch to a common quadratic for the last level and authenticate all separate terminal pairs. Compare genuine packets, altered tails, shared storage and repeat scans.
- [ ] [Head factors](../research/intents/I0197-head-factors.md) should evaluate the shared time weights once per layer before applying distinct score and fraction gains. Preserve both shifts, the selected-key terminal and all Akita claims. Compare the two readers on genuine and mutated packets.
- [x] [CUDA product grid](../research/intents/I0198-warp-grid.md) should derive and check all three messages and the restored table from short words. Compare against fused two-round and short replay controls with the same field, shape and endpoints. Account for launch dependencies, traffic, occupancy and recomputation separately.
- [x] [Restored products](../research/intents/I0199-short-rebuild.md) should recover the fourth weighted message while preserving both endpoints and all table entries. Compare limb splitting, recomputing and storing the intermediate on CUDA with equivalent two-round controls.
- [x] [Device transcript](../research/intents/I0200-cuda-leaves.md) should preserve the ordered Akita messages through the last scalar level. Check independent host acceptance and rejection, equal proof bytes between schedules and the cost of small rounds on CUDA.
- [ ] [Eliminate redundant internal edge draws](../research/intents/I0201-direct-edges.md) Check weighted interior edges, ordered scalar and raw fraction decoding, zero fallbacks, fresh projections, independent verification and costs.
- [ ] [Price high-degree challenges](../research/intents/I0202-shift-work.md) Compare local rates above 100 bits, adaptive retries and work charged to each challenge with separate GPU and verifier costs.
- [x] [CUDA challenge cost](../research/intents/I0203-cuda-duplex.md) should preserve the transcript and canonical least hit across serial and parallel schedules. Check compatibility on the stock host and measure the GPU cost over a range of prices.
- [ ] [Fold the representative evidence](../research/intents/I0204-folded-cover.md) Check all greedy choices without transmitting the input or final matrices. Link Gram and exception terms at the existing Akita opening and test capacities, invalid claims and costs against both controls.
- [ ] [Separate the histogram checkpoints](../research/intents/I0205-bin-checkpoint.md) should price visibility before the late statement, the two guarded comparisons and all unpriced obligations independently.
- [ ] [Price one erroneous restart](../research/intents/I0206-cut-path.md) should account for adaptive later branches and the shared accumulator before comparing full height cut costs.
- [ ] [Allocate application work](../research/intents/I0207-guard-budget.md) should use the actual six-group Akita plan and distinguish conditional field costs, adaptive queries and aggregate execution costs.
- [ ] [Expose product windows](../research/intents/I0208-window-roots.md) should use the checked mass and existing high coordinates to lower the price without new scalar range passes.
- [ ] [Localize only count slopes](../research/intents/I0209-local-slopes.md) should keep one weighted table read while bounding the bad set by one group of lookup keys.
- [ ] [Integrate the split comparisons](../research/intents/I0210-split-checks.md) should match actual p1001 decisions and the original ten scalar jobs with separate window products and an aggregate weighted table.

### Testing Strategy

独立した作業ディレクトリで Rust の検証器を実行し、参照計算は Python の整数と全ての部分和が正確に表現できる積を使う。Lean はビルドと公理検査を行う。研究用の単独パッケージは既存の ONNX ワークスペースのテストやモデル CI から実行されない。専用の再現手順と入力に対するテストで検査する。

### Performance

Qwen3-0.6B の同じ1,024トークンに対する積数、公開データ、桁表の要素数、補助値と証明の実バイト数を比較する。計算を検証器や事前登録に移した量を含める。GPU 実測前に速度の比を採用しない。

## Design

### Architecture

[研究パッケージ](../bench/akita-opening-chain/research/qwen-fold/)で検証する。7個の行列を1,024四方の15枚とゼロ1枚に並べる。入出力が異なる区画の混合は独立させる。入力側を分割した O と down は積を足して丸めるため同じ係数を使う。Q と K は丸め値を送って下位の余りを拘束する。V は上位と下位を一つの表に保ち、指数の重み付き和を上位の読出しで拘束する。積を検査する14ラウンドを桁の21ラウンドに重ねる。最後に登録行列の1点と桁表の1点だけをまとめて開く。

28層の実験では登録済みの各層28群と共有語彙10群に対し、各1点に帰着する。全層の丸めの余りと、各応答位置での全語彙の勝者との差を同じ形式の短い桁にする。埋め込みの読出しもこの検査に含める。検証者が選ぶ入力はプロンプトと応答である。定数と重みの登録をモデル単位で固定する。[帰着](../research/intents/I0086-joint.md)と[通信の限界](../research/intents/I0089-whole-cost.md)を参照。

### Alternatives Considered

出力を全て送る比較、ID 順で桁を保持して任意の位置の読出しを渡す比較を用意する。入力全体に対応した巨大な事前計算や未検証の短さを前提にしない。中間値を公開することで非線形演算の検証を簡略化する費用を明示する。

## Documentation

[研究環境](../research/README.md)から数式、再現方法、限界を参照できるようにする。通常の Atlas の利用方法には影響しない。

## Execution

整数の一意性と制約を落とした反例を先に調べる。入力生成、登録、証明、独立検証を分離し、公開入力と検証用の材料だけを収録する。最後に境界ごとの費用と未確定の点を整理する。

## References

- [Akita の Fold](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/book/src/how/proving/akita-fold.md)
- [ID の共有範囲](../research/intents/I0058-token.md)
- [数値桁の意味](../research/intents/I0073-bit-cells.md)
