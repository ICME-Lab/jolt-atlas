# Akita 研究環境

[記述規則](AGENTS.md)に従い、研究の着想は [intents/](intents/) に、Lean で証明した定理は [Akita/](Akita/) に、着想の根拠になる観察は [observations/](observations/) に置く。[研究の起点](intents/I0001-goal.md)から、Akita、推論、両者の統合、全体評価の問いに分ける。本文の「検討案」は[以前の24案](../bench/akita-opening-chain/akita-ideas.md)と追加の9案を指す。番号は Intent ID とは独立しており、採用の決定は含まない。

## 使い始める

このディレクトリを作業場所にする。Lean 4.29.1 と Mathlib の版は FlashProve に合わせた。FlashProve 本体は読み込まない。Mac で Elan が PATH にない場合は先に `source "$HOME/.elan/env"` を実行する。

```sh
lake build
```

新しい環境では [Elan](https://github.com/leanprover/elan) を用意し、初回ビルドの前に `lake exe cache get` で Mathlib のビルド済みファイルを取得する。依存関係は `lake-manifest.json` に固定してある。

## ファイルを扱う

- Intent と Observation は Markdown を直接編集する。研究上のつながりは `from` を検索してたどる。専用のコマンドやデータベースは使わない。
- Fact はテーマ別に `Akita/<テーマ>.lean` に書き、必要なモジュールを各ファイルで import する。`lake build` は [Akita.lean](Akita.lean) から未参照のサブモジュールも検査する。まとめて `import Akita` から参照したいモジュールは Akita.lean に追加する。
- ビルドでは警告もエラーにする。Fact の登録時はさらに `#print axioms` で間接依存を確認する。この確認は手動で行う。

Mathlib の読込みと公理の表示は、ファイルを作らずに試せる。

```sh
printf 'import Mathlib\n#print axioms Nat.add_comm\n' | lake env lean --stdin
```

## 推論と結び付けて読む

- [固定重みと低ビットの制限](intents/I0052-reachable.md)から[28群の費用](intents/I0077-mixed-cost.md)まで。実データで観測した範囲を全入力に対する保証と区別する。
- [第1層と反復 ID](intents/I0080-block.md)から[複数位置での Attention](intents/I0082-positions.md)へ進む。次の層にも同じ ID の共有が通用するとは限らない。
- [生成後の一括検証](intents/I0084-causal.md)、[貪欲生成の条件](intents/I0085-greedy.md)、[全層と語彙表](intents/I0086-joint.md)、[低ビットの Fold](intents/I0088-word-fold.md)、[費用と限界](intents/I0089-whole-cost.md)は同じ実験を異なる角度から扱う。
- [最初の終了記号](intents/I0090-stop.md)と[逐次コミット](intents/I0091-stream.md)を境界条件に、[ゲートの整数条件](intents/I0093-product.md)、[補助値を省く帰着](intents/I0094-mlp.md)、[異なる値域を含む Fold](intents/I0095-reflection.md)を調べる。
- [独立検証の手順とデータ](../bench/akita-opening-chain/research/qwen-fold/README.md)は Lean の外で実行できる。実装による検査は Fact に数えない。
- [先行研究と残る問い](intents/I0104-prior-work.md)から[表の寿命](intents/I0096-residency.md)、[固定アドレス](intents/I0097-fixed-keys.md)、[長さに伴う費用](intents/I0098-scaling.md)に進む。候補を選ぶときは既存の論文、実装と適用条件を調べ、残った差を具体的に書く。
- [埋め込みを先に扱う帰着](intents/I0099-row-first.md)と[行縮約の積和](intents/I0100-limbs.md)、[範囲の検査](intents/I0101-range-cost.md)と[4桁ごとの集計](intents/I0102-moments.md)を組み合わせ、[開示の部分評価](intents/I0103-aligned.md)と[同じ重み表](intents/I0105-shared-source.md)を共有する。
- [依頼ごとの検証と重みの共有](intents/I0106-pair.md)では、[既存の問い](intents/I0017-batch.md)を2件の応答で試した。共通の点を選べる条件、片側だけの検証に渡す情報、開示の回数と配信のバイト数を分けて扱う。
- [新しい抽選ごとの誤差](intents/I0107-attempts.md)と[抽出した値が後から揃う条件](intents/I0108-affine.md)を分ける。どちらも非対話化した実装全体の安全性は未証明。
- [公開する Q と K をスコア差に置き換える条件](intents/I0109-scores.md)では、入力長の境目と、追加する整数検査の費用、既存の丸めを統合したときの相違を比較した。
- [2回の丸めを保って中間の商を省く条件](intents/I0110-rotation.md)をガウス整数の整除性から導いた。実際の3枚の桁表を開く試験と、これから必要な推論との対応の証明を分けている。
- [同一点の複数の列をまとめた2群の開示](intents/I0111-columns.md)で重みと桁の配置を調べた。[負巡回積の16ビット加算](intents/I0112-lanes.md)は重みの実測した上限とシフトの制約を利用する。[依頼ごとの検証ができる3群の開示](intents/I0113-bundle.md)は重みの処理を2件で1回にする。
- [短い桁のまま応答を計算する方法](intents/I0114-packed-response.md)で負巡回積の符号を保ち、2個の応答を同時に加算した。単独と2件同時の全ての開示を照合した。
- [ゲートの空きへ2値の桁を移す方法](intents/I0115-paired-limbs.md)で実際の28層と全応答の検査を6枚の表に収めた。[段階別の費用](intents/I0116-profile.md)を調べ、[数値項だけを先行縮約する条件](intents/I0117-low-projection.md)を求める。
- [最初のゲート検査の整数格子](intents/I0118-small-grid.md)では、無限遠での評価と符号の制約を使って中間値を小さく保ち、元の9点の値を取り戻した。後続のラウンドで拡大体のまま計算する場合と費用を区別した。
- [行を固定した後に同じ入力を共有する重みの検査](intents/I0119-weight-basis.md)の限界から [Akita 開示内部の費用](intents/I0120-opening.md)を調べた。[入力と開示で異なる桁幅を使う条件](intents/I0121-opening-basis.md)と[登録を変えて比較する方法](intents/I0122-new-registration.md)を分けた。
- [1件の長い因果列に対するゲートの分割](intents/I0123-panels.md)で、[重みの検査を一定回数に保つ証明](intents/I0124-prefill.md)を調べる。
- [整数の指数表が0になる位置と正確な Attention](intents/I0125-exact-attention.md)を、同じ入力の証明側と検証側で比較する。
- [桁の範囲検査を平方に変える条件と、最初の乱数に依存するゲート表の共有](intents/I0126-square-charts.md)を24ラウンドの証明を保って試す。
- [長い出力を全語彙で逐次照合する費用](intents/I0127-long-reply.md)を処理位置数が同じ短い出力と比較する。
- [4桁ごとの集計で共有できる係数](intents/I0128-shared-bins.md)と、鏡像を使えない数値項を分ける。
- [1回の因果推論から Akita の入力を直接作る方法](intents/I0129-trace.md)を、既存のトレースを読み込む場合と比較する。
- [最後の6座標でどの誤差を数えるか](intents/I0130-suffix.md)を、長い応答と現在の開示形状に合わせて調べる。
- [既知の入力行で語彙の比較をまとめる条件](intents/I0131-head-cover.md)を出力が次の入力になる性質から検討する。
- [重みと入力で異なる座標単位を選ぶ条件](intents/I0132-head-metric.md)と、予測位置を前後にまたいで使う効果を調べる。
- [上限を申告しない語彙の検査](intents/I0133-certified-head.md)で、全語彙の元の規則と Akita の2群の開示を保てるか調べる。
- [通常生成時に残せる10個の最大値](intents/I0134-decode-max.md)を信用せずに、証明時にもう一度計算する語彙の積を減らせるかを調べる。
- [短い桁と行列の分割](intents/I0135-inner.md)から、Akita の内側のコミットで必要な変換数を調べる。
- [桁表の両端を見つける条件](intents/I0136-extrema.md)と、符号と下位桁で探索の量が変わる理由を調べる。
- [小さい分数で作る3ラウンド目の表](intents/I0137-rational.md)から、同じ9点の sumcheck の値を再現できるか調べる。
- [1,024個から次の1個を証明する場合と、重みを保持した個別の証明](intents/I0138-independent.md)で、モデルの準備と各依頼の仕事を分ける。
- [省略した1点の補完と途中の申告値から生じる誤差](intents/I0139-transcript.md)を、申告が乱数を受け取りながら変わる場合も含めて調べる。
- [入力の10座標を再利用する初段と後半の接続](intents/I0140-entry.md)で、評価する乱数の独立性と、受理の事象の依存性を区別する。
- [乱数が決まるまで整数を保持して Attention の再計算を省く方法](intents/I0141-hold.md)で、後から必要な線形形式に限った費用を調べる。
- [FlashProve 公式の整数 MoE と同じ入力・同じ重み](intents/I0142-roomy.md)で Akita の二群に帰着し、ルーティングを含む全応答を比較する。
- [公開値の転送量と検証の費用](intents/I0143-traffic.md)を切り分け、長い入力と応答の両方で測る。
- [最大値との差の商と仮想的な余り](intents/I0144-quotient.md)で検証者から二次の負担を取り除く条件を調べる。
- [全スコアを検証者が作らない1ヘッドの証明](intents/I0145-head-check.md)を、実際の整数入力と丸めを含めて調べる。
- [I0146](intents/I0146-residual.md) は残差更新の差と正規化を同じ短い状態から検証する。
- [I0147](intents/I0147-residual-product.md) は57段の上位補正と分離した係数から残差を1開示にまとめる。

## 着想をたどる

[Attention の商の分布を調べた問い](intents/I0144-quotient.md)から、[測定した差と丸めの範囲](observations/O0001-attention.md)を経て、[同じ16ビットの表で検査する問い](intents/I0145-head-check.md)が生まれた。どの条件で通用したかは Observation に、任意の入力で成立するための仮定は [Lean の命題](Akita/Poles.lean)にある。

参照元は `from`、参照先の検索は例えば `rg '^from: .*\bO0001\b' intents observations Akita` で調べる。ID は種類と番号を分けて扱う。以下は `research/` でそのまま使える一時的な検査例。重複、飛び番、参照切れ、親の重複、循環、ファイル名と ID の食い違いを調べる。

```sh
python3 - <<'PY'
from pathlib import Path
import re
from graphlib import TopologicalSorter

def key(text):
    kind, digits = re.fullmatch(r"([IFO])([0-9]+)", text).groups()
    n = int(digits)
    assert n > 0 and text == f"{kind}{n:04d}", text
    return kind, n

assert key("I0999") < key("I1000") < key("I9999") < key("I10000")
nodes = {}
for kind, pattern in (("I", "intents/*.md"), ("O", "observations/*.md"), ("F", "Akita/*.lean")):
    for file in Path(".").glob(pattern):
        s = file.read_text()
        entries = re.findall(r"^id: (\S+)\nfrom: \[([^\n]*)\]$", s, re.M)
        if kind == "F":
            assert len(entries) == len(re.findall(r"^theorem ", s, re.M)), file
        else:
            assert len(entries) == 1 and file.name.partition("-")[0] == entries[0][0], file
        for label, line in entries:
            k = key(label)
            assert k[0] == kind and k not in nodes, label
            parents = list(map(key, line.split(", "))) if line else []
            assert len(parents) == len(set(parents)), label
            nodes[k] = parents
    nums = sorted(n for k, n in nodes if k == kind)
    assert nums == list(range(1, len(nums) + 1)), kind
    print(kind, len(nums))
assert all(p in nodes for ps in nodes.values() for p in ps)
TopologicalSorter(nodes).prepare()
print(len(nodes), "nodes", sum(map(len, nodes.values())), "edges")
PY
```
