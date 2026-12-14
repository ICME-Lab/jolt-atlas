# Qwen3 の因果的な応答を Akita で検証する実験

For the latest full-request experiment see [the grouped Akita proof](../causal/README.md#check-the-grouped-trees). Its verifier uses the same integer model without public QKV or a replay of the causal score matrix. The original public replay experiments below provide controls.

モデルは [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)。[既存の整数推論](../../../qwen3_segment_input.py)と同じ Q10 変換、Q14 正規化、Q4 の位置回転とゲートを使う。重みとオンラインの桁の PCS は全て [Akita](https://github.com/LayerZero-Labs/akita/tree/b2a2506e0f3b4f86321106d253c4a8521c434e99)。FlashProve はリンクしない。検証の対象はトークン ID であり、文章の真偽や BF16 での推論ではない。

## 検証だけを行う

このディレクトリを起点とし、空きのある作業ディレクトリを使う。ビルドは Rust 1.99.1、検証の変更試験は Python 3 の標準ライブラリで行った。作業パスに空白を含めない。

```sh
here=$PWD
tmp=$(mktemp -d)
git clone https://github.com/LayerZero-Labs/akita.git "$tmp/akita"
git -C "$tmp/akita" checkout --detach b2a2506e0f3b4f86321106d253c4a8521c434e99
"$here/build.sh" "$tmp/akita" "$tmp/build"
exe="$tmp/build/target/release/akita-fold-check"
"$here/replay.sh" "$exe"
```

[配布物](../../results/qwen3-fold/)をハッシュ照合し、一時ディレクトリに展開する。重み、秘密の桁、モデルのダウンロード、GPU は不要。指定したモデルと公開入力に対する検証である。実際の検証者は自分の依頼と応答から `request` を作る。配布物の `request` は試験用。

```sh
export RAYON_NUM_THREADS=4 RUST_MIN_STACK=67108864
ulimit -s 65520
tar -xf "$here/../../results/qwen3-fold/packets.tar.xz" -C "$tmp"
python3 - "$tmp/expected" <<'PY'
from pathlib import Path
import struct, sys
x = [785, 6722, 315, 9625]
y = [374, 12095, 13, 576]
Path(sys.argv[1]).write_bytes(struct.pack("<10I", len(x), len(y), *x, *y))
PY
(cd "$tmp/response" && "$exe" verify response "$tmp/expected")
```

- `request` はリトルエンディアン u32 列で P, R, P 個の入力 ID, R 個の出力 ID。先頭予測は P−1 行、最後は P+R−2 行。所与の応答を最後の ID まで全て検査する。同点では最小 ID。乱択は対象外。
- `model` は正規化係数と表。`registered` は重みの束。`joint.akita` はスケジュール。検証器が固定する SHA3-256 にこの三つを含める。モデルの取得、Q10 変換、余白、登録時の範囲と表の正しさは登録者の責任。`register` で再計算できる。登録前に決めたモデルとの一致は、証明者が選ぶハッシュだけでは保証されない。
- `bits` は桁へのコミットメント。`reduction` は混合した sumcheck と終端値。`opening` は未変更の Akita の一括開示。`hints` には埋め込み、丸め済み中間値と各勝者の生の内積を置く。検証者はこれらから Attention、正規化、非線形演算と残差を計算する。秘匿性はない。
- `response` と `japanese` は英語と日本語の固定長4トークン応答。`single1` から `single4` は同じ英語の接頭辞ごとに生成した1位置の独立証明。同じ登録で T=P+R−1≤8、1512T+1341R≤16384 の範囲を使う。差が27 bitを超えるなどの範囲外の入力は失敗する。
- `public` は第1層の全 QKV の丸め値、`packed` はその位置順を保つ1点だけの主張。`block` など4件は1,024位置のうち第1層の最後の出力だけを検査する。これらは ID と埋め込みまたは正規化済み入力を個別に固定してある。

## 測定値を読む

[通信の内訳](../../results/qwen3-fold/summary.csv)、[全層の計算量](../../results/qwen3-fold/response.csv)、[第1層の Attention](../../results/qwen3-fold/attention.csv)、[検査結果](../../results/qwen3-fold/checks.log)。バイト数は送受信するファイルそのもの。配布用の圧縮サイズは使わない。

|項目|意味|
|---|---|
|core|コミットメント、帰着、開示の和|
|bridges|公開する中間値。無料の助言とは扱わない|
|proof|core と bridges の和|
|setup|カタログ、登録、全層では公開モデル定数も含む|
|public_data|公開依頼。第1層だけの比較では定数や入力表も含む。public では公開した出力も含む|
|separate_output|第1層の独立した最終出力|
|verifier_total|proof、setup、public_data、separate_output の合計|

MAC は形状から数えた積和の個数。CUDA 時間や最大メモリの比較を含まない。証明器は Akita の CPU バックエンド。Apple GPU での行縮約と各処理の分離計測については末尾を参照。

## 証人と証明の再生成

環境変数 `Q` に上記のチェックポイントのディレクトリを指定する。`config.json`、`tokenizer.json`、`model.safetensors` を使う。Python 3.9 以降、NumPy と tokenizers が必要。モデルごとに一時的に約3.5 GB の整数エクスポートを作り、読込み後に削除する。重みの作業ファイルには1件あたり約1.28 GB を使う。

```sh
exporter="$here/../../../qwen3_segment_input.py"
work="$tmp/english"
python3 "$here/trace.py" "$Q" "$work" "$exporter" "The capital of France"
(cd "$work" && "$exe" plan response && "$exe" register response &&
 "$exe" prove response request && "$exe" verify response request)
python3 "$here/check.py" "$exe" "$work"
python3 "$here/false.py" "$exe" "$work"
python3 "$here/prefixes.py" "$work"
for i in 1 2 3 4; do
  (cd "$work/single$i" && "$exe" prove response request && "$exe" verify response request)
done
python3 "$here/trace.py" "$Q" "$tmp/known" "$exporter" --request "$work/request"
cmp "$work/hints" "$tmp/known/hints"
cmp "$work/digits.i8" "$tmp/known/digits.i8"
```

日本語の固定長実験のプロンプトは `日本の首都は`。テキスト入力時は KV キャッシュで生成し、既知の列の再計算と全層で突き合わせる。`--request` では一括の因果的な再計算だけで各層の桁と補助値を出力する。`false.py` では埋め込みの参照と勝者の追加検査を一つずつ壊して新しい証明の生成を試す。

Apple GPU での別実装との比較には MLX、mlx-lm と [既存の評価スクリプト](../../../qwen_nonlinear_search.py)の依存が必要。ここでは mlx 0.32.5、mlx-lm 0.32.2、transformers 5.27.0 と pyarrow 26.0.1 を使った。

```sh
PYTHONPATH="$here/../../.." python3 "$here/metal.py" "$Q" "$work"
```

### 1,024トークンの第1層の比較

```sh
ids="$here/../../results/qwen3-v15-cpu-chain.tokens"
python3 "$exporter" "$Q" "$tmp/first.bin" $(cat "$ids") --compact-nonlinear
python3 "$here/block.py" "$tmp/first.bin" "$ids" "$tmp/first"
for kind in public packed block; do
  d="$tmp/first/$kind"
  if [ "$kind" = block ]; then d="$tmp/first"; fi
  (cd "$d" && "$exe" plan "$kind" && "$exe" register "$kind" &&
   "$exe" prove "$kind" && "$exe" verify "$kind" > verify.log)
done
python3 "$here/ordered.py" "$tmp/first/packed" "$tmp/first/packed/verify.log"
(cd "$tmp/first" && "$exe" fresh block)
```

他の比較は配布した `repeated`、`readme`、`distinct` の `ids` をリトルエンディアン u32 として読み、空白区切りで渡す。`block` だけを使う。

## 最初の終了記号までのチャット

`chatjp` は「日本の首都は？」の16入力と11出力、`chaten` は「What is 2+3?」の19入力と9出力。両方とも出力数に最後の EOS を含む。プロンプト中の 151645 は入力の一部であり、応答部分で最初に現れる 151645 が末尾にあることを検証する。複数の停止条件や強制打切りは扱わない。日本語の応答では元の BF16 モデルも Q10 も同じ誤答を選んだ。全20個の出力 ID の一致は2例での観察である。

`chat.py` は任意の再生成手順で、ローカルの MLX と transformers を使ってテンプレートを適用する。推論を先に終えた環境では同じ形式の `request` を用意すればよい。検証器はテキストから ID への変換自体には関与しない。

```sh
PYTHONPATH="$here/../../.." python3 "$here/chat.py" "$Q" "$tmp/input" 'What is 2+3?'
chat="$tmp/dialog"
python3 "$here/trace.py" "$Q" "$chat" "$exporter" --request "$tmp/input" --chat --check
(cd "$chat" && "$exe" plan chat && "$exe" register chat &&
 "$exe" prove chat request && "$exe" verify chat "$tmp/input")
python3 "$here/check.py" "$exe" "$chat"
python3 "$here/false.py" "$exe" "$chat"
```

`--check` は入力の後を KV キャッシュで貪欲生成して全ての計算結果を検算する。既知の応答を一度だけ再計算する場合は省く。入力は T≤30 行、応答は EOS 込みで R≤12 とする。モデルの公開定数は回転表32位置分を含む。重みの登録は固定長試験と一致する。スケジュールと定数を含むダイジェストは異なる。

登録済みの環境では次の手順だけで既知の列の再計算から証明までを実行できる。新しい作業場所には重みのハードリンク、表と登録情報だけを用意する。同じファイルシステムで実行する。

```sh
pipe="$tmp/pipeline"
mkdir "$pipe"
ln "$chat"/w*.i16 "$pipe/"
cp "$chat"/matrix.akita "$chat"/digit.akita "$chat"/joint.akita "$chat"/model "$chat"/registered "$pipe/"
(cd "$pipe" && python3 "$here/trace.py" --stream . "$tmp/input" | "$exe" stream chat "$tmp/input")
(cd "$pipe" && "$exe" verify chat "$tmp/input")
for f in hints bits reduction opening; do cmp "$chat/$f" "$pipe/$f"; done
```

各16 MiBの4表を10層、10層、8層、語彙射影ごとに渡す。表を受け取り次第 Akita がコミットし、最後に補助値を受け取ってから乱数を引く。保存済みの Trace とオンライン桁ファイルは不要。Fold のためにプロセス内の桁は保持する。隠せる時間やピークメモリは計測していない。詳しくは[停止の条件](../../../../research/intents/I0090-stop.md)と[桁の分割](../../../../research/intents/I0091-stream.md)を参照。

## ゲートと up の補助値を外す

同じ入力から `mlp` を再生成する。入力行は T≤27、応答は R≤12。各ゲートは符号付き14ビット、up は符号付き20ビットの範囲で扱う。次のコマンドは先に用意した `$tmp/input` を使う。

```sh
work="$tmp/mlp"
python3 "$here/trace.py" "$Q" "$work" "$exporter" --request "$tmp/input" --mlp --check
python3 "$here/gate.py" "$work/model"
(cd "$work" && "$exe" plan mlp && "$exe" register mlp &&
 "$exe" prove mlp request && "$exe" verify mlp "$tmp/input")
python3 "$here/check.py" "$exe" "$work"
python3 "$here/false.py" "$exe" "$work"
```

`gate.py` は全16,548通りの合法な符号と、積の下位1,059,072通りを照合する。`false.py` は桁表から作り直す。異なる符号が同じゲート値を表してよい場合も検査する。

[ゲートの整数条件](../../../../research/intents/I0093-product.md)と[帰着](../../../../research/intents/I0094-mlp.md)を使う。down の入力はゲートの表から計算し、gate と up を検証者に渡さない。検証者は Attention などの計算と、他の射影の丸め済み出力の読込みを引き続き行う。追加した3表の桁は48 MiB。通信、登録と開示の費用は [summary.csv](../../results/qwen3-fold/summary.csv) の `mlp-jp` と `mlp-en` を参照。

## 数式と未確定の点

[位置と因果性](../../../../research/intents/I0084-causal.md)、[同点と差](../../../../research/intents/I0085-greedy.md)、[全層の帰着](../../../../research/intents/I0086-joint.md)、[短い桁の Fold](../../../../research/intents/I0088-word-fold.md)、[全体費用](../../../../research/intents/I0089-whole-cost.md)。[対話型算術の評価](../../../../research/intents/I0081-tagged.md)は、先に誤差表が固定され、最終開示が正しいという条件付きである。Fiat–Shamir、Akita の仮定、登録の真正性、実装全体まで含めた安全性を Lean で証明したわけではない。

## 桁の保持とラウンドの検査

`prove` 用の `digits.i8` は従来どおり符号付き1バイトの列。`trace.py --stream` と `stream` は対で使う。パイプでは d+4 を下位ビットから3ビットずつ詰めた6 MiBの表を渡す。格納順は4表、`--mlp` の場合はさらにゲートの3表、その後に補助値。元の桁は Akita の署名付き整数の復号器と帰着で同じ配列を参照する。拡大体の配列を初めて作るラウンドを証明者だけで指定できる。既定は7で、速度の実測で決めた値ではない。

```sh
tar -xf "$here/../../results/qwen3-fold/mlp.tar.xz" -C "$tmp"
for k in 2 3 4 5 6 7 8 9 10; do
  (cd "$work" && AKITA_DIGIT_DEPTH=$k "$exe" prove mlp request &&
   "$exe" verify mlp "$tmp/input")
  for f in hints bits reduction opening; do cmp "$work/$f" "$tmp/mlp-en/$f"; done
done
```

上は配布した英語の依頼を使う場合。日本語の例では比較先を `mlp-jp` に変える。逐次実行ではチャットの例と同じように `$work` から重みと登録ファイルだけを別の作業ディレクトリに用意し、その中で次を実行する。

```sh
python3 "$here/trace.py" --stream . "$tmp/input" --mlp | "$exe" stream mlp "$tmp/input"
"$exe" verify mlp "$tmp/input"
```

[計数の範囲](../../../../research/intents/I0096-residency.md)と[配列容量と走査の比較](../../results/qwen3-fold/residency.csv)を参照。

## 埋め込みを先に検査して重みの開示を共有する

[rows](../../../../research/intents/I0099-row-first.md) と [aligned](../../../../research/intents/I0103-aligned.md) は同じ桁と補助値を使う。後者は Akita の部分評価が行と列の帰着の途中で現れるように重みの登録順と桁の読出しを変える。どちらも全28層で T=P+R−1≤27、R≤12。検証器の配布用には `mlp.tar.xz` を基に、各方式で異なるファイルだけを保存した。`replay.sh` は両方を復元する。

以下の例は `here`、`tmp`、`exe`、`exporter`、`Q` が上記の設定で、証人を再生成する場合。中間の出力は外部に公開しない。直接指定する依頼の代わりに配布した入力を使う。

```sh
tar -xf "$here/../../results/qwen3-fold/mlp.tar.xz" -C "$tmp"
for n in jp en; do
  d="$tmp/align-$n"
  python3 "$here/trace.py" "$Q" "$d" "$exporter" --request "$tmp/mlp-$n/request" --mlp
  (cd "$d" && "$exe" plan aligned && "$exe" register aligned &&
    AKITA_PROBE_DIR="$d" AKITA_PARTIALS=check "$exe" prove aligned request &&
    "$exe" verify aligned "$tmp/mlp-$n/request")
done
python3 "$here/keys.py" "$tmp/align-jp" "$tmp/keys"
(cd "$tmp/align-jp" && AKITA_KEYS="$tmp/keys" AKITA_ROW_SPLIT=7 "$exe" prove aligned request "$tmp/align-en")
python3 "$here/check.py" "$exe" "$tmp/align-jp" aligned
python3 "$here/false.py" "$exe" "$tmp/align-jp" aligned
```

`rows` も `plan`、`register`、`prove`、`verify` で同様に生成できる。各方式の登録を混ぜない。`AKITA_PARTIALS` は aligned に対して `direct` で標準カーネル、`check` で標準計算との全座標比較、既定の `reuse` で中間値を採用する。`AKITA_KEYS` は低い8ビットのマスク表と疎な補正の格納先。`AKITA_ROW_SPLIT` は埋め込みの検査で行を分ける下位ビット数で0から10を取る。マスクを指定しても秘匿しない。ここでのマスクはビット配列を表す。

### Apple GPU の使用

通常のビルドには Metal は不要。以下は Apple シリコン上でホストと GPU が1枚の重み表を[共有する検査](../../../../research/intents/I0105-shared-source.md)。共有ビルドで `AKITA_RESIDENT=1` を指定した aligned と pair の証明では、実際の行縮約を Metal に送る。2件目は同一プロセスでハンドルを保持する。別プロセスで検証するときは通常ビルドを使える。ファイルを切り離す検査では同じファイルシステム上の一時的なハードリンクを使う。

```sh
AKITA_METAL=1 "$here/build.sh" "$tmp/akita" "$tmp/device"
gpu="$tmp/device/target/release/akita-fold-check"
(cd "$tmp/align-jp" && AKITA_RESIDENT=1 AKITA_PARTIALS=check AKITA_KEYS="$tmp/keys" \
  "$gpu" prove aligned request "$tmp/align-en")
python3 "$here/resident.py" "$gpu" "$tmp/keys" "$tmp/align-jp" "$tmp/align-en"
```

分離計測用の入力は証明者の `AKITA_PROBE_DIR` に生成する。以下の比較は既に確定した乱数を使い、同期と転送、全体のピークは測らない。行縮約と範囲検査には `rows` の入力、部分評価には `aligned` の入力を使用した。下の例は全て同じ aligned の入力で実行する。`range` は D の先頭1枚、`partials` は全群。`projection` と `partials` は複数の配置を測るため、証明器より多くの重みの領域を使う。計測ファイルの `gpu_ms` は各コマンドバッファの GPU 時間で、ウォームアップを含めない。

```sh
for test in projection range partials; do
  xcrun clang++ -std=c++17 -O3 -fobjc-arc -Wall -Wextra -Werror -framework Foundation \
    -framework Metal "$here/$test.mm" -o "$tmp/$test"
done
for n in jp en; do
  d="$tmp/align-$n"
  "$tmp/projection" "$here/projection.metal" "$d" "$tmp/keys" "$tmp/projection-$n.csv"
  "$tmp/range" "$here" "$d" "$tmp/combined-$n.csv" "$tmp/moments-$n.csv"
  "$tmp/partials" "$here" "$d" "$tmp/balanced-$n.csv"
done
```

[桁の値域](../../../../research/intents/I0101-range-cost.md)、[モーメント](../../../../research/intents/I0102-moments.md)、[共有時の費用](../../../../research/intents/I0105-shared-source.md)と[先行研究との関係](../../../../research/intents/I0104-prior-work.md)を参照。

## 2件で1本の開示を作る

[先行研究と検査条件](../../../../research/intents/I0106-pair.md)を踏まえた `pair` の実験。生成時は上で作成した2件の証人、同じモデルの登録、Metal 対応の証明器を使う。通常のビルドで検証できる。公開順は左が0、右が1。実際の検証者は自分のスロットと、期待する入力と応答の ID 列を指定する。

```sh
mkdir "$tmp/pair"
cp "$tmp/align-jp/model" "$tmp/align-jp/registered" "$tmp/pair"
(cd "$tmp/pair" && "$exe" plan pair &&
  AKITA_RESIDENT=1 AKITA_PARTIALS=check AKITA_KEYS="$tmp/keys" \
  "$gpu" prove pair "$tmp/align-jp" "$tmp/align-en")
(cd "$tmp/pair/left" && "$exe" verify pair "$tmp/align-jp/request" 0)
(cd "$tmp/pair/right" && "$exe" verify pair "$tmp/align-en/request" 1)
python3 "$here/pair.py" "$gpu" "$tmp/pair" "$tmp/keys" "$tmp/align-jp" "$tmp/align-en"
```

- モデルの重みは1件用の `aligned` と同じ順序。2件用の `pair.akita` は最後の桁表の配置が異なる。入力には `request`、`hints`、`digits.i8` を使う。`AKITA_ROW_SPLIT` は0〜9で、最後の共通の行乱数を引くまでに対象の部分和をすべて用意する。単独検査用の `AKITA_PROBE_DIR` は設定しない。
- 片方の検証に使うファイルは `pair.akita`、`model`、`registered`、本人の `request`、`hints`、`reduction`、`branch`、共通の `bits` と `opening`。相手の入力や検証結果を確認する機能はない。両方の桁コミットメントと相手の17個の拡大体要素を配るため秘匿性はない。
- `replay.sh` は[配布物](../../results/qwen3-fold/pair.tar.xz)と既存の配布例からこの9ファイルを組み立て、片側ずつ別の作業ディレクトリで検査する。`check.py` では順序、各ラウンドの要約、相手の点や値、本人の全トークンなどを変更する。`pair.py` は証明を作り直し、順番の逆転、同じ依頼の重複、片側の誤りを調べる。重みと桁は一時的なハードリンクを使うため同じファイルシステムに置く。
- [サイズ](../../results/qwen3-fold/pair.csv)の `unique` は両者が共有するファイルを1回だけ数えた量で、`sent` は両者へ別々に全ファイルを配る量。いずれも無圧縮。重複しない形で保存する場合も通信量や証明者のピークメモリは別に評価する。

## 補助値だけを置き換えた場合の比較

Python 3 と NumPy で次を実行すると、配布物のモデル定数と補助値から[スコア差の実験](../../../../research/intents/I0109-scores.md)を再計算できる。出力は[比較表](../../results/qwen3-fold/bridges.csv)。圧縮サイズは zlib の版にも依存する。各層への入力を固定した整数計算の比較で、証明ファイルと検証器の動作は変えない。

```sh
python3 "$here/bridges.py"
```

## 正規化と位置回転の桁表を開く

[2回の丸めを維持する案](../../../../research/intents/I0110-rotation.md)を単独で調べる。上で作成した通常版の `$tmp/build` と配布済みの `mlp.tar.xz`、Python 3 と NumPy を使う。重みと推論の再生成は不要。表は1件あたり18 MiB で、2件の入力と出力先に同じディレクトリを使う。

```sh
export AKITA_ROTATION_DIR="$tmp/rotation"
export RAYON_NUM_THREADS=4 RUST_MIN_STACK=67108864
ulimit -s 65520
mkdir -p "$AKITA_ROTATION_DIR"
python3 "$here/rotation.py" >"$tmp/rotation.csv"
cmp "$here/../../results/qwen3-fold/rotation.csv" "$tmp/rotation.csv"
(cd "$tmp/build" && CARGO_PROFILE_TEST_OPT_LEVEL=3 CARGO_PROFILE_TEST_DEBUG=0 \
  cargo +1.99.1 test --locked --jobs 4 --bin akita-fold-check -- \
    response::rotation::three_openings --ignored --nocapture --test-threads 1)
```

[比較表](../../results/qwen3-fold/rotation.csv)では `bytes` は二乗和で幅を変えた場合、`static_bytes` は3枚を固定した場合。`static_capacity` は27行の割当量で、末尾の59,160桁を含まない。`static_layout_sha256` は桁幅と回転の余りの位置を照合する。各表の中身には別に `static_packed_sha256` がある。環境変数 `AKITA_ROTATION_DIR` を省くと Python は表を保存せず、比較表だけを出力する。

Rust の試験は公開のコミットメントと評価値から Akita の一括開示を検査する。[検査記録](../../results/qwen3-fold/checks.log)の `rotation` 行は開示だけの長さとハッシュを含む。現在の推論証明の形式は変わらず、公開の Q と K を省く検証器はまだない。

## 重み36列と桁7列を2群で開く

[同じ点での開示](../../../../research/intents/I0111-columns.md)では重みの登録を作り直す。既にある `align-jp`、`align-en` の重み、入力、桁、補助値を変更しない。上記のビルドと Trace 生成の変数を使い、同一ファイルシステムに新規ディレクトリを用意する。検証だけなら上の `replay.sh` が [差分](../../results/qwen3-fold/columns.tar.xz) と `mlp.tar.xz` から復元する。

```sh
for n in jp en; do
  d="$tmp/col-$n"
  mkdir "$d"
  for f in "$tmp/align-$n"/w*.i16 "$tmp/align-$n/digits.i8"; do ln "$f" "$d"; done
  for f in model request hints; do cp "$tmp/align-$n/$f" "$d"; done
done
(cd "$tmp/col-jp" && "$exe" plan columns && "$exe" register columns)
for f in registered matrix.akita joint.akita; do cp "$tmp/col-jp/$f" "$tmp/col-en"; done
(cd "$tmp/col-jp" && AKITA_PARTIALS=direct AKITA_ROW_SPLIT=5 AKITA_DIGIT_DEPTH=9 \
  "$exe" prove columns request "$tmp/col-en")
for n in jp en; do
  (cd "$tmp/col-$n" && AKITA_CHECK_ORDER=1 "$exe" verify columns request)
  python3 "$here/check.py" "$exe" "$tmp/col-$n" columns
done
python3 "$here/false.py" "$exe" "$tmp/col-jp" columns
```

`prove` は依頼ごとに独立した開示を作る。1回目のハンドルをそのまま2件目に使用する。`stream columns` は1件の3ビット入力を同じ順で受け付ける。モデルの身元は検証器に固定したカタログ、定数、登録とそのドメインのハッシュで検査する。登録した行列そのものの監査はモデルの準備時に行う。

### Metal での行縮約と重みの Fold

[重みの上限](../../../../research/intents/I0112-lanes.md)を独立に数え、2件について同じ入力と Akita の乱数で GPU と標準の計算を比較する。前節の `gpu`、`keys` と同じ設定を使用する。測定前の証明を参照用に保存する。

```sh
python3 "$here/lanes.py" "$tmp/col-jp" > "$tmp/lanes.csv"
cmp "$here/../../results/qwen3-fold/lanes.csv" "$tmp/lanes.csv"
for n in jp en; do
  for f in bits reduction opening; do cp "$tmp/col-$n/$f" "$tmp/ref-$n-$f"; done
done
(cd "$tmp/col-jp" && AKITA_RESIDENT=1 AKITA_KEYS="$tmp/keys" AKITA_ROW_SPLIT=7 \
  AKITA_DIGIT_DEPTH=7 AKITA_PARTIALS=check AKITA_WEIGHT_FOLD=bench \
  "$gpu" prove columns request "$tmp/col-en" 2> "$tmp/weight-fold.log")
for n in jp en; do
  for f in bits reduction opening; do cmp "$tmp/col-$n/$f" "$tmp/ref-$n-$f"; done
done
python3 "$here/resident.py" "$gpu" "$tmp/keys" "$tmp/col-jp" "$tmp/col-en" columns
python3 "$here/peaks.py" "$gpu" "$tmp/keys" "$tmp/align-jp" "$tmp/align-en" \
  "$tmp/col-jp" "$tmp/col-en" > "$tmp/column-peaks.csv"
```

- `AKITA_WEIGHT_FOLD` の既定は `stock`。Metal 対応の常駐版で `direct` は32ビットの直接計算、`window` は符号を読み出し位置で処理、`short` は列ごとに検査済みの16ビット加算を行う。`check` は `short` の全係数を標準 Akita と照合する。`AKITA_PARTIALS` の比較とは独立である。
- `bench` は各方式を1回予熱して全6順列で測る。全応答の一致と標準計算との一致を検査する。標準エラーの `sparse,` 行はデバイス、試行、順序、方式、GPU 時間のミリ秒。[記録](../../results/qwen3-fold/weight-fold.csv)では先の21行が日本語、次の21行が英語。試行−1を除外して集計した。再試行が生じた場合は開示ごとに各試行を区別する。
- [ピーク](../../results/qwen3-fold/column-peaks.csv)は macOS の `/usr/bin/time -l` によるプロセスの値。標準の疎な Fold を使用し、各方式の参照ファイルとの一致も確認する。GPU 時間の欄は行縮約だけである。サイズは[実データのバイト数](../../results/qwen3-fold/column-size.csv)と照合できる。

## 同じ重みを2件で開く

[3群での単独検証](../../../../research/intents/I0113-bundle.md)は上で作った `col-jp` と `col-en` の入力を使う。重みの登録は同じだが、カタログとドメインを固定し直す。2件をまとめるにはスロットの順を先に決める。開示後に入力を入れ替えることはできない。

```sh
mkdir "$tmp/bundle"
cp "$tmp/col-jp/model" "$tmp/col-jp/registered" "$tmp/bundle"
(cd "$tmp/bundle" && "$exe" plan bundle &&
  AKITA_KEYS="$tmp/keys" AKITA_RESIDENT=1 AKITA_PARTIALS=check AKITA_WEIGHT_FOLD=check \
  AKITA_ROW_SPLIT=7 AKITA_DIGIT_DEPTH=7 "$gpu" prove bundle "$tmp/col-jp" "$tmp/col-en")
(cd "$tmp/bundle/left" && "$exe" verify bundle "$tmp/col-jp/request" 0)
(cd "$tmp/bundle/right" && "$exe" verify bundle "$tmp/col-en/request" 1)
python3 "$here/check.py" "$exe" "$tmp/bundle/left" bundle 0
python3 "$here/check.py" "$exe" "$tmp/bundle/right" bundle 1
python3 "$here/pair.py" "$gpu" "$tmp/bundle" "$tmp/keys" "$tmp/col-jp" "$tmp/col-en" bundle
```

検証用の[差分](../../results/qwen3-fold/bundle.tar.xz)はカタログ、両方の桁のコミットメントと開示を一度だけ含む。左右それぞれの帰着と検証経路を加える。入力、補助値、モデルと登録は `columns` の例から復元する。[集計](../../results/qwen3-fold/bundle.csv)は個別の検証、保存時に共通部分を1回数える場合、両者にそれぞれ配る場合を分けた。

## 群の候補と3ビット桁の Fold

`"$exe" sweep columns > "$tmp/columns.csv"` で[分割の表](../../results/qwen3-fold/columns.csv)を生成する。標準のカタログを構成して再読込する。shapes は連続する同じ形を一度だけ書いたもの。順に群内の枚数、環の次元、位置、各列のブロック数、開く部分環の素体係数数、内側の桁数、Fold の桁数、開示の桁数、外側の桁数。出力長の意味は [I0111](../../../../research/intents/I0111-columns.md) を参照。

上の `prove columns` と `prove bundle` で `AKITA_RESIDENT=1` と一緒に `AKITA_DIGIT_FOLD=bench` を指定する。既定の `stock` は標準 Akita の処理。`direct` は1位置、`tile` は幅64、`packed` は幅64で隣接する2個を32ビットで加算する。`check` は幅64の結果と標準を比較する。`bench` は3方式と標準を照合する。最初の位置からの順に桁を保持し、Metal にページ境界で共有する。

標準エラーの `digit-fold,` 行はデバイス、配置（単独0、同時の左1、右2）、項数、試行、順序、幅、方式、GPU ミリ秒。[3方式の比較](../../results/qwen3-fold/digit-fold3.csv)には入力名を加えた。試行 −1 は予熱で中央値から除く。[先の2方式](../../results/qwen3-fold/digit-fold2.csv)では幅64だけがタイルで、それ以外は1位置。両方の測定条件を [I0114](../../../../research/intents/I0114-packed-response.md) に記した。

## 最上位桁を分けた6枚

[I0115](../../../../research/intents/I0115-paired-limbs.md) では既存の `columns` のモデル登録と重みマスクを再利用する。新しいドメインとカタログで検証する。以下の `--check` は逐次生成を行い、全位置での因果的な一括計算との一致を調べる。ファイル生成モードでは `trace.py` の `--mlp` を `--six` に置き換える。桁表を保管しない場合は次のパイプも使える。

```sh
mkdir "$tmp/live-six"
cp "$tmp/col-jp"/model "$tmp/col-jp"/registered "$tmp/live-six/"
(cd "$tmp/live-six" && "$exe" plan six &&
  python3 "$here/trace.py" --stream "$tmp/col-jp" "$tmp/col-jp/request" --six --check |
  AKITA_RESIDENT=1 AKITA_KEYS="$tmp/keys" AKITA_PARTIALS=check AKITA_WEIGHT_FOLD=check \
  AKITA_DIGIT_FOLD=bench "$gpu" stream six "$tmp/col-jp/request" &&
  "$exe" verify six "$tmp/col-jp/request")
```

2件を一緒に開く場合は各依頼で `digits.i8` を作る。後述の `six-jp` と `six-en` の中に未圧縮の重みを置くのは、登録と不正な証人を使う試験のためである。

```sh
for n in jp en; do
  d="$tmp/six-$n"
  python3 "$here/trace.py" "$Q" "$d" "$exporter" --request "$tmp/col-$n/request" --six --check
  python3 "$here/equivalent.py" "$tmp/col-$n" "$d"
  (cd "$d" && "$exe" plan six && AKITA_KEYS="$tmp/keys" "$exe" register six)
done
export AKITA_KEYS="$tmp/keys" AKITA_RESIDENT=1 AKITA_PARTIALS=check
export AKITA_WEIGHT_FOLD=check AKITA_DIGIT_FOLD=bench AKITA_ROW_SPLIT=7 AKITA_DIGIT_DEPTH=7
(cd "$tmp/six-jp" && "$gpu" prove six request "$tmp/six-en")
mkdir "$tmp/duo"
cp "$tmp/six-jp/model" "$tmp/six-jp/registered" "$tmp/duo"
(cd "$tmp/duo" && "$exe" plan duo && "$gpu" prove duo "$tmp/six-jp" "$tmp/six-en")
python3 "$here/check.py" "$exe" "$tmp/six-jp" six
python3 "$here/check.py" "$exe" "$tmp/six-en" six
python3 "$here/check.py" "$exe" "$tmp/duo/left" duo 0
python3 "$here/check.py" "$exe" "$tmp/duo/right" duo 1
AKITA_WEIGHT_FOLD=short AKITA_DIGIT_FOLD=packed AKITA_PARTIALS=reuse \
  python3 "$here/false.py" "$gpu" "$tmp/six-jp" six
python3 "$here/pair.py" "$gpu" "$tmp/duo" "$tmp/keys" "$tmp/six-jp" "$tmp/six-en" duo
unset AKITA_KEYS AKITA_RESIDENT AKITA_PARTIALS AKITA_WEIGHT_FOLD AKITA_DIGIT_FOLD AKITA_ROW_SPLIT AKITA_DIGIT_DEPTH
```

[検証材料の差分](../../results/qwen3-fold/six.tar.xz)にはカタログ、帰着、桁のコミットメント、開示、2件での経路が入る。依頼とモデル登録、補助値は元と同一である。`replay.sh` が検証側のファイルを復元する。配置3の測定値は `duo` の右の列である。

## 証明全体と各ラウンド

`AKITA_PHASES=1` を付けると、単独の `columns` と `six` で標準エラーの `phase` 行に区間名、依頼番号または0始まりのラウンド番号、経過ナノ秒を出す。帰着の中に入力処理、度数表、各ラウンド、終端の費用が含まれる。GPU 列も既に対応する区間に入っている。

```sh
python3 "$here/phases.py" "$gpu" "$tmp/keys" "$tmp/profile" \
  "$tmp/col-jp" "$tmp/col-en" "$tmp/six-jp" "$tmp/six-en"
```

[段階別の記録](../../results/qwen3-fold/phases.csv)は同一プロセスの2件でピークを共有する。重みの費用は最初の1件にだけ記録する。両者とも登録後の合計 `request_ms` から固定費を除く。[ラウンドの記録](../../results/qwen3-fold/rounds.csv)は第1ラウンドを1とした。比較の条件と解釈は [I0116](../../../../research/intents/I0116-profile.md) に記載した。

## 下位桁の先行縮約

`six` と `duo` の証明で `AKITA_LOW` を指定する。既定の `stock`、数値項だけ先に縮約する `project`、さらに GPU で範囲を調べる `direct`、第3ラウンドで [I0102 の方法](../../../../research/intents/I0102-moments.md)も使う `metal` がある。`check` は元のラウンドを再計算し、度数表と係数から照合する。GPU では上記と同じ常駐設定を使う。

```sh
python3 "$here/phases.py" "$gpu" "$tmp/keys" "$tmp/profile-low" "$tmp/six-jp" "$tmp/six-en"
```

[4方式の比較](../../../../research/intents/I0117-low-projection.md)は全ての検証材料を照合する。GPU 列は該当するホスト区間に含まれる。単独の開示も2件をまとめた開示も、検証器の指定は元と同じである。

## ゲートの評価

`six` と `duo` の証明で `AKITA_GATE=metal` を使うと、最初の10ラウンドのゲートのメッセージを同じ3枚の3ビット配列から作る。初回の整数格子を元の拡大体での評価にするには `field`、元の手順とも全ラウンドで照合するには `check` を使う。既定値は `stock`。深さは2〜10であり、展開した後はその値を使う。GPU の指定には常駐設定が必要。

```sh
export AKITA_KEYS="$tmp/keys" AKITA_RESIDENT=1 AKITA_PARTIALS=reuse AKITA_ROW_SPLIT=7 AKITA_DIGIT_DEPTH=7
export AKITA_WEIGHT_FOLD=short AKITA_DIGIT_FOLD=packed AKITA_LOW=metal AKITA_GATE=check
(cd "$tmp/six-jp" && "$gpu" prove six request "$tmp/six-en")
(cd "$tmp/six-jp" && "$exe" verify six request)
(cd "$tmp/six-en" && "$exe" verify six request)
unset AKITA_LOW AKITA_GATE AKITA_KEYS AKITA_RESIDENT AKITA_PARTIALS AKITA_ROW_SPLIT AKITA_DIGIT_DEPTH AKITA_WEIGHT_FOLD AKITA_DIGIT_FOLD
AKITA_PROFILE_GATE=1 python3 "$here/phases.py" "$gpu" "$tmp/keys" "$tmp/profile-gate" "$tmp/six-jp" "$tmp/six-en"
```

[比較結果](../../../../research/intents/I0118-small-grid.md)では H の3方式とも `AKITA_LOW=metal` を使う。`equivalent.py` は7枚から6枚への変換確認と、第1ラウンドの最高次の項に寄与し得る組数の集計を行う。

## 重み検査での入力の共有

`AKITA_BASIS=quadratic` は重みの検査の2次式から9点を作る。`shared` はさらに列方向の最初の10ラウンドで同じ入力への係数を先に重み側に掛ける。`check` は各メッセージと第10ラウンド後の係数を元の方法に照合する。既定値は `stock`。検証者にも `shared` を指定できる。[モデルと独立の検証者、証明者の比較](../../../../research/intents/I0119-weight-basis.md) を再現するには次を使う。

```sh
AKITA_OPEN_PHASES=1 AKITA_PROFILE_BASIS=1 python3 "$here/phases.py" "$gpu" "$tmp/keys" "$tmp/profile-basis" "$tmp/six-jp" "$tmp/six-en"
python3 "$here/verifier-peak.py" "$gpu" "$tmp/verifier.csv" "$tmp/six-jp" "$tmp/six-en"
```

## Akita 内部の観測

上の常駐、短い加算、桁のペア、部分評価の再利用を有効にした状態で実行する。`AKITA_OPEN_PHASES` は元の Akita が記録する区間を標準エラーに出す。計測の負荷を避けるには環境変数を外す。

```sh
export AKITA_BASIS=shared AKITA_GATE=metal AKITA_LOW=metal AKITA_OPEN_PHASES=1
(cd "$tmp/six-jp" && "$gpu" prove six request "$tmp/six-en") >"$tmp/single.log" 2>&1
(cd "$tmp/duo" && "$gpu" prove duo "$tmp/six-jp" "$tmp/six-en") >"$tmp/joint.log" 2>&1
unset AKITA_OPEN_PHASES AKITA_BASIS AKITA_GATE AKITA_LOW
python3 "$here/opening.py" "$tmp/single.log" "$tmp/joint.log" > "$tmp/opening.csv"
```

[記録の読み方](../../../../research/intents/I0120-opening.md) に各列の包含関係を示した。親と子を二重に数えない。

## 桁幅の比較

[3〜6ビットの開示計画](../../../../research/intents/I0121-opening-basis.md) と [個別に固定した登録の検証](../../../../research/intents/I0122-new-registration.md)。指定は `six` と `duo` が読む。元の設定は `AKITA_OPENING=3`。後半の幅を広げる `tail5`、`tail6` は重みの登録を維持する。`4`、`5`、`6` は登録も開示も指定した幅で計画する。推論の整数と証人の3ビット桁は全て同じ。カタログを含む指紋は各構成で異なる。

検証専用の追加5構成は `"$here/widths.sh" "$exe"` で確認する。全ファイルの変更試験には先頭に `AKITA_MUTATE=1` を付ける。上の検証用アーカイブから公開する値とモデル定数を再利用する。追加アーカイブには重みを含めていない。

```sh
mkdir "$tmp/plans"
(cd "$tmp/plans" && "$exe" widths six >widths.csv 2>widths.log && "$exe" producers six >producers.csv 2>producers.log)
python3 "$here/widths.py" "$gpu" "$tmp/keys" "$tmp/plans" "$tmp/cases" "$tmp/six-jp" "$tmp/six-en"
python3 "$here/compare.py" "$gpu" "$tmp/keys" "$tmp/cases" "$tmp/comparison.csv"
```

計画は固定した版を使い、成立しない幅は標準エラーに記録する。producers.log の rebuilt 行は先頭2列が登録種別と幅、3列目以降は widths.csv と同じ。実行時にはカタログと登録を指紋に照合する。比較用のディレクトリと元の2件は同じファイルシステムに置く。桁はハードリンクで共有し、新しい証明を書いた後に基準の構成ごとにファイルを照合する。ホスト区間は ms で、最後の GPU 時間は開示区間の中に含まれる。

## 54、216、1,024位置

[公開データと計測結果](../../results/qwen3-fold/panels.csv)。54位置の証明は重みなしで再生できる。第2引数に登録済みの重みの絶対パスを渡すと他の3件の大きな公開中間値も再生成し、元のハッシュを確認する。検証器に渡すディレクトリから重みへのリンクを消してから検証する。実行ファイルも絶対パスを使う。

```sh
"$here/panels.sh" "$exe"
PYTHON="$py" AKITA_MUTATE=1 "$here/panels.sh" "$exe" "$tmp/six-jp"
```

証明を作り直す場合は既存の six の登録、重み、GPU 用の鍵を共用する。py は NumPy と MLX などをインストールした Python。下の ck は Qwen3-0.6B のディレクトリ。モデルの位置回転を拡張し、従来の重みへのハードリンクを作るため six-jp と同じファイルシステムで実行する。研究用の既知の列を使う場合は panels.py の最後にバイナリの request の絶対パスを追加する。

```sh
mkdir "$tmp/panel-plans"
(cd "$tmp/panel-plans" && "$exe" panels six >panels.csv)
export PYTHONPATH="$here/../../../" RAYON_NUM_THREADS=4 RUST_MIN_STACK=67108864
export AKITA_KEYS="$tmp/keys" AKITA_RESIDENT=1 AKITA_PHASES=1
export AKITA_WEIGHT_FOLD=short AKITA_DIGIT_FOLD=packed AKITA_PARTIALS=reuse AKITA_BASIS=shared
export AKITA_LOW=metal AKITA_GATE=metal AKITA_DIGIT_DEPTH=7 AKITA_ROW_SPLIT=7
ulimit -s 65520
for t in 54 216 1024; do
  export AKITA_PANELS="$t"
  "$py" "$here/panels.py" "$ck" "$tmp/six-jp" "$tmp/p$t" "$t"
  (cd "$tmp/p$t" && cp "$tmp/panel-plans/panels-$t.akita" joint.akita &&
    "$py" "$here/trace.py" --stream . request --six --panels "$t" --check >input.bin &&
    /usr/bin/time -l "$gpu" stream six request <input.bin)
done
python3 "$here/panel-changes.py" "$gpu" "$tmp/p54"
```

AKITA_PANELS は計画の最大位置数。省略時は従来の27位置。許される応答長はそれぞれ24、96、128で、勝者の差の桁数など別の範囲条件も残る。各パネルの上限に合わせて領域を取る。登録済みの各計画とモデルは指紋を固定しており、同じ重みでも別の計画と混ぜられない。

## 整数 Attention

[I0125](../../../../research/intents/I0125-exact-attention.md) は証明の内容を変えずに、公開された値から整数 Attention を計算する。AKITA_ATTN は省略時 stock。host は可変幅の並列 CPU、metal は Metal、host-wide と wide はそれぞれ強制64ビット。check は元の計算と新しい計算を比較する。検証器は証明者とは別の方法を選べる。メモリの小さい検証器は portable ビルドで host を使える。

```sh
(cd "$tmp/p1024" && AKITA_PANELS=1024 AKITA_ATTN=check "$gpu" verify six request)
(cd "$tmp/p1024" && AKITA_PANELS=1024 AKITA_ATTN=host "$exe" verify six request)
python3 "$here/attention-cost.py" "$gpu" "$exe" "$tmp/keys" "$tmp" "$tmp/attention-times.csv" 1024 216 54
```

各 p ディレクトリには先の入力ファイルと証明の基準値が必要。各実行で証明を作り直す。基準の公開ファイルを一時ディレクトリに複写し、再計算した証明のバイト列を照合する。検証はそのディレクトリで別プロセスとして行う。Attention は inputs の内数。inputs、2個の prefix、digits、gate、advance は application の内数。CPU の準備、検証専用処理など全てを区間に分けた表ではない。各層の整数上限を調べるには trace.py の引数に --attention-counts を加え、標準エラーの attention 行を用いる。

## 24個の入力に続く1,001個の予測

[I0127](../../../../research/intents/I0127-long-reply.md) の固定長の接頭辞を検証する。AKITA_PANELS=prefix は最後の予測での終了を要件に含めない。従来の AKITA_PANELS=1024 は最初の終了までを検査する。既存の panels.sh に重みのディレクトリを渡すと、新しい例も公開ファイルの再生成と検証の対象になる。

上の54位置から1,024位置までの実験と同じ環境変数を使う。先に panels six で計画を出力しておく。既知の列を使うときは prefix.py の代わりに prefix.tar.xz の pprefix/request と pprefix/mlx-tiles.sha256 を p1001 に置ける。実際の検証器は MLX のハッシュを使わない。

```sh
mkdir "$tmp/p1001"
"$py" "$here/prefix.py" "$ck" "$tmp/p1001"
cp "$tmp/p1001/request" "$tmp/p1001/request.seed"
"$py" "$here/panels.py" "$ck" "$tmp/six-jp" "$tmp/p1001" 1024 "$tmp/p1001/request.seed"
export AKITA_PANELS=prefix AKITA_ATTN=metal AKITA_ALGEBRA=both
(cd "$tmp/p1001" && cp "$tmp/panel-plans/panels-prefix.akita" joint.akita &&
  "$py" "$here/trace.py" --stream . request --six --panels 1024 --prefix --mlx >input.bin &&
  /usr/bin/time -l "$gpu" stream six request <input.bin)
python3 "$here/test-prefix.py" "$exe" "$tmp/p1001"
python3 "$here/attention-cost.py" "$gpu" "$exe" "$tmp/keys" "$tmp" "$tmp/charts-times.csv" algebra 1001 1024 54
```

[I0126](../../../../research/intents/I0126-square-charts.md) の AKITA_ALGEBRA は stock、square、chart、both。square は範囲多項式の平方、chart は第2ラウンドの表、both は併用。省略時は stock。比較用スクリプトはこの4通りを順番を変えて4巡する。1001 は p1001 の固定長接頭辞、1024 は p1024 の終了までの実例を指す。positions と predictions は記録で区別している。

## 推論から直接証明を作る

[I0128](../../../../research/intents/I0128-shared-bins.md) の AKITA_BINS は stock、parallel、split、wide。parallel は D の表と H の区画ごとのホスト並列化、split はさらに16座標の共通集計、wide はさらに数値項の遅延還元を使う。省略時は stock。

[I0129](../../../../research/intents/I0129-trace.md) の infer は Metal 対応ビルドを使い、Q10 の重みを AKITA_KEYS から復元して、トークン列から最初の層、最後の層、全語彙、Akita 開示までを処理する。受け取る request は応答 ID を含む。重みや計画の初回登録と応答の通常生成は別工程。次の基本例には p1001 から複写した5ファイルと keys だけを使う。AKITA_PANELS を 54、216、1024 にし、対応する登録を選べば最初の終了までの例も処理できる。

```sh
mkdir "$tmp/direct" "$tmp/public"
for f in request model registered matrix.akita joint.akita; do cp "$tmp/p1001/$f" "$tmp/direct/"; done
export AKITA_PANELS=prefix AKITA_BASIS=shared AKITA_ATTN=metal AKITA_ALGEBRA=both AKITA_BINS=wide
export AKITA_KEYS="$tmp/keys" AKITA_RESIDENT=1 AKITA_WEIGHT_FOLD=short AKITA_DIGIT_FOLD=packed
export AKITA_ROW_SPLIT=7 AKITA_DIGIT_DEPTH=7 AKITA_PARTIALS=reuse AKITA_LOW=metal AKITA_GATE=metal
(cd "$tmp/direct" && "$gpu" infer six request)
for f in request model registered joint.akita hints bits reduction opening; do
  cmp "$tmp/direct/$f" "$tmp/p1001/$f" && cp "$tmp/direct/$f" "$tmp/public/"
done
(cd "$tmp/public" && unset AKITA_KEYS AKITA_RESIDENT && AKITA_ATTN=host AKITA_CHECK_ORDER=1 "$exe" verify six request)
```

照合専用に AKITA_TRACE=check を付けると Accelerate の倍精度計算で生の出力を全件照合する。AKITA_TRACE_DUMP に存在しないファイル名を指定すれば入力ストリームと同じ全バイトを保存し、cmp で元の input.bin と照合できる。AKITA_PHASES=1 で各行列の内訳を出す。これらの照合とダンプは時間の比較時には使わない。集計用の head-cover.py は元の桁を復号するため、4個の p ディレクトリに input.bin が必要。

```sh
python3 "$here/attention-cost.py" "$gpu" "$exe" "$tmp/keys" "$tmp" "$tmp/bins-times.csv" bins 1001 54
"$py" "$here/trace-cost.py" "$gpu" "$py" "$tmp/keys" "$tmp" "$tmp/trace-times.csv" wide 1001 54
"$py" "$here/head-cover.py" "$tmp" "$tmp/head-cover.csv" 54 216 1024 1001
"$py" "$here/head-metric.py" "$tmp" "$tmp/head-metric.csv"
```

[I0130](../../../../research/intents/I0130-suffix.md) では通常の検証器に加えて、Akita の対話の型と長さを出力する照合用ビルドを使った。記録した乱数の個数はアプリケーションでの帰着だけを対象とする。

```sh
AKITA_METAL=0 AKITA_AUDIT=1 "$here/build.sh" "$tmp/akita" "$tmp/audit"
(cd "$tmp/public" && unset AKITA_PHASES AKITA_CHECK_ORDER && AKITA_ATTN=host AKITA_PANELS=prefix \
  "$tmp/audit/target/release/akita-fold-check" verify six request 2>"$tmp/prefix-events.csv")
```

## 既知の埋め込みと語彙の代表を使う例

[I0133](../../../../research/intents/I0133-certified-head.md) の例は上の p1001 と同じ応答を使う。最終 ID が入力にあって、未知の全候補に対する十分な差があり、代表位置が714個以下になる場合に使える。条件に合わない依頼は元の prefix とその登録を使う。verify は登録と全ての割当を検査する。p1001 の元の重みと別の登録を混ぜない。以下では here、tmp、gpu、exe、py、ck は絶対パスで、上にある infer の設定を継続する。

```sh
export PYTHONPATH="$here/../../../" AKITA_PANELS=cover AKITA_PHASES=1
unset AKITA_TRACE_DUMP AKITA_HEAD_MAXIMA AKITA_HEAD_ASSIGNMENT
mkdir "$tmp/pcert" "$tmp/pmax"
(cd "$tmp/pcert" && "$gpu" plan six)
"$py" "$here/cover-register.py" "$tmp/p1001" "$tmp/pcert"
(cd "$tmp/pcert" && AKITA_TRACE_DUMP=input.bin "$gpu" infer six request)
"$py" "$here/cover-check.py" "$tmp" "$tmp/pcert"
"$py" "$here/decode-peaks.py" "$ck" "$tmp/p1001" "$tmp/pcert" "$tmp/maxima.bin" "$tmp/readout-times.csv"
for f in matrix.akita joint.akita model registered request; do cp "$tmp/pcert/$f" "$tmp/pmax/"; done
(cd "$tmp/pmax" && AKITA_HEAD_MAXIMA="$tmp/maxima.bin" AKITA_TRACE_DUMP=input.bin "$gpu" infer six request)
for f in input.bin hints bits reduction opening; do cmp "$tmp/pcert/$f" "$tmp/pmax/$f"; done
"$py" "$here/test-cover.py" "$exe" "$tmp/pcert"
"$py" "$here/false-cover.py" "$gpu" "$tmp/pcert" "$tmp/keys"
"$py" "$here/trace-cost.py" "$gpu" "$py" "$tmp/keys" "$tmp" "$tmp/trace-times.csv" wide --cover 1001 54
```

[I0134](../../../../research/intents/I0134-decode-max.md) では通常の逐次生成で既に計算済みの出力から、各位置10個の最大値を読む。AKITA_HEAD_MAXIMA に渡す40,040 B と、代わりに AKITA_HEAD_ASSIGNMENT に渡せる2,002 B の割当はどちらも信用しない。割当は pcert/hints の末尾2,002 B から切り出せる。両方の指定はできない。どちらも渡さなければ証明時に全スコアを求めて探索する。検証用に渡すファイルは上の public と同じ名前の8個で、最大値も重みも不要。登録が異なるため必ず cover 用の8個をそろえる。

## 内部コミットと第3ラウンドの照合

[I0135](../../../../research/intents/I0135-inner.md) と [I0136](../../../../research/intents/I0136-extrema.md) の AKITA_INNER は stock、metal、probe、check。metal は圧縮した桁の内部コミットに2法の変換、probe はさらに極値を探す。1,024位置のパネルで AKITA_PARTIALS=reuse と併用する。[I0137](../../../../research/intents/I0137-rational.md) の AKITA_GRID は stock、d、h、both、check。d は数値桁、h はゲート、both は両方。各設定の既定値は stock。check は計測から外して、同じ入力の従来の計算に照合する。

```sh
for kind in cover prefix 1024; do
  case "$kind" in
    cover) src=pcert ;;
    prefix) src=p1001 ;;
    1024) src=p1024 ;;
  esac
  dst="$tmp/inner-$kind"
  mkdir "$dst"
  for f in model joint.akita matrix.akita registered request; do cp "$tmp/$src/$f" "$dst/"; done
  (cd "$dst" && AKITA_PANELS="$kind" AKITA_INNER=check AKITA_GRID=check "$gpu" stream six request <"$tmp/$src/input.bin")
  for f in hints bits reduction opening; do cmp "$tmp/$src/$f" "$dst/$f"; done
done
"$py" "$here/trace-cost.py" "$gpu" "$py" "$tmp/keys" "$tmp" "$tmp/grid-times.csv" wide --grid 1001
```

## 1,024個の入力から次の1個を証明する

[I0138](../../../../research/intents/I0138-independent.md) の next は最初の EOS までの証明と別の主張。p1024 と p1001 を作成済みとする。WikiText の照合には pyarrow と前述の Qwen 環境を使う。計測用の session-cost.py は出力ファイル名を固定しているため空の作業用ディレクトリを使う。全体の時間とピークは1セッションについて同じ値を各行に記録している。

```sh
mkdir -p "$tmp/measure" "$tmp/pnext"
cp "$tmp/p1024"/{model,matrix.akita,registered} "$tmp/pnext/"
cp "$tmp/panel-plans/panels-next.akita" "$tmp/pnext/joint.akita"
curl -fLsS 'https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/validation-00000-of-00001.parquet' -o "$tmp/qwen-wiki.parquet"
"$py" "$here/next-input.py" "$ck" "$tmp/qwen-wiki.parquet" "$tmp" "$tmp/measure/next-input.csv"
"$py" "$here/session-cost.py" "$gpu" "$tmp" "$tmp/measure" next both
"$py" "$here/test-next.py" "$gpu" "$tmp"
```

infer six request の後に別ディレクトリのパスを複数渡すと、各ディレクトリの request を順に読み、それぞれに4ファイルを書き込む。最初のディレクトリに対応するモデルと設定、登録を用意する。2件目以降の依頼は先行する証明を必要としない。個別に検証する。

[配布分](../../results/qwen3-fold/next.tar.xz)は検証用の3ファイルと各依頼の3ファイル、ハッシュのみ。次は1件だけを検証する例。本人の入力を使い、ほかの依頼と重みを持ち込まない検証プロセスを分離する。公開の中間値を復元する前処理に元の重みを使う。依頼者が hints を受け取ったときはそのまま使える。

```sh
archive="$here/../../results/qwen3-fold"
mkdir -p "$tmp/recheck"
(cd "$archive" && shasum -a 256 -c next.sha256 && tar xf next.tar.xz -C "$tmp/recheck")
job=wiki00
dst="$tmp/recheck/pnext/$job"
cp "$tmp/recheck/pnext"/{model,joint.akita,registered} "$dst/"
cp "$tmp/pnext/$job/request" "$dst/"
(cd "$tmp/p1024" && "$py" "$here/trace.py" --stream . "$dst/request" --six --panels 1024 --next) | tail -c "$(awk -F, -v k="$job" '$3==k{print $22;exit}' "$archive/session-next.csv")" > "$dst/hints"
(cd "$dst" && shasum -a 256 -c packet.sha256 && rm packet.sha256 && AKITA_PANELS=next AKITA_BASIS=shared AKITA_ATTN=host "$exe" verify six request)
```

54位置の比較には p54 のほか p54-jp、p54-en を下の通り用意する。長い応答の比較では [I0141](../../../../research/intents/I0141-hold.md) の AKITA_HOLD を使う。stock、attention、full、check のうち、check は全ての保持値を元の計算から得た縮約に照合する。保持は infer の証明側だけに作用する。

```sh
for lang in jp en; do
  d="$tmp/p54-$lang"
  "$py" "$here/panels.py" "$ck" "$tmp/six-jp" "$d" 54 "$tmp/six-$lang/request"
  cp "$tmp/p54/joint.akita" "$d/"
  (cd "$d" && "$py" "$here/trace.py" --stream . request --six --panels 54 | AKITA_PANELS=54 "$gpu" stream six request)
done
"$py" "$here/session-cost.py" "$gpu" "$tmp" "$tmp/measure" 54 both
"$py" "$here/trace-cost.py" "$gpu" "$py" "$tmp/keys" "$tmp" "$tmp/measure/retained-both.csv" wide --hold both 1001
```

## Residual proof

The [optional state group](../normal/README.md) opens 57 steps of normalization with the O and down updates on the same requests. The [shared-table audit](../../results/qa-review/README.md) compares this verifier's attention tensors with the earlier Q10 segment.

## Shared attention proof

[The shared group](../causal/README.md) binds all 448 attention heads to both of the model's read points. Use `AKITA_STATE=1` with `AKITA_QA=1` for public row energies or `AKITA_QA=interval` for checked norm intervals. The examples include a weight-free verifier, a 1,001-prediction request and the paired communication and memory measurements.
