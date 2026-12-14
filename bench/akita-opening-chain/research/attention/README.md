# Qwen3 の公開中間値と因果的 Attention の検証

[I0143](../../../../research/intents/I0143-traffic.md)、[I0144](../../../../research/intents/I0144-quotient.md)、[I0145](../../../../research/intents/I0145-head-check.md) の実験。対象は Q10、1,024 位置で幅128のヘッドを一つ選んだもの。全ての Q,K,V と64個の表の値が公開入力に含まれる。公開入力を別の計算に結び付ける手続きはこの実験に含まない。

## 参照値を渡さずに検証

このディレクトリを起点とし、akita は [上流](https://github.com/LayerZero-Labs/akita/tree/b2a2506e0f3b4f86321106d253c4a8521c434e99)の作業ツリーの絶対パス。Rust 1.99.1 を使った。

```sh
here=$PWD
work=$(mktemp -d)
out="$here/../../results/attention"
export RAYON_NUM_THREADS=4 RUST_MIN_STACK=67108864
AKITA_HEAD=1 "$here/../roomy/build.sh" "$akita" "$work/build"
exe="$work/build/target/release/head"
(cd "$out" && shasum -a 256 -c head.sha256)
tar xf "$out/input.tar.xz" -C "$work"
cp "$out/head.bin" "$work/packet"
(cd "$work" && "$exe" verify)
```

入力は wiki00、層27、ヘッド15。input の先頭は非負の整数の表64バイト。残りは回転後の Q、K と V の順で、各表が行優先の符号付き32ビットのリトルエンディアン。受理したときに表示するのは点を識別するハッシュと評価値。点は入力・選択した位置と分母・上位の補正・最初のコミットから決まる。サンプルの表示だけを他のプロトコルに渡してはならない。

## 測定と証明の生成

[既存の推論証明](../qwen-fold/README.md)から、root の下に p54、p216、p1024、pmax、pnext を用意する。初めの4個はそれぞれ登録と1件の証明のファイルを同じ場所に置く。pnext では登録を共通にして stop、prefix、wiki00 等の下に各入力と証明を置く。gpu は同じ手順でビルドした Metal 有効の実行ファイル。以下は macOS、NumPy と Python の blosc 1.11.4 を使う。

```sh
mkdir "$work/keys" "$work/results"
python3 traffic.py "$root" "$gpu" "$work/results/traffic.csv"
python3 measure.py "$root" "$work/results" "$work/fixtures" p54 p216 p1024 pmax wiki00 wiki01 wiki07 wiki16 wiki23
(cd "$work/keys" && "$exe" plan)
python3 check.py "$exe" "$work/fixtures" "$work/keys" "$work/results"
```

measure.py は因果マスク内の全組を調べる。独立検証に使うプログラムは head.rs。check.py は測定用のファイルを公開入力と参照値に分け、検証のディレクトリに参照値を置かない。[測定データ](../../results/attention/head.csv)の generate、prepare、reduce、open は証明者内部の区間。prove、verify はそれぞれプロセスの実時間と peak memory footprint。起動とファイルの読出しを含む。[変更試験](../../results/attention/head.log)は検証時の変更と、故意に不正な値で証明しようとした結果を区別している。
