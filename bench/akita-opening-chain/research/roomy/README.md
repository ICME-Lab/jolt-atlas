# 公式の小型 MoE から Akita への帰着

[I0142](../../../../research/intents/I0142-roomy.md) の独立した実験。対象は FlashProve の公開合成重み、8層、64位置、語彙512、各位置で4個から1個を選ぶ MoE 層が4層。暗号学的な秘匿性はない。すべての PCS は未改変の Akita。公式の整数推論器の演算と表を使い、cp_prove や FlashProve の PCS にはリンクしない。

## 再生

このディレクトリを起点とする。上流の Akita は [b2a2506e](https://github.com/LayerZero-Labs/akita/tree/b2a2506e0f3b4f86321106d253c4a8521c434e99)、FlashProve は [9e2bdd8f](https://github.com/anthropics/FlashProve/tree/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c)。akita, flash に各 checkout の絶対パスを設定する。Rust 1.99.1 と Python 3.13、torch 2.13.0、numpy 2.5.5 で作成した。

```sh
here=$PWD
work=$(mktemp -d)
export PYTHONPATH="$flash/integrations/vllm/integer_model"
export RAYON_NUM_THREADS=4 RUST_MIN_STACK=67108864 OMP_NUM_THREADS=4
kit="$flash/prover/examples/target_small_f2_roomy"
ref="$here/../../results/roomy"
"$here/build.sh" "$akita" "$work/build"
exe="$work/build/target/release/roomy"
(cd "$ref" && shasum -a 256 -c examples.sha256)
for name in roomy example; do
  tar xf "$ref/$name.tar.xz" -C "$work"
  (cd "$work/$name" && python3 "$here/model.py" verify "$exe" "$kit" . .)
done
```

request と answer は検証したい公開の列と最終 ID。依頼者は自分のものに一致するか照合する。request の末尾の二語は検査する半開区間。例ではそれぞれ [15,64) と [60,64)。joint.akita と registered は固定のモデルと設定用の2ファイル。bridges と core が1件ごとの証明に必要となる。初めの二つの例の答えは284と199。core だけでは検証できない。

検証者は model.py の verify を呼ぶ。モデルの再計算、範囲の検査、位置の選択とルーティングをここで行う。Rust の check は内部の受け渡しであり、そこで必要な入力表や行番号を外部の証明者から受け取ってはならない。設定のハッシュと埋め込みの作り方は検証プログラムの一部。登録を再計算することで確認できる。

## 生成

```sh
mkdir -p "$work/keys" "$work/public"
python3 "$here/reference.py" "$flash"
python3 "$here/fixtures.py" "$flash" "$work/cases"
python3 "$here/layout.py" "$kit" "$work/keys"
(cd "$work/keys" && "$exe" plan && "$exe" register)
cp "$work/keys"/{joint.akita,registered} "$work/public/"
python3 "$here/model.py" prove "$exe" "$kit" "$work/keys" "$work/cases"/{roomy,example,constant,new,full} --device cpu --audit
python3 "$here/model.py" verify "$exe" "$kit" "$work/public" "$work/cases"/{roomy,example,constant,new,full}
python3 "$here/negative.py" "$exe" "$kit" "$work/keys" "$work/cases"
```

--audit は整数での再計算で全247,808個の部分和を照合する。比較測定には含めない。--device cuda のとき推論と重みの加重和が GPU、範囲・積和の帰着と Akita はホスト側である。CPU での実行は登録と正しさの検査用。上流の BlockWeights で実際のタイルを作る。SyntheticWeights は埋め込みが同じでも行列は異なる。

[全ファイルと得点の照合値](../../results/roomy/manifest.json)、[参照モデル](../../results/roomy/reference.json)、[変更試験](../../results/roomy/negative.log)。秘匿性、Fiat–Shamir 変換を含む証明全体の安全性、Qwen での速度はこの試験からは出ない。

## H100 での対照測定

使用した [測定ファイル](../../results/roomy/h100/) は [比較](../../../../research/intents/I0142-roomy.md)に対応する。実行には前節までで生成した入力と鍵一式、Linux の Rust 実行ファイルと [従来の比較用パッケージ](../../omega/README.md)の package.tar.gz が必要。pack.py はパッケージと使用するファイルの照合値を確認し、原版の cp_commit、cp_prove、cp_verify、設定、公開 seed だけをそこから取り込む。probe.py には元の比較用スクリプトからメモリ検査と依頼名の付け方を転記する。

```sh
export CC_x86_64_unknown_linux_musl=clang AR_x86_64_unknown_linux_musl=llvm-ar
export CARGO_TARGET_X86_64_UNKNOWN_LINUX_MUSL_LINKER="$(rustc +1.99.1 --print sysroot)/lib/rustlib/aarch64-apple-darwin/bin/rust-lld"
"$here/build.sh" "$akita" "$work/linux" --target x86_64-unknown-linux-musl
driver="$work/linux/target/x86_64-unknown-linux-musl/release/roomy"
python3 pack.py "$package" "$flash/integrations/vllm/integer_model" "$work" "$work/send" "$driver"
```

公式パッケージと組み合わせるのは、Rust 1.99.1 に同ターゲットを追加した Apple Silicon Mac でビルドしたバイナリ。[Linux 実行環境](../../results/roomy/h100/machine.json)に trial.tar.gz を展開し、GPU 1台を使える非 root の所有者で実行する。作業ディレクトリは他ユーザーからアクセスできないものとする。Rust 実行ファイルは静的リンク。測定の内部で実行する Python と CUDA はコンテナ内のものを使う。

```sh
cd trial
umask 077
ulimit -s 65520
python3 -u gpu.py
```

gpu.py は元のモデル ID と全ての原版検証結果を要求する。Akita 側は全証明、公開値、応答、語彙得点のハッシュを参照用の実行と比較する。audit の整数計算を計時対象から外す。実行順は原版、Akita 版、追加の照合。1回の起動で各方式を測定した。繰り返し入力の結果のキャッシュは使わない。

- 生成の release_ns は2件目までの証明ファイルの ctime を使う。7区間の合計に対する入力位置数と検証する予測数を分ける。
- GPU 使用量は NVML の装置全体の使用量で、開始前の約501 MBを含む。約5ミリ秒おきに調べる。ホスト RSS は子プロセスを含めた同時のサンプル。短いピークは捕捉できない。
- cuda.log の ns 行の3区間は [Rust 側](roomy.rs)のコミットまで、和検査まで、開示まで。proof 行にある6個の時間は [Python 側](model.py)の推論、点の受信、重みの縮約、送信、応答の受信と書込み、合計。同じ待ち時間を含むため両方の計時を足さない。
- 1件ごとに原版は cp_verify、Akita 版は client.py から model.py と Rust 検証器を使う。公式の照合はコマンドの起動を含む。Akita は Python を立ち上げる1件と、Python を使い続けた場合の各件の両方を記録する。
