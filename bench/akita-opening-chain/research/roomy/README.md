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
