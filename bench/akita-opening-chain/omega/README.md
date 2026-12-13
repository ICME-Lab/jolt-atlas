# Akita を使う FlashProve の推論証明

この実験では [FlashProve のオンライン LIN](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/blocks/iop/lin.h) で、共通の重み縮約ベクトル \(\Omega\) を Akita でコミットし、バッチ全体で一度開示する。各依頼の検証者は公開のモデル ID、検証鍵、設定、入力、応答、自分の証明だけで、共有の検査と自分の検査を行う。モデルの秘密鍵、重みファイル、他の依頼、CUDA は独立検証に使わない。

- [数学的な条件](../../../specs/akita-omega.md)に、異なる標数での正確な内積と桁の検査を記載した。公開の重みと依頼に限定する。依頼間や重みの秘匿は保証しない。
- [変更箇所](flashprove.patch)は、同じ \(\Omega\) に対する共有の等式と各依頼の内積を新しい開示に結び付ける。整数推論、モデルの鍵作成、元の表へのコミットメント、LINK、区間証明と依頼ごとの他の PCS は FlashProve が担当する。この構成での時間比較から Akita 単独の PCS 性能の優劣は決められない。
- [橋渡しの処理](bridge.cpp)が [GPU](device.cu) で作った開示を各依頼の証明に入れる。[Rust 検証器](verify.rs)はビルド時の Akita のカタログから所定の設定を求め、通常の作業証明も検査する。実行時に証明者の設定ファイルは受け付けない。
- `native-bits` は元の検査に与えた目標。`overall-bits=unassessed` は複合プロトコル全体のビット安全性が未評価であることを示す。`YES` はそのモデル ID の整数推論について指定された位置で検査を通ったことを示す。浮動小数点の原モデルと全出力が同じかどうかは別の評価になる。
- FlashProve の本来の [運用上の前提](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/operators-duties.md)を参照する。この変更版は研究用で、FlashProve の形式証明の対象外である。

## ビルド

`bench/akita-opening-chain` から実行する。Linux x86-64 向けのビルドには Docker、Rust の 1.99.1 と `x86_64-unknown-linux-gnu` ターゲット、Clang と llvm-ar、依存クレートのローカルキャッシュを使う。較正には uv と Python 3.13 を使う。`OUT` には新しいディレクトリ名を指定する。コンテナ内で CUDA のアセンブルは一つずつ行う。

```sh
OUT="$PWD/target/omega"
mkdir -p target
bash omega/build.sh "$FLASH_PROVE_CHECKOUT" "$OUT"
bash omega/calibration.sh "$OUT/upstream" "$OUT/calib"
bash omega/package.sh "$OUT"
```

[固定した FlashProve](https://github.com/anthropics/FlashProve/tree/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c) のソースを展開し、元の証明器と検証器を `native` に、変更版を `akita` に分ける。両方式とも鍵作成は元の `cp_commit` を使う。Akita の CUDA 部分は [このリポジトリの準備処理](../../../cuda/qwen/Makefile)と [標準の作業証明を反映する既存の変換](../research/sampled-standard.py)を使う。検証側の Rust には過去の opening chain 用パッチを当てない。

## GPU 上での比較

パッケージにはモデルの重みを含めない。利用可能な一時ディスクとホスト RAM を事前に確認する。[公開 4 ビットモデルの手順](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/examples/maverick/README.md)では 245 GB のディスクと 330 GB のホスト RAM が目安となる。比較中は両方式の証明も保管するためディスクに余裕を持たせる。GPU 環境の一般ユーザーで専用ディレクトリに展開する。

```sh
umask 077
tar -xzf package.tar.gz
sha256sum -c --quiet SHA256SUMS
./compiler_sample
python3 compare.py small --batch 2 --step 1 --batches 1 --tag smoke
python3 maverick.py download fit
python3 compare.py model --batch 24 --step 6 --batches 5 --tag service
```

実モデルの準備では PyTorch、NumPy、`gguf==0.19.0` を使う。ダウンロード対象は [Unsloth の公開モデル](https://huggingface.co/unsloth/Llama-4-Maverick-17B-128E-Instruct-GGUF/tree/41032e5471dd6ea5b349062d978626215d6c5bba/UD-Q4_K_XL) の指定した 5 ファイルに固定し、各ファイルの SHA-256 を確認する。公開シードを使う。独自の重みや私的な入力を渡さないこと。

[較正の処理](calibration.sh)では [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1) の訓練部分を使う。トークナイザーは [NousResearch](https://huggingface.co/NousResearch/Llama-2-7b-hf/tree/8efe6c9b93655b934e27bd9981e3ec13e55aee9d) と [Unsloth](https://huggingface.co/unsloth/Llama-4-Maverick-17B-128E-Instruct/tree/86c5ecb6f2fbddf604c60120125fb202e09f2556) の各配布物から取得する。FlashProve の `--any-files` を使用し、128 組の抽出結果と 32 組の最終ファイルが元の SHA-256 と一致することを要求する。[モデルの比較](compare.py)は重みの和、量子化の設定、鍵、エントリー、コミットメント ID の 5 点を [公開値](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/examples/maverick/expected.txt)と比較する。

実モデルの先頭は元の `make_request.py` の例で、残る 23 件は検証用分割の連続する 1,024 トークンずつから作る。各入力は開始記号と 1,023 トークンで、答え合わせに使う次の 1 トークンを除く。各依頼について `r=1023, e=1024` の次トークンを検査する。後続バッチも同じ入力で別の証明を作る。モデル評価の標本数として重複分を数えない。

`-spool` と `-most-batches` を使い、初回の証明が出るまでの時間、以降のバッチ完了の間隔、起動と終了を含む壁時計時間を分ける。比較時には同じマシンで二方式を順に走らせる。重みを読む二回の走査は元のまま残る。Akita の呼び出しはバッチ単位で直列に行い、同時に複数バッチを開示する `-overlap` は使わない。ピーク GPU 使用量は NVML のデバイス全体の使用量、ホストはプロセス群の RSS を外部から標本化する。短いピークを逃す可能性がある。検証時間は検証器の同時起動数に依存する。

## 一件を切り出して手元で検証する

`compare.py` の完了後、GPU 側の同じ作業ディレクトリで `python3 bundle.py model/service 1 wikitext.tgz` を実行する。番号は初回バッチの依頼を 0 から数える。0 が公開例、1 が検証用文章の先頭である。`bundle.py` は検証用の公開情報とこの依頼だけを取り出す。作成済みのファイルは上書きしない。

検証機に転送するのは `wikitext.tgz` だけでよい。信頼する検証器は手元でビルドした `OUT` のものを使う。受け取った証明と独立に [公開されたモデル ID](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/examples/maverick/expected.txt) を指定する。手元では `bench/akita-opening-chain` で次を実行する。

```sh
ID=c7982f8a090b5e47c2f04e3b10bda65600d53322480cdd8f3ded328529271f46
CASE=$(mktemp -d)
tar -xzf wikitext.tgz -C "$CASE"
for side in native akita; do
    cp "$OUT/package/$side/cp_verify" "$CASE/$side/cp_verify"
done
bash omega/replay.sh "$CASE" "$ID"
```

各検証器は別々のコンテナで動く。ネットワークは無効で、検証に使うファイルはすべて読み取り専用。GPU、重み、証明鍵、別の依頼、もう一方の証明はマウントしない。検証器はモデル鍵、エントリー、依頼を調べる。`r=1023, e=1024` では `claim=next-token` と `policy=exact-match` が正しい組み合わせになる。両方が `YES` を返した後に、ホストで出力ファイルを比較する。

この実験の手元の検証用ファイルはリポジトリの `target/akita-omega/` に置く。Git には証明、鍵、実行ファイルの SHA-256 と検証結果を記録する。検証の再実行にはそのファイル一式が必要となる。
