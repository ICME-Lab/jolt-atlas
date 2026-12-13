# Akita を使う FlashProve の推論証明

この実験では [FlashProve のオンライン LIN](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/blocks/iop/lin.h) で、共通の重み縮約ベクトル \(\Omega\) を Akita でコミットし、バッチ全体で一度開示する。各依頼の検証者は公開のモデル ID、検証鍵、設定、入力、応答、自分の証明だけで、共有の検査と自分の検査を行う。モデルの秘密鍵、重みファイル、他の依頼、CUDA は独立検証に使わない。

- [数学的な条件](../../../specs/akita-omega.md)に、異なる標数での正確な内積と桁の検査を記載した。公開の重みと依頼に限定する。依頼間や重みの秘匿は保証しない。
- [変更箇所](flashprove.patch)は、同じ \(\Omega\) に対する共有の等式と各依頼の内積を新しい開示に結び付ける。整数推論、モデルの鍵作成、元の表へのコミットメント、LINK、区間証明と依頼ごとの他の PCS は FlashProve が担当する。この構成での時間比較から Akita 単独の PCS 性能の優劣は決められない。
- [橋渡しの処理](bridge.cpp)が [GPU](device.cu) で作った開示を各依頼の証明に入れる。[Rust 検証器](verify.rs)はビルド時の Akita のカタログから所定の設定を求め、通常の作業証明も検査する。実行時に証明者の設定ファイルは受け付けない。
- `native-bits` は元の検査に与えた目標。`overall-bits=unassessed` は複合プロトコル全体のビット安全性が未評価であることを示す。`YES` はそのモデル ID の整数推論について指定された位置で検査を通ったことを示す。浮動小数点の原モデルと全出力が同じかどうかは別の評価になる。
- FlashProve の本来の [運用上の前提](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/operators-duties.md)を参照する。この変更版は研究用で、FlashProve の形式証明の対象外である。

## 手元の Mac で試す

この作業環境では `bench/akita-opening-chain` から次のコマンドを実行できる。手元で用意した検証器と Docker の `ubuntu:24.04` を使う。Pod の起動や重みの取得は不要。別の環境では下記の[検証器だけをビルドする](#検証器だけをビルドする)手順で `OUT` を用意する。

```sh
OUT=../../target/akita-omega
bash omega/check-maverick.sh "$OUT" reply
bash omega/check-maverick.sh "$OUT" ja
bash omega/check-maverick.sh "$OUT"
bash omega/check-opening.sh "$OUT"
```

上から順に日本語の回答全体、配送先の次トークン、公開例の次トークン、公開例の Akita 開示だけを検査する。推論を検査する最初の 3 通りでは、検証器の終了コード、`YES`、モデル ID、トークン範囲、判定方針、鍵と依頼の全段階を確認する。回答のテキスト表示にはトークナイザーを別途使う。

```sh
uv run --no-project --with tokenizers==0.22.2 python omega/check-ja.py "$OUT/calib/second.json" decode \
    < results/omega/reply/answer.bin
```

## 日本語の実証例

[質問](../results/omega/reply/prompt.txt)では「図書館に本が12冊あります。7冊を貸し出し、その後3冊が返却されました。今、図書館には何冊ありますか。計算式と答えを日本語で一文で書いてください」と尋ねた。整数モデルが生成した[回答](../results/omega/reply/answer.bin)は「図書館には、12-7+3=8冊の本があります。」だった。61 トークンの入力に続く 17 トークンと終了記号 200008 を[一つの証明](../results/omega/reply/output.proof)に含めた。`claim=exact-match`、`r=60 e=78`、`tokens=61..78`、`y=no` がこの検査の範囲である。別の[1,024 トークンの配送先一覧](../results/omega/ja/prompt.txt) では伝票番号 306 の配送先を尋ね、モデルが出力した「東京」（76577）を[次トークンとして証明](../results/omega/ja/output.proof)した。

| 一件ずつ実行した結果 | 配送先の検索 | 図書館の回答 |
|---|---:|---:|
| 証明対象 | 次の 1 トークン | 終了記号を含む 18 トークン |
| 証明作成 | 124.41 秒 | 112.95 秒 |
| 検証 | 19.49 秒 | 23.53 秒 |
| 証明ファイル | 18,551,099 B | 18,542,671 B |
| 証明作成時のピーク GPU 使用量 | 67.27 GB | 67.27 GB |

[配送先](../results/omega/ja/metrics.json)と[図書館](../results/omega/reply/metrics.json)はそれぞれ新しく証明器を起動している。図書館の質問では証明より先に FlashProve の整数デコーダーで回答を生成した。全テンソルの照合を含む重みの読み込みに 1,412.01 秒、回答生成に 14.99 秒かかった。これらと起動・終了処理を含む単独コマンド全体で 1,586.48 秒。モデルの較正と鍵の準備は共通で、ここには含めていない。

[配送先の独立検証](../results/omega/ja/standalone.log)と[回答全体の独立検証](../results/omega/reply/standalone.log)は、両方とも手元の Mac で合格した。質問と回答から検査範囲と依頼を計算し直した。回答の[先頭の変更、終了記号の変更、先頭を除外した範囲への変更](../results/omega/reply/negative.json)はいずれも拒否された。さらに、正しい質問と回答を保ったまま証明内の [Akita 開示の最後の 1 ビット](../results/omega/reply/opening-check.json)だけを変更した場合も、Akita の開示と内積の検査が拒否した。

## Llama 4 Maverick の結果

### 追加比較で初めて使う 120 件

H100 80 GB HBM3 を 1 台使い、[公開の 4 ビット版 Maverick](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/examples/maverick/README.md)で実測した。WikiText-2 の [検証用分割](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1) から、初回比較と重ならない 120 入力を作った。入力 1,024 トークンの直後の 1 トークンを証明する。同じモデル鍵、同じ入力、24 件を 5 バッチ、`-in-step 6 -memory lean,tensor-rooms=8` とした。実行順は並列版、元の FlashProve、直列版。それぞれのプログラムを 1 回ずつ起動した。

| 指標 | FlashProve | Akita 並列版 | Akita 直列版 |
|---|---:|---:|---:|
| 独立検証の合格数 | 120 / 120 | 120 / 120 | 120 / 120 |
| 初回の 24 件が出るまで | 270.21 秒 | 264.88 秒 | 266.62 秒 |
| 以降の 24 件の平均間隔 | 172.48 秒 | 174.09 秒 | 180.90 秒 |
| 定常時の処理量（入力トークン / 秒） | 142.48 | 141.17 | 135.85 |
| 起動から終了まで | 975.72 秒 | 976.22 秒 | 1,005.86 秒 |
| GPU メモリのピーク | 73,382.81 MiB | 73,992.38 MiB | 73,210.81 MiB |
| ホスト RSS のピーク | 257.17 GB | 257.88 GB | 257.36 GB |
| 1 件の平均証明サイズ | 18,774,561 B | 18,549,185 B | 18,547,550 B |
| 1 件の平均検証時間（12 並列） | 21.83 秒 | 21.78 秒 | 21.39 秒 |

並列版の総時間は元の FlashProve に比べて 0.50 秒長く、定常時の処理量は 0.93% 低かった。GPU は 609.56 MiB（0.83%）、ホストは 0.708 GB（0.28%）増えた。証明は平均 1.20% 小さかった。同じ装置での直列版に比べると並列版の定常時の処理量は 3.91% 増えた。毎秒の値は証明した入力窓の合計トークン数で計算した。文章を生成する速さは表していない。

- [計測環境と集計](../results/omega/unseen/metrics.json)、[並列版の証明](../results/omega/unseen/akita.csv)、[直列版](../results/omega/unseen/serial.csv)、[元の FlashProve](../results/omega/unseen/native.csv) を参照。共通の [モデル鍵の準備](../results/omega/unseen/commit.log) は約 2,072 秒で、比較の時間には含めていない。全件でプロセスごとに検証鍵、エントリー、依頼を確認した。検証時間はプロセスの起動から終了まで。2 スレッドの検証器を 12 個同時に動かした。
- [120 件の出力](../results/omega/unseen/targets.csv) はすべて 3 方式で一致し、原文の次トークンとも一致したのは 73 件。初回比較と合わせると異なる文章は 143 件で、原文との一致は 87 件だった。推論の方式間の一致と、原文に対する正解率は区別する。[開示の改変、欠落、別の依頼の証明部分への差し替え](../results/omega/unseen/negative.json) はすべて Akita 関連の検査で拒否された。
- [先頭の入力の再検証](../results/omega/unseen/replay.log)では、Mac 上の別々のコンテナで 3 方式とも 7283 を採用した。直列版の検証器で並列版の証明を検査し、逆の組み合わせでも確認した。[検証に使ったファイル一覧](../results/omega/unseen/replay.sha256)を参照。
- [360 件のファイル時刻](../results/omega/unseen/proof-timestamps.csv) を再取得し、[FlashProve のバッチ分け](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/driver/measure_rate.py#L140-L161)で集計した。各 24 件のうち最も遅い `st_ctime_ns` を使って [定常時の処理量](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/driver/measure_rate.py#L99-L115) を求め、小数第 2 位まで切り捨てた。全 15 バッチで収集時の最大値、最小値と一致した。
- 直列版の第 3 バッチだけ、初回からの経過時間が外部の観測とファイル時刻で 2.994 秒ずれた。原因は未確定。表では外部観測を初回の時間にのみ使った。初回から最終回までの差は各方式で 1.6 ミリ秒未満だった。[時刻を取得する順序の試験](../results/omega/unseen/poll-check.log)に基づき、配布用の集計プログラムではファイルの出現を確認した直後に時刻を読み、メモリの計測にかかった最長時間も保存する。[計測した実行ファイル](../results/omega/unseen/executed.sha256)に変更はない。
- それぞれの定常区間は 4 本。起動順や共用マシンの負荷の影響は残る。ここで確認できたのはこの条件での時間とメモリの近さであり、すべての構成で同等の性能になることや統計的な同等性は未確認である。
- 手元の `target/akita-omega/measurements/unseen.tgz` に追加比較と日本語 2 件の回収データを置いた。SHA-256 は `951fe8446de6bf51ad7cf0ace55ecb31761a3c696b8446a69925bd1fc9f05097`。比較では全件の検証記録と各方式の先頭 1 件の証明を保存した。日本語 2 件の証明は両方とも保存した。

### 初回比較で同じ 24 件を 5 回処理した場合

初回比較（コミット `6719ac063`）では H100 80 GB HBM3 を 1 台使い、[公開の 4 ビット設定](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/examples/maverick/README.md)で FlashProve と Akita 版を順に実行した。両方とも同じモデル鍵、同じ 24 件を 5 バッチで使い、毎回新しい依頼として証明した。各依頼は入力 1,024 トークンの直後の 1 トークンを対象とする。元の推論と量子化は変えていない。

| 指標 | FlashProve | Akita 版 |
|---|---:|---:|
| 独立検証の合格数 | 120 / 120 | 120 / 120 |
| 初回の 24 件が出るまで | 263.61 秒 | 269.36 秒 |
| 以降の 24 件の平均間隔 | 173.64 秒 | 180.36 秒 |
| 定常時の処理量（入力トークン / 秒） | 141.53 | 136.25 |
| 起動から終了まで | 973.90 秒 | 1,007.03 秒 |
| GPU メモリのピーク | 73,716.44 MiB | 73,800.44 MiB |
| ホスト RSS のピーク | 257.17 GB | 257.36 GB |
| 1 件の平均証明サイズ | 18,775,238 B | 18,547,690 B |
| 1 件の平均検証時間（12 並列） | 22.26 秒 | 21.87 秒 |

[生成と検証の集計](../results/omega/model/metrics.json)と[計測環境](../results/omega/machine.json)を参照。定常時は同じマシンで Akita 版の処理量が 3.73% 低く、GPU は 84 MiB、ホストは約 193 MB 多く使った。両方式で共有した一度だけの [鍵生成](../results/omega/model/commit.log)は 2,059.37 秒、ピークは GPU 79.25 GB、ホスト 297.75 GB だった。

- [公開時刻による計算](../results/omega/model/releases.json)では、証明ファイルの変更時刻 `st_mtime_ns` でまとめた 24 件ごとに、最も遅い `st_ctime_ns` を取った。4 区間の平均で 24,576 を割り、[FlashProve の集計関数](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/driver/measure_rate.py#L99-L115)で小数第 2 位まで切り捨てた。1 バッチの出力は 24 トークン。`metrics.json` は外部から約 10 ms ごとにファイルの出現と GPU 使用量を、約 40 ms ごとにホスト使用量を調べた値を残している。
- 検証は 1 件ずつプロセスを立ち上げ、各 2 スレッドで鍵、エントリー、依頼を毎回検査した。プロセスの起動から終了までの平均が表の検証時間である。[元の 120 件](../results/omega/model/native.csv)と [Akita の 120 件](../results/omega/model/akita.csv)に個々の出力、証明サイズ、SHA-256、検証時間を記録した。
- 全 120 組で出力が一致した。異なる 24 入力のうち 1 件は公開例で、残りは [WikiText-2 の検証用分割](../results/omega/model/targets.csv)。両方とも次トークンが正解と一致したのは 23 件中 14 件。5 回の繰り返しで精度評価の標本数は増えない。浮動小数点モデルとの一致率や一般的な精度は測っていない。
- 先頭 2 件を手元に移し、[公開例](../results/omega/model/replay.log)でトークン 197、[検証用の文章](../results/omega/wikitext/replay.log)で 651 を独立に確認した。[2 件の比較](../results/omega/model/same-batch.json)では 94,199 B の追加部分のうち、72,791 B の Akita 開示を含む 82,583 B が共通だった。依頼固有の部分和、経路、22 回の内積検査のメッセージはそれぞれ異なった。共有した開示は各ファイルに入っている。
- 実モデルの[開示の欠落、1 バイトの変更、別の依頼の証明部分への差し替え](../results/omega/model/negative.json)はすべて Akita の検査で拒否された。Mac でも [回答、質問、同一バッチの認証経路だけを個別に交換した 3 通り](../results/omega/model/offline-checks.log)がすべて拒否された。小規模例では [10 通りの変更](../results/omega/small/negative.json)に加えて、[モデル ID、検査範囲と検証器の違い](../results/omega/small/statement-checks.log)も確認した。

初回比較でも各方式を 1 回ずつ実行した。[元の測定上の注意](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/limits-further.md#p1)にもある通り、実行順、共有ホストの負荷、作業証明のばらつきがある。実測した差のうちどれだけが PCS 自体に由来するかや、他の機材での同等性は未確定である。

### モデルと鍵の保存容量

追加比較で鍵作成が終わった後に、[同じ H100 上のファイルサイズ](../results/omega/unseen/storage.json)を集計した。公開重み 5 ファイルは 232.135 GB、証明鍵は 2.154 GB だった。元のモデル表をそのまま使うため、各方式のために別々の重みや符号表を保存する必要はない。公開設定と検証鍵は合計 6,471,604 B。検証者にはこのほかに手元の検証器、質問、回答と証明が要る。

このモデルで使う Akita の `setup/29` は 33,561,252 B で、証明者だけが使う。今回の実行ファイルの大きさも含めると、元の FlashProve に対し証明側で約 16.9 MB、検証側で約 23.5 MB 増えた。ビルド方法によってこの差は変わる。ライブラリ、較正用の中間ファイル、デコーダー、別のモデルサイズ用の設定、生成した証明は含めていない。

GPU で基数 4 の桁を展開すると `2^29 × 8 B = 4 GiB` になる。[GPU の実装](device.cu)は最初の折り畳みで同じ領域を `2^28` 個の 2 次拡大体要素に使い直す。既存の重み処理が解放した領域を借りるため、4 GiB がそのままプロセスのピークに上乗せされるとは限らない。上の表の GPU の数値にはこれらの一時領域がすでに含まれる。

## 検証器だけをビルドする

共通の前提は Docker、Rust 1.99.1 と x86_64-unknown-linux-gnu ターゲット、Clang、llvm-ar、依存クレートのローカルキャッシュ。

手元の `FLASH_PROVE_CHECKOUT` に [固定したコミット](https://github.com/anthropics/FlashProve/tree/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c) があれば、作業ツリーを変更せずに二つの検証器をビルドできる。下記は `bench/akita-opening-chain` から実行する。GPU、重み、較正データ、証明用のセットアップは使わない。ビルド用コンテナは通常のビルドと同じで、検証器だけの場合は `nvcc` を探索先から外す。検証は `ubuntu:24.04` の amd64 イメージ上で実行する。

```sh
OUT="$PWD/target/omega-verifier"
mkdir -p target
bash omega/build.sh "$FLASH_PROVE_CHECKOUT" "$OUT" verifier
bash omega/check-maverick.sh "$OUT"
```

[公開例の一件](../results/omega/maverick.tar.xz)には入力、応答、証明、公開の設定と鍵を収めた。実行ファイルや証明鍵は含まない。[検証スクリプト](check-maverick.sh)はアーカイブのハッシュのほかに、公開のモデル ID、鍵、エントリー、量子化設定、再構成した入力のハッシュと応答 197 のハッシュを固定している。確認した[実行結果](../results/omega/model/standalone.log)は終了状態 0、`YES`、`claim=next-token`、`protocol=akita-omega-v1`、`r=1023 e=1024 T=1024`、`y=yes policy=exact-match`。

手元で確認した [検証器のみのビルド](../results/omega/verifier-only.sha256) は [計測時のバイナリ](../results/omega/executed.sha256) と両方式ともバイト単位で一致した。ビルド環境が違うとハッシュが変わる可能性がある。検証には `OUT/package/akita/cp_verify` を用いる。元の `native/cp_verify` は [Akita 版の証明を受理しない](../results/omega/small/statement-checks.log)。

### 取り出した Akita 開示だけを検査する

同じ `OUT` で以下も実行できる。検証器のみのビルドでは最初に手元の Rust 用の `fixture` をビルドする。この検査に Docker や GPU は使わない。

```sh
bash omega/check-opening.sh "$OUT"
```

[開示の検査](check-opening.sh)は、公開例の証明からコミットメントと 72,791 B の開示を取り出す。[記録済みのコンテキスト、点と評価値](../results/omega/model/akita-statement.bin)を使い、[単体の Rust プログラム](../research/sampled-fixture.rs)で `batched_verify` を呼ぶ。[検査結果](../results/omega/model/pcs-only.log)では正しい組が通り、評価値、コンテキスト、コミットメント、開示の 1 バイト、開示の長さを個別に変えた 5 通りを拒否した。ここで点と値は固定したテスト入力である。推論との結び付きを検証するには上の `check-maverick.sh` を使う。

## 証明器もビルドする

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
python3 compare.py small --batch 2 --step 1 --batches 1 --workers 3 --tag smoke
python3 maverick.py download fit
python3 compare.py model --batch 24 --step 6 --batches 5 --workers 12 --tag service
```

実モデルの準備では PyTorch、NumPy、`gguf==0.19.0` を使う。ダウンロード対象は [Unsloth の公開モデル](https://huggingface.co/unsloth/Llama-4-Maverick-17B-128E-Instruct-GGUF/tree/41032e5471dd6ea5b349062d978626215d6c5bba/UD-Q4_K_XL) の指定した 5 ファイルに固定し、各ファイルの SHA-256 を確認する。公開シードを使う。独自の重みや私的な入力を渡さないこと。

[較正の処理](calibration.sh)では [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1) の訓練部分を使う。トークナイザーは [NousResearch](https://huggingface.co/NousResearch/Llama-2-7b-hf/tree/8efe6c9b93655b934e27bd9981e3ec13e55aee9d) と [Unsloth](https://huggingface.co/unsloth/Llama-4-Maverick-17B-128E-Instruct/tree/86c5ecb6f2fbddf604c60120125fb202e09f2556) の各配布物から取得する。FlashProve の `--any-files` を使用し、128 組の抽出結果と 32 組の最終ファイルが元の SHA-256 と一致することを要求する。[モデルの比較](compare.py)は重みの和、量子化の設定、鍵、エントリー、コミットメント ID の 5 点を [公開値](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/examples/maverick/expected.txt)と比較する。

実モデルの先頭は元の `make_request.py` の例で、残る 23 件は検証用分割の連続する 1,024 トークンずつから作る。各入力は開始記号と 1,023 トークンで、答え合わせに使う次の 1 トークンを除く。各依頼について `r=1023, e=1024` の次トークンを検査する。後続バッチも同じ入力で別の証明を作る。モデル評価の標本数として重複分を数えない。

`-spool` と `-most-batches` を使い、初回の証明が出るまでの時間、以降のバッチ完了の間隔、起動と終了を含む壁時計時間を分ける。比較時には同じマシンで二方式を順に走らせる。重みを読む二回の走査は元のまま残る。Akita の呼び出しはバッチ単位で直列に行い、同時に複数バッチを開示する `-overlap` は使わない。ピーク GPU 使用量は NVML のデバイス全体の使用量、ホストはプロセス群の RSS を外部から標本化する。短いピークを逃す可能性がある。検証時間は検証器の同時起動数に依存する。

## 別の 120 入力を使う比較

`--unseen` は上の実験で使わなかった WikiText-2 検証用分割の 1,024 トークン単位の区間を 23 番から 142 番まで順番に使う。各区間の最後の 1 トークンを除いた入力の先頭に開始記号を置く。5 バッチにまたがって入力を繰り返さず、同じ 120 件を各方式に渡す。各証明は独立に鍵から検査する。比較する前に `cp_commit` は一度しか行わない。

新しい Akita 版は [FlashProve が係数を作り終える位置](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/prover/prover/request_member.cuh#L191-L215)の後で、最大 4 件分の左ベクトルを並行して計算する。各依頼で [Tensor::add_to](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/blocks/iop/tensor.h#L320-L350) の作業領域を使い回す。GPU に渡す順序とチャレンジの生成順は従来通りである。`--unseen` を指定すると Akita 版を先に、元の FlashProve を次に計測する。追加比較の `--serial-control` に限り、直列処理版を最後に計測する。

`serial/` には コミット `6719ac063` の `akita/` と同じ構造で `cp_prove`、`cp_verify` と `setup/29/` を置く。古い実行ファイルの SHA-256 は [初回の一覧](../results/omega/executed.sha256) から確認できる。新しい版と FlashProve だけを比べる場合は `--serial-control` を外す。

```sh
python3 compare.py model --batch 24 --step 6 --batches 5 --workers 12 --tag service \
    --unseen --serial-control
```

## Akita 版だけで依頼を処理する

比較をせずに Akita 版だけで 24 件を処理するには、較正後の GPU 上で `python3 compare.py model --only akita --batch 24 --step 6 --batches 1 --tag akita-only` を実行する。`cp_commit` は同じ作業ディレクトリに `model/ID` があれば省く。`--tag` は新しいものにする。既にある証明の検証だけを繰り返すときは、元と同じ引数に `--verify-only` を足す。

パッケージを展開した GPU 環境で `model/isk` と重みを保持している間は、[単一バッチ用の処理](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/service.md#one-batch-without-a-spool-directory)で一件を独立に処理できる。[prove-one.sh](prove-one.sh) は入力、出力、鍵、公開シードを絶対パスで渡す。第 1 引数にリトルエンディアンの unsigned 32 ビットの ID を 1,024 個格納したファイル、第 2 引数に未作成の出力ディレクトリを指定する。非公開の内容には使用しないこと。計測表の対象は `-spool` での処理である。

```sh
bash prove-one.sh ja.tokens one
```

`ja.tokens` は日本語の[架空の配送先一覧](../results/omega/ja/prompt.txt)と「伝票番号 306 の配送先はどこですか」という質問の入力。自分で用意した `tokens.bin` にも同じコマンドを使える。出力は `one/out/query.y` と `one/out/query.proof` で、検証者は自分の `one/in/query.req`、公開の設定と検証鍵、別に入手したモデル ID を使う。以下は同じ Linux 環境で検証だけを行う例。公開の `config` と `ivk` を移せば検証は別の機械でもよい。

```sh
akita/cp_verify model/config model/ivk one/in/query.req one/out/query.y one/out/query.proof \
    -id c7982f8a090b5e47c2f04e3b10bda65600d53322480cdd8f3ded328529271f46 \
    -next-token -j 2
```

日本語のテキストから同じ 1,024 個のトークンが得られるかは、手元の `bench/akita-opening-chain` で以下のコマンドを使って確認する。`second.json` は較正時に固定した Llama 4 のトークナイザー。末尾に整数を指定すると、そのトークンをデコードする。

```sh
uv run --no-project --with tokenizers==0.22.2 python omega/check-ja.py "$OUT/calib/second.json"
```

## 短い質問に対する回答全体を証明する

単一の次トークンに加えて、質問から回答を生成し、その回答の先頭から終了記号までを証明できる。入力と回答は公開である。[FlashProve の整数モデル](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/integrations/vllm/integer_model/README.md#python-api)と [whole_reply](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/integrations/spool.py#L142-L169) を使う。元の整数モデルの greedy 選択で生成する。確率的なサンプリングは行わない。

### 質問を作る

手元の `bench/akita-opening-chain` で、較正用に取得した `second.json` を使う。質問は標準入力から受け取り、末尾の改行を 1 個取り除いてから、この例で使うチャット用の開始記号、話者、区切りを付ける。出力は 1 トークンあたり 4 バイトのリトルエンディアン。例の質問ではパッケージ内の `question.tokens` と一致する。別の文章を使う場合も、検証者がこのトークン列を保管しておく。

```sh
uv run --no-project --with tokenizers==0.22.2 python omega/check-ja.py "$OUT/calib/second.json" encode \
    < results/omega/reply/prompt.txt > question.tokens
cmp question.tokens results/omega/reply/prompt.bin
```

### GPU で生成と証明を行う

パッケージを展開した Linux の作業ディレクトリで実行する。上の GPU 比較と同じ依存関係が要る。新規の環境では `python3 maverick.py download fit` の後に `python3 compare.py model --only commit --tag prepare` を 1 回実行すると、比較を行わずに鍵を作り公開値と照合できる。すでにその環境で `model/ID` と対応する鍵を用意した場合は不要。出力先 `answer` は新しいディレクトリ名にする。

```sh
bash prove-one.sh question.tokens answer reply
```

[decode.py](decode.py) は [公式のローダー](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/integrations/vllm/integer_model/OPERATING.md#the-files-of-a-model) で公開重みの全テンソルを `wsums.txt` と照合する。このコマンドでは 1 件ごとにデコーダーを読み込む。生成後にプロセスを終了してから、同じ公開モデルの Akita 証明を作る。`answer/generation.json` には読み込み時間、生成時間、トークン数、終了記号を記録する。証明の生成は `answer/prove.log`、その場での検証は `answer/verify.log` を参照する。

生成の上限は `min(96, 1024 − 質問のトークン数)` とした。[公開設定の終了記号](https://huggingface.co/unsloth/Llama-4-Maverick-17B-128E-Instruct/blob/86c5ecb6f2fbddf604c60120125fb202e09f2556/generation_config.json) 200001、200007、200008 のいずれかが出たら、それを回答に含めて打ち切る。`end` が `null` なら長さの上限で止まった範囲のみを証明する。上限とチャット書式はこの実験での選択である。

### 回答と証明だけを手元に戻す

手元の検証者は GPU から `answer/reply.bin` と `answer/out/query.proof` を受け取る。以下ではそれぞれ `reply.bin` と `query.proof` とする。`OUT` は手元で用意した検証器のディレクトリ。`question.tokens` は最初に手元で作成したものを指定する。`second.json` は表示用に使う。

```sh
bash omega/check-maverick.sh "$OUT" reply question.tokens reply.bin query.proof &&
uv run --no-project --with tokenizers==0.22.2 python omega/check-ja.py "$OUT/calib/second.json" decode < reply.bin
```

検証器は [FlashProve の範囲指定](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/verifying.md#the-request-and-the-token-file) に従って依頼を再構成する。質問が `P` トークン、回答が `R` トークンなら、`r=P−1`、`e=P+R−1`。質問と回答の後ろは 0 で埋める。`e<1024` なので、別ファイルの `y` は検証側で 0 を指定する。`YES` に加えて `claim=exact-match`、`tokens=P..e`、`y=no`、`policy=exact-match`、モデル ID と全 3 段の受理を確かめる。`y=no` は検査対象の全トークンが依頼内にあることを示す。回答の内容が事実として正しいかどうかはこの検査の対象外である。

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

この実験の手元の検証用ファイルはリポジトリの `target/akita-omega/` に置いた。`model/` が公開例、`wikitext/` が検証用文章の先頭、`unseen/` が追加比較の先頭、`small/` が小規模な合成例。各ディレクトリを上の `CASE` に指定できる。小規模例のモデル ID は [small/metrics.json](../results/omega/small/metrics.json) の `comparison.ident`。手元の GPU 用ファイルは、[並列版](../results/omega/unseen/package.sha256) が `parallel.tar.gz`、[初回の直列版](../results/omega/package.sha256) が `package.tar.gz`。日本語の質問と回答全体を扱うコマンドは並列版に含まれる。上の展開手順のファイル名を `parallel.tar.gz` に読み替える。
