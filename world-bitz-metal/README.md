# World BitZ openingのMetal計測

World BitZの列集計、GKR、後段sumcheck、ring switchをMetalで実行する。プログラムはこの区間にCPUへ途中結果を読み戻さない。SHAKE128とBLAKE3もMetal上で実行する。World版の100・128ビットPCSプロファイルを使い、前半のPoWだけを外す。Goldilocksの3次拡大体からの変換は別作業。

テストではWorld版で入力をコミットする。Metalは前半の証明とring switchの出力を生成し、区間の最後でCPU版Flockへ渡す。Flockが完成させた証明をWorld版の形式で直列化し、読み直してWorld版の検証器に渡す。検証器に渡す証明には、MetalとCPU Flockの受け渡しに使う内部の記録を含めない。列集計値を範囲外に改変した証明が拒否されることも確認する。

## 実行

    ./world-bitz-metal/verify.sh
    BITZ_METAL_LOG_BITS=20,22 BITZ_METAL_REPEAT=3 ./world-bitz-metal/verify.sh
    BITZ_METAL_LOG_BITS=20 BITZ_METAL_LOG_ROWS=7 BITZ_METAL_REPEAT=3 ./world-bitz-metal/verify.sh

macOSとXcodeのMetalツールが必要。スクリプトは固定リビジョンのWorld BitZを `.upstream` に取得し、同じPoW変更とFlockへの接続を適用する。既定ではWorld版の4,096行 × 256列で両プロファイルを検証する。環境変数 `BITZ_METAL_PROFILE` に `100` または `128` を指定すると対象を絞れる。

## M3 Proでの計測

World版の128ビットプロファイルで各3回の中央値。GPUの時間は各コマンドバッファの実行時間。全体時間は前半のGPU投入から完了までで、コミットと後続のCPU Flockを除く。メモリ量は計測用に確保したMetalバッファの合計。

- **4,096行 × 256列**。全体67.6 ms、80.9 MiB。GKR内のsumcheckが27.5 ms、開始時のSHAKE128吸収が19.1 ms、後段sumcheckが9.8 ms。列集計の加算は0.38 ms。
- **16,384行 × 256列**。全体183.0 ms、323.2 MiB。開始時のSHAKE128吸収が73.0 ms、GKR内のsumcheckが59.6 ms、後段sumcheckが31.6 ms。列集計の加算は1.44 ms。
- **128行 × 8,192列**。全体131.8 ms、81.0 MiB。列集計結果の吸収と乱数抽選が54.8 ms、開始時のSHAKE128吸収が37.4 ms、GKR内のsumcheckが21.4 ms。列集計の加算は0.02 ms。

同じビット総数でも、列を増やすと列集計結果を吸収するSHAKE128が重くなる。今回のMetal版はSHAKE128を1スレッドで実行し、GKRの木と後段sumcheckの値を体要素の配列へ展開する。上の時間とメモリ量はこの実装での計測値。CUDAでの配分と、大規模入力のピークメモリは未計測。
