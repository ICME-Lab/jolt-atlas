# World BitZのCPU参照版

World BitZのリビジョン `266d87fa36328be31482acafd64a14dde6c862d4` に [PoWパッチ](opening-no-pow.patch) と [列集計パッチ](column-transcript.patch) を適用する。列集計値は補助ストリームに書き、列順で計算したBLAKE3ダイジェストを乱数生成に使う。CPUとCUDAは `bitz/v2` のトランスクリプトを使う。 [変更メモ](../world-bitz-opening-reference.md)

`common/opening-no-pow` を有効にすると、列集計後、GKR、後段sumcheck、ring switchのPoW難易度が0になる。World版の `grind(0)` は証明とトランスクリプトに何も追加しない。`pcs/ligerito-fold-pow-only` は128ビットプロファイルの一意復号・検査点数・折りたたみ用PoWを使い、検査位置抽選用の実効難易度を0にする。Flockが要求する呼び出し順と0難易度のトランスクリプト処理を維持する。 [後半のPoWパッチ](ligerito-fold-pow-only.patch)

CUDAで計測する構成は、両機能を有効にした128ビットプロファイル。128ビットは元のWorldプロファイル名であり、PoW変更後の証明全体の安全性を表す値ではない。

## 実行

    ./world-bitz-cpu/verify.sh

`verify.sh` は固定リビジョンを `world-bitz-cpu/.upstream` に取得してパッチを適用し、リポジトリ指定のRustツールチェーンでテストする。CPU参照テストは、World版の参考形状で密な入力をコミットし、両PCSプロファイルで証明をバイト列に書き出し、読み直した証明をFlockまで含めて検証する。列集計後のnonceが省かれることと、異なる評価主張が拒否されることも確認する。

CPUテストでは、コミットからLigeritoまでWorld版の検証器で開封の成立を確認する。Goldilocksの3次拡大体からの変換はこの作業の範囲外。
