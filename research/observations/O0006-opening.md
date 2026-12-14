---
id: O0006
from: [I0142]
---

# 同じH100の小型モデルで重みの縮約をGPUに移しても開示が支配的だった

FlashProve の公開合成 MoE、64位置、16入力と49予測、2種類の依頼を各8回。H100 80GB HBM3 1台で原版は2件をまとめ、Akita 版は依頼ごとに1証明ずつ作った。Akita 版では公式の整数推論と固定重みへの射影を CUDA、和検査と開示をホストで計算した。最初の2件の完了から最後の2件の完了までで比べた。

- [原版](../../bench/akita-opening-chain/results/roomy/h100/native-releases.json)は毎秒97.94入力位置、[Akita 版](../../bench/akita-opening-chain/results/roomy/h100/cuda-releases.json)は26.79。完了した予測はそれぞれ毎秒74.98個、20.51個だった。
- [生成の内部計時](../../bench/akita-opening-chain/results/roomy/h100/cuda.log)で重み縮約の中央値は0.775ミリ秒。Akita 開示区間は中央値2.205秒、16件の合計31.636秒だった。推論や重み縮約だけを改善しても、この開示が残る。
- 1件当たりの通信の平均は [原版](../../bench/akita-opening-chain/results/roomy/h100/native-checked.json)が4,155,605.5バイト、[Akita 版](../../bench/akita-opening-chain/results/roomy/h100/cuda-checked.json)が8,472,291バイト。後者には8,393,188バイトの公開中間値を含む。依頼と最終ID、事前登録は除外した。

[測定の範囲と再現方法](../../bench/akita-opening-chain/research/roomy/README.md)。常駐モデルの規模、バッチ処理、実行環境、秘匿の扱いが異なる。これは小型の同一計算に対する二つの実装の結果。Akita 自体の速度差や長い文脈での比率は分からない。
