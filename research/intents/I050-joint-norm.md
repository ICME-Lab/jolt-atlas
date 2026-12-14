---
id: I050
from: [I014, I037, I040, I044, I045, I048]
---

# 複数応答が同時に短くなる確率をどう下から押さえるか

[Akita の非終端 Fold](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/book/src/how/proving/akita-fold.md)では一つの nonce を複数のグループが共有する。応答ごとの成功率を知っても全てが同時に通るとは限らない。対応するブロックで乱数を共有する場合は特に依存がある。

[演算子ノルムで棄却しない抽選](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/book/src/how/transcript.md#decoding-one-challenge)では、位置を条件にしても符号のビットは一様になる。入力桁が抽選前に固定され、同じ応答の異なるブロックには別の乱数を割り当てる。各係数を独立な符号の重み付き和として評価し、全係数で一つでも上限に達する確率を押さえられるか。抽出で必要な最悪時の短さと、正直な証明者の再試行回数は区別する。
