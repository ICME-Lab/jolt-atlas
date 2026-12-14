---
id: O0002
from: [I0143]
---

# 公開中間値の可逆圧縮後も本体の千倍を超す転送が残った

Qwen3-0.6B の Q10、WikiText-2 検証用の先頭の窓、P=1,024、R=1。登録を共有した1依頼で、証明本体は197,389バイト、公開中間値は357,039,208バイトだった。うち O と down は合わせて117,514,892バイトだった。

Blosc 1.11.4、Zstandard 1.5.6 レベル1、8 MiB ごとのフレームで可逆圧縮を4通り試した。最小は符号移動とビットの並べ替えを行った285,202,924バイトで、復元後の独立検証は通った。圧縮で検証者が再計算する演算は変わらない。この結果は符号化の下限を与えない。

[方式別のサイズと照合値](../../bench/akita-opening-chain/results/attention/traffic.csv)、[層ごとの内訳](../../bench/akita-opening-chain/results/attention/public.csv)、[測定条件](../intents/I0143-traffic.md)。
