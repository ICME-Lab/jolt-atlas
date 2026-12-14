---
id: I0042
from: [I0020, I0034, I0038, I0041]
---

# 3整数の詰め方と素体をどう両立するか

[Alg.small_unique](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/lean/Alg/Range.lean#L150) に窓幅の半分 t = 2^17、基数 2^20 を代入すると、Akitaの64 bit素体では一意性の条件を満たす。32 bit素体では (−99, 4096, 0) の整数表現が法そのものになる。どちらも実際の推論でその組が生じるかまでは示さない。

素体を小さくするなら、演算別に導ける範囲に合わせて詰め方を変え、変換後も各読み手の式、範囲保証、Akitaの開示を結び付けられるか。
