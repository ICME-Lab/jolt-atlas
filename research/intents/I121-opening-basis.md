---
id: I121
from: [I001, I077, I103, I104, I111, I112, I114, I115, I120]
---

# LLM の3ビット桁を残したまま Akita 内の分解だけを変えるとどうなるか

[標準の fp64 設定](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/crates/akita-config/src/proof_optimized.rs)で許される開示用の桁幅は3〜6ビット。[従来の探索](I111-columns.md)の上限3は実験時の値。重みが符号付き12ビット、依頼の各桁が符号付き3ビットという今回の入力の契約とは別に動かせる。

[公式の範囲検査](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/book/src/how/proving/sumcheck-stages.md)には代償がある。2ᵇ 個の値を許す桁に対し x(x+1) は反転対称なので根は 2ᵇ⁻¹ 個にできる。b=3 で4根、b=4,5,6 で8,16,32根。最大4根ずつの積に分けると1,2,4,8組である。長い符号を短くしたとき、範囲の積の木と追加の Fold がどこまで増えるかが問題になる。

[商を省く評価法](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/book/src/how/proving/ring-relation-checking.md#costs-and-current-schedule-choices)も既知である。固定版の計画では根とその次の段は係数パッキングに加えて商を残す。この制限が数学上必要とは仮定しない。ここでは公式の検査で受理された計画を使い、同一の重み登録が維持できる範囲を調べる。桁数と根の次の証人、後続段、証明の大きさ、GPU 上で使っていた配列をそのまま使えるかは別に見る。
