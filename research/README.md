# Akita 研究環境

[記述規則](AGENTS.md)に従い、研究の着想は [intents/](intents/) に、Lean で証明した定理は [Akita/](Akita/) に置く。[研究の起点](intents/I001-goal.md)から、Akita、推論、両者の統合、全体評価の問いに分ける。本文の「検討案」は[以前の24案](../bench/akita-opening-chain/akita-ideas.md)と追加の9案を指す。番号は Intent ID とは独立しており、採用の決定は含まない。

## 使い始める

このディレクトリを作業場所にする。Lean 4.29.1 と Mathlib の版は FlashProve に合わせた。FlashProve 本体は読み込まない。Mac で Elan が PATH にない場合は先に `source "$HOME/.elan/env"` を実行する。

```sh
lake build
```

新しい環境では [Elan](https://github.com/leanprover/elan) を用意し、初回ビルドの前に `lake exe cache get` で Mathlib のビルド済みファイルを取得する。依存関係は `lake-manifest.json` に固定してある。

## ファイルを扱う

- Intent は Markdown を直接編集する。研究上のつながりは `from` を検索してたどる。専用のコマンドやデータベースは使わない。
- Fact はテーマ別に `Akita/<テーマ>.lean` に書き、必要なモジュールを各ファイルで import する。`lake build` は [Akita.lean](Akita.lean) から未参照のサブモジュールも検査する。まとめて `import Akita` から参照したいモジュールは Akita.lean に追加する。
- ビルドでは警告もエラーにする。Fact の登録時はさらに `#print axioms` で間接依存を確認する。この確認は手動で行う。

Mathlib の読込みと公理の表示は、ファイルを作らずに試せる。

```sh
printf 'import Mathlib\n#print axioms Nat.add_comm\n' | lake env lean --stdin
```
