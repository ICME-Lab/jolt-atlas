# Shout・LogUp-GKRとPCSの相性

上司向け報告の下書き用メモ。2026年12月3日。

## JoltがShoutを採用した背景

- Shoutは、読み出しごとに選んだ表の位置を疎なone-hot多項式で表す。原論文は、表より読み出し件数が十分多い条件で、Shout（分割数 d=2）の主要な体の乗算を1件あたり約11回、LogUp-GKRを約21回と見積もっている。これは楕円曲線ベースのPCSを想定した演算数の比較。JoltのShout実装ではBN254上のDoryを採用した。 [Shout原論文 Figure 2・§2.1・§12](https://opencryptology.org/2025/105/versions/20261114T035622Z.pdf#page=14)
- DoryやHyraxは、コミット時にゼロの項を飛ばし、one-hotなら `1` に対応する曲線点を足せる。openingの体演算にも疎性を活かせる。Doryでは多項式全体のサイズに応じたペアリングなどの費用が残る。 [Shout原論文 §2.1・§12.1.2](https://opencryptology.org/2025/105/versions/20261114T035622Z.pdf#page=89)
- Akitaもone-hotの疎性を直接活かせる。Ajtaiコミットメントでは、ゼロの係数に対応する項を飛ばして非ゼロ位置の寄与を足す。Akita原論文の最新版では、Joltの証明生成がDory版比で **2.2〜4.2倍高速**。これは計測対象プログラムでのJolt全体の結果。 [Akita原論文](https://eprint.iacr.org/2026/1983) · [Akita Bookのone-hot処理](https://layerzero-labs.github.io/akita/how/optimizations.html)

## ハッシュベースでの選び方

- **SableはLogUp-GKRとBaseFoldを採用。** LogUp-GKRは、読み出し側と表側の分数和を比較する。表側で追加コミットするのは行ごとの回数列で、Sableは共通の 2²⁶ 行の表を使い、複数チャンクの表側検査を一つのGKRにまとめる。通常の密な符号化では、one-hotのゼロも符号化対象に入る。こうしたPCSで同じ表を大量に読む場合、回数列を使うLogUp-GKRには構成上の利点がある。これは設計からの推論で、Sable上でShoutと比較したCUDA実測は確認できていない。 [Sable §7.2–7.5](https://arxiv.org/html/2611.14083v2#S7.SS2)
- **AnthropicのFlashProveは回数列を使う積木方式。** LogUp-GKRと同じ出現回数の一致を利用するが、公開実装は回数をビットでコミットし、分数和の木に相当する箇所を積の木で処理する。Sableの分数和ベースのLogUp-GKRとは方式が異なる。 [FlashProveの出典と実装差分](https://github.com/anthropics/FlashProve/blob/main/PUBLISHED-WORKS.md#L203)
- **BitZではone-hotを1要素1ビットで扱える。** Atlasの方式では、1,024択なら1読み出しあたり1,024ビットを符号化する。ビット詰めの際は `1` の位置だけを書けるが、符号化のサイズにはゼロの位置も含まれる。Shoutを使う場合もフィールド要素を並べるより小さくできる一方、回数列を使うLogUp-GKRとの速度の順位は、表の大きさ・読み出し件数・開示のコスト次第。 [BitZ原論文](https://eprint.iacr.org/2026/2141) · [AtlasのBitZ設計メモ](jolt-atlas/specs/bitz-commitment.md#non-goals)
- **ハッシュ向けのShoutも提案済み。** Georg Wiese（Powdr Labs）の **Shout via LogUp\*** は、one-hot全体を直接コミットせず、各読み出しのアドレスをコミットする。開示時に、乱数で重み付けした読み出しをアドレスごとに集計し、その集計が正しいことをGKRで証明する。名称のLogUp\*は、Sableが使う通常のLogUp-GKRと区別する。 [Twist and Shout via LogUp\* §4–5](https://powdr.org/papers/twist_shout_logup_star.pdf#page=4)

## GPUでの適用性

- **小さい基礎体は、GPUでの剰余演算を組みやすい。** 31ビット素体なら要素が32ビットに収まり、2要素の積も64ビットに収まる。119〜128ビット素体では、積と剰余を複数ワードに分けて計算する。SableはハッシュベースPCSと31ビットのKoalaBearを組み合わせ、主要なsumcheckとGKRのチャレンジには4次拡大体を使う。PCSの方式、基礎体の幅、チャレンジ空間の大きさは別の設計変数。 [Sable §9.2–9.3](https://arxiv.org/html/2611.14083v2#S9.SS2)
- **拡大体を選ぶことと、Tensor Coreで処理することは別。** 拡大体の演算は小さい基礎体上の複数の演算に分解できる。TensorZKPはさらに、有限体演算を専用の表現に直し、対象となるsumcheckの計算を行列積として組み直す。Sable自体は生成したCUDAカーネルを使い、初期ラウンドでは可能な範囲で基礎体のまま計算を進める。 [TensorZKP原論文](https://eprint.iacr.org/2026/1250) · [Sable §9.2](https://arxiv.org/html/2611.14083v2#S9.SS2)
- **PoWの要否はチャレンジ空間と安全性の目標で決まる。** Joltの128ビットAkita構成は、sumcheckの次数などによる健全性の損失を補うため、該当する乱数を引く前にPoWを入れる。Sableは通常のsumcheckラウンドにPoWを挟まず、lookup用乱数の前に11ビット、PCSの問い合わせ位置を引く前に30ビットのPoWを入れる。Sable論文の全体の健全性評価とJoltの128ビット目標は同じ条件ではない。 [JoltBookのFiat–Shamir解説](https://jolt.a16zcrypto.com/how/fiat-shamir.html) · [Sable §7.6・§8.3](https://arxiv.org/html/2611.14083v2#S7.SS6)
- **GPUの論点は、乱数が確定するまで次のラウンドを開始できないこと。** ラウンド途中のPoWはその待ち時間にハッシュ探索を加える。探索自体はGPUで並列化できる。CPUに探索やトランスクリプトを置く実装では、さらにGPUからの転送と同期が発生する。Sableは通常ラウンドのトランスクリプトをGPUに常駐させ、論文では1ラウンドのトランスクリプト処理を25.9 µsから8.8 µsに短縮した。 [Sable §9.4](https://arxiv.org/html/2611.14083v2#S9.SS4)
- **Akitaではopening内部の折り畳み全体が対象。** 各段でコミットされたブロックを折り畳み、桁分解した新しいwitnessを作る。sumcheckで桁の範囲、環上の関係、元の評価主張との整合性を確認し、次段のopeningに渡す。初回の疎なAjtaiコミットを速くしても、後続のsumcheck、環演算、再コミット、トランスクリプトの費用が残る。AtlasのMetal版の16トークン計測では、証明生成879.5秒中859.8秒が3,158件のlookup openingだった。この計測はopening全体の時間で、sumcheck単体の寄与やCUDAでの速度は示さない。 [Akita Bookの折り畳み](https://layerzero-labs.github.io/akita/how/recursion.html) · [AtlasのMetal計測](jolt-atlas/akita-gpu-prover/BENCHMARKS.md#full-qwen3-06b-model-and-akita-openings-after-batching-the-final-v-projection)

### 128ビット級sumcheckのGPU実装

- **素体のCUDA実装はzkDuel。** 128ビット幅の実験は127ビット素数 2¹²⁷−1 を使用。H100の公開CSVを同じ25制約で突き合わせると、32ビット素体に対するCUDA所要時間の中央値は、2²⁰要素で1.53倍、2²⁴要素で2.96倍。論文の主計測は事前に決めたチャレンジを使い、各ラウンドでCPUへの同期コピーが入る。SHA3による乱数生成を含む別モードもあるが、AkitaのトランスクリプトとPoWをGPUに常駐させた測定とは条件が異なる。zkDuelのMontgomery乗算は最上位の桁上がりを省くため法に上限があり、2¹²⁸に近いAkitaの法をそのまま設定することはできない。 [zkDuel §2–5](https://arxiv.org/html/2610.37710v1) · [公開計測CSV](https://github.com/snarang181/zk-duel/blob/master/experiments/h100/sweep_fixed/zk_32_128.csv) · [法の制約](https://github.com/snarang181/zk-duel/blob/master/src/zkduel/fields.py)
- **手元のMetal診断でもAkitaの法は動作。** 事前に乱数を用意した2²⁰要素の二次sumcheckで、1回にまとめて投入した場合、Akitaの128ビット素体は約1.55 ms、KoalaBearの4次拡大体は約2.04 msだった。単一の式とカーネル実装の所要時間で、トランスクリプトとPoWは含まない。小さい基礎体の拡大体が常に速いとは置けない。 [Metal診断のCSV](jolt-atlas/bench/runs/gpu-sumcheck-probe-2026-12-03.csv) · [診断コード](jolt-atlas/bench/gpu_sumcheck_probe.py)
- **二元拡大体にも別の実績がある。** NVIDIAはGF(2¹²⁸)のsumcheckで、CUDA 13.3の桁上がりなし乗算によりB200で従来のGPU実装比最大約13倍と報告。Requant Networkは同じ二元拡大体でトランスクリプトをGPUに置く試作も公開している。この乗算の高速化はAkitaの素体の剰余乗算には適用できないが、トランスクリプトのGPU常駐に小さい基礎体が必須ではないことを示す実装例。 [NVIDIAの計測](https://developer.nvidia.com/blog/?p=119649) · [Requant Networkの試作](https://github.com/requant-network/gpu-zk-research)

### AkitaのsumcheckからラウンドごとのPoWを外す二案

- **GPU高速化のため、まず頻繁なsumcheckラウンドのPoWを外すことを検討する。** PoWの探索が終わるまで次の乱数が確定せず、次のラウンドに進めない。現行の拡大体で健全性の低下を受け入れるか、拡大次数を上げて乱数空間を広げ、演算コストを負担するかの二案。高速化の判断は、CUDAでopening全体を計測して行う。
- **比較例はSable 1.0。** KoalaBearの4次拡大体を使い、通常のsumcheckラウンドはPoWなしで約119.7ビット。lookupとPCSの検査にはPoWを残し、証明全体の健全性誤差の上界の主項を、攻撃者のハッシュ試行回数を $Q$ として $Q\cdot 2^{-103.4}$ と評価している。 [Sable 1.0 §8.3](https://arxiv.org/html/2611.14083v2#S8.SS3)
- **案1｜64ビット素体＋現行の2次拡大体を維持し、健全性の基準を緩める。** 乱数空間は約128ビット。PoWを外すと、ラウンド単体の誤差上限は次数3で約$2^{-126.4}$、次数5で約$2^{-125.7}$。これは乱数抽選1回あたりの値で、証明全体のセキュリティビット数を出すには、攻撃者のハッシュ試行予算と折り畳み全体を含めた再評価が必要。 [AkitaのPoW仕様](https://layerzero-labs.github.io/akita/how/transcript.html#protected-challenge-queries) · [sumcheckの次数](https://layerzero-labs.github.io/akita/how/proving/sumcheck-stages.html)
- **案2｜64ビット素体＋4次拡大体にして、ラウンドごとの健全性の基準を維持する。** 約256ビットの乱数空間があれば、現行のsumcheckで使う次数に対してPoWなしでハッシュ1回あたり2⁻¹²⁸以下の基準を満たせる。拡大体の演算やラウンドメッセージは重くなる。4次拡大体は既存のAjtaiの環に埋め込めるが、64ビット素体との組み合わせは公開プリセットにないため、構成の実装・検証とCUDA計測が必要。3次拡大体は今の環に埋め込めない。 [Akitaの拡大体の埋め込み](https://layerzero-labs.github.io/akita/foundations/rings-and-fields.html#embedding-the-challenge-field-in-the-ring) · [公開構成](https://layerzero-labs.github.io/akita/usage/configuration.html)
- **比較の対象はsumcheck内のPoW。** Ajtaiの環上の折り畳み用のPoWは別の健全性条件で決まる。CUDA上で比べるのは、ラウンドごとのnonce探索を省く効果と、4次拡大体による演算・データ量の増加を含めたopening全体の時間。FlashProveは、64ビットのGoldilocks＋3次拡大体でsumcheckのPoWを省き、符号語の検査位置を引く箇所にPoWを残す実例。 [Akitaの折り畳み用PoW](https://layerzero-labs.github.io/akita/foundations/pcs-and-binding.html#the-fold-proof-of-work) · [FlashProveの体](https://github.com/anthropics/FlashProve/blob/main/blocks/field/field.h#L6-L8) · [FlashProveの標準設定](https://github.com/anthropics/FlashProve/blob/main/examples/full-size/config/policy.txt#L1-L12)

### AkitaのPoWの頻度とGPUでの並列化

- **環の折り畳み用PoW**は、元のブロックをまとめる疎な重みの一組を引く前に、折り畳み1段につき1回入る。折り畳んだ応答の係数やノルムが許容範囲を外れて重みを引き直すと、その段のPoWもやり直す。sumcheckの乱数空間を拡大しても、疎な重みの候補集合は広がらない。 [Akitaの折り畳み用PoW](https://layerzero-labs.github.io/akita/foundations/pcs-and-binding.html#the-fold-proof-of-work)
- **Atlasの20変数・1多項式のopeningでの具体例。** 環の折り畳み用は終端を含む **7回、2〜6ビット**で、折り畳み応答の引き直しがなければ逐次探索の期待ハッシュ数は合計 **172回**。sumcheck用は **360回、2〜3ビット**で合計 **2,280回**。環の等式を体の等式に移す評価点の抽選用は別に **6回、7〜10ビット**で合計 **2,560回**。これらは実プランから求めた期待値で、GPUの実行時間や折り畳み応答の引き直しは含まない。 [実プランCSV](jolt-atlas/akita-gpu-prover/measurements/native-grinding-plans.csv) · [計測ノート](jolt-atlas/akita-gpu-prover/BENCHMARKS.md#actual-native-pcs-work-distribution)
- **GPUで並列化できるのは、1回のPoWに対するnonce候補の探索。** 2〜3ビットなら逐次探索で平均4〜8候補なので、毎ラウンド起動する場合は起動・同期の費用が目立ちやすい。7〜10ビットなら1回に平均128〜1,024候補あり、GPU並列化の利点が出る可能性がある。複数のPoWはそれぞれ直前のトランスクリプトに依存するため、先にまとめて探索することはできない。評価点用PoWを切り出したCUDA実測は未確認。 [Akitaのトランスクリプト順序](https://layerzero-labs.github.io/akita/how/transcript.html#root-and-fold-replay) · [Atlasの逐次探索とGPU探索の比較](jolt-atlas/akita-gpu-prover/BENCHMARKS.md#actual-native-pcs-work-distribution)

### BitZのPoWを見直した初期案

- **World版BitZの128ビット構成を土台にして、GKR内の三次sumcheckと、その直後の二次sumcheckだけPoWを外す。** ここは公式100ビット設定と同じ挙動にする。内部の体は $\mathrm{GF}(2^{128})$ のまま。PoWなしの誤受理確率の上界は三次で $3/2^{128}$（約126.4ビット）、二次で $2/2^{128}$（127ビット）なので、各ラウンド126ビットの目標を満たす。列の折り畳みや評価主張をまとめる乱数には別のPoWがある。 [World BitZのPoW設定](https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/common/src/security.rs#L20-L46)
- **Ligeritoは128ビット設定の一意復号・検査点数・PoWを使う。** パディング後が $2^{22}$ ビットの例では、各段の検査点数は311・192・161。折り畳みのPoWは各段10・9・7ビットで、検査位置を引く前のPoWは各段4ビット。各箇所のnonce候補はCUDAで並列探索できる。次の折り畳みの探索は、直前のnonceでトランスクリプトを更新し、その乱数で折り畳んだ後に始まる。 [公式128ビット設定とテスト値](https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/pcs/src/profiles.rs#L151-L185) · [nonceを吸収する順序](https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/pcs/src/challenger.rs#L165-L175)
- **126ビットは、この初期案で比較に使ったラウンド単位の値。** その後の検討では固定の要件を置かず、各PoWを外すと誤差の上界がどこまで変わるかを比較した。

### AtlasとSableの推論sumcheckの最大次数

- **Atlasの `model-specific-proving` は、標準のモデルローダーでQ14なら最大7次、Q15なら最大8次。** 最大になるのはSoftmaxのlookupアドレス検証。Q14の18ビットアドレスは3ビットずつ6チャンク、Q15の20ビットアドレスは7チャンクに分ける。各チャンクを表す多項式を掛け、評価点の重みを掛けるので、次数はチャンク数＋1。Q15のアドレス幅は実装のテーブル生成式で確認した。通常の演算制約ではゲート付きMLPが最大5次。 [アドレス分割と次数](jolt-atlas/model-specific-proving/src/protocols/lookup.rs) · [Softmaxのテーブル生成とQ14のテスト](jolt-atlas/crates/atlas-trace/src/semantics/softmax.rs) · [ゲート付きMLP](jolt-atlas/model-specific-proving/src/ops/mlp.rs)
- **Atlasの `main` の汎用ONNXパスには9次のShoutがある。** 32ビットのアドレスを4ビットずつ8チャンクに分け、評価点の重みを掛ける。 [アドレスのビット幅とチャンク幅](https://github.com/ICME-Lab/jolt-atlas/blob/637cad537f332be0bc9d1171a99163a3ce949b82/common/src/consts/general.rs#L1-L2) · [Shoutの次数](https://github.com/ICME-Lab/jolt-atlas/blob/637cad537f332be0bc9d1171a99163a3ce949b82/crates/atlas-sumcheck/src/ra_virtual/mod.rs#L67-L93)
- **Sable 1.0の健全性評価は最大19次を使う。** アドレスを1ビットずつ照合する経路では、18ビットなら1次の因子18個と評価点の重み1個で19次になる。また、LogUpの葉の検証と制約の検証を一つのsumcheckにまとめると次数が上がる。論文はドメインの式について8〜10次を挙げる。公開資料から、どの計測のどのラウンドが実際に19次に達したかは未確認。 [Sableのアドレス検証](https://github.com/moonmath-ai/Sable/blob/v1.0.0/zk/llm.py#L956-L980) · [ドメインの式](https://arxiv.org/html/2611.14083v2#S7.SS2) · [健全性評価](https://arxiv.org/html/2611.14083v2#S8.SS3)
- **PoWなしの健全性比較。** AtlasのQ14の最大7次を、Akitaの64ビット素体＋2次拡大体で回すと、ラウンド単位で $128-\log_2 7\approx125.19$ ビット。Q15の8次なら約125.00ビット。SableのKoalaBear＋4次拡大体で19次を見込む場合は約119.7ビット。 [Akitaの誤差式](https://layerzero-labs.github.io/akita/how/transcript.html#protected-challenge-queries) · [Sableの健全性評価](https://arxiv.org/html/2611.14083v2#S8.SS3)
- **Atlasの汎用ONNXパスの9次を、Akitaの64ビット素体＋2次拡大体で回す場合。** PoWなしのラウンド単位の健全性は $128-\log_2 9\approx124.83$ ビットで、Q14の7次より約0.36ビット低い。厳密に125ビット以上なら1ビット、126ビット以上なら2ビットのPoWが必要。 [Akitaの誤差式](https://layerzero-labs.github.io/akita/how/transcript.html#protected-challenge-queries)

## CUDA版BitZの設計と、Goldilocksのopening（2026年12月4日）

### 今回のCUDA実装の範囲

- CUDA版の入力は、コミット済みのビット列、World版の素体上の線形主張 `LinearClaim`、既存のPCS設定とトランスクリプト状態。ランダムな密な入力で、列集計、積の木のGKR、後段のsumcheck、ring switchからFlockへ渡す直前までを扱う。World版の開封手順を使い、この範囲のPoWだけを証明者・検証者の両方で外す。コミットの生成、Flockの内部処理、Goldilocksの3次拡大体からの変換と接続は別の作業とする。 [World版の開封入口](https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/prover/src/prove.rs#L53-L83)
- GKRは葉から根へ積を作り、根から葉へ各段のsumcheckを進める。木の下段ほど値が多い。元のビットを16バイトの体要素へ一括展開すると、容量とGPUメモリの読み書きが増える。World版には、上段を保持し、下段は圧縮ビットと小さな表から値を求め、sumcheckで縮めてから配列として書き出す先例がある。CUDAでは、どの段とラウンドで展開するかが検討点。 [World版のGKR](https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/gkr/src/lib.rs#L29-L102)
- GF(2¹²⁸) のCUDA sumcheckにはNVIDIAとRequantの公開例がある。BitZと同じ積の木を作り、全段のGKR証明をCUDAで生成する公開実装は確認できなかった。ring switchの部分評価には、圧縮ビットの各桁に対応する重みをXORで集計するFlockのCUDA例がある。 [NVIDIAのsumcheck](https://developer.nvidia.com/blog/?p=119649#zero-knowledge-sum-check-acceleration) · [Requant](https://github.com/requant-network/gpu-zk-research) · [Flockの部分評価](https://github.com/succinctlabs/flock/blob/d5050a6baaccec3270c0609dd74c9f8d75dd5f24/cuda-ghash/prove_ffi.cu#L258-L312)
- 既存の検証器と互換にするには、同じ設定と証明メッセージからSpongefishの標準SHAKE128が引く乱数を一致させる。公開メッセージを吸収した状態と乱数読み出しの状態を分け、GPU上の状態をLigeritoへ引き継ぐ。カーネルの分け方やメモリ配置はGPU側で選べる。各ラウンドの待ち時間と、最初の列集計を吸収する時間は計測候補。
- 以前のPoWの比較案では、Ligeritoの一意復号と128ビットプロファイルの検査点数を使い、符号語の折り畳み用PoWを残す構成を検討した。列集計後の乱数、GKR内、GKR後のsumcheck、ring switch、Ligeritoの検査位置抽選前のPoWを外す案で、World版の最大 $2^{28}$ 列における列集計後の乱数の単独の誤差項は約123.19ビットと概算した。証明全体の評価とCUDA実測は未実施。今回の前半の移植では、コミット時のPCS設定をそのまま引き継ぐ。 [World版のPoW設定](https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/common/src/security.rs) · [Ligeritoの設定](https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/pcs/src/profiles.rs)

### CUDAで維持する計算量の削減

各段の証明メッセージ、検証式、World版が省いている処理の根拠は [World BitZ opening前半の実装資料](world-bitz-opening-reference.md) にまとめた。

World版の各段で省いている乗算、配列の展開、ハッシュや読み書きを、CUDAの設計でも省く。CPU版の実装順は固定せず、同じ結果をGPUに向いた配置・集計で求める。計算量が増える案は、どの処理が増え、どの費用が減るかを同じ入力で比較する。証明形式や乱数の順序に変更が必要なら、実装前に相談する。

- **列集計。** パックしたビットから同じ整数和を作り、列順に1回だけ証明バッファへ書く。SHAKE128はそのバッファを吸収する。検証者が集計値から導ける列の累乗を追加で送ることや、GPU側で消費しない中間値を作ることを避ける。 [World版の列集計](https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/prover/src/fold.rs#L20-L71)
- **GKR下段の初回ラウンド。** 葉とその一つ上では、World版と同様にLUTとキーが同じ項の等式重みを先にXORしてから、キーごとに乗算する。圧縮表から値を読み出すだけでは、この削減を引き継げない。書き直したMetal版では、合計 $2^{20}$ ビットの場合、この二つのラウンドで各位置に4回ずつ、合計約157万回の体の積を求めるコードになっていた。これはコード上の回数で、外側の重みやラウンド終端の乗算は含まない。CUDAではこの二ラウンドを独立に計測し、表を作る費用とCUDA上で同じキーを集計する費用も含める。 [World版のパターン別集計](https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/gkr/src/lib.rs#L509-L617)
- **GKRの残りのラウンド。** 内側の等式重みで部分和を作ってから外側の重みを掛ける。ビット表を処理の入口で全面展開せず、World版と同じくLUTで扱う下段は最初の乱数で折りたたんだ値から保持する。体の積のXOR集計は剰余還元前に行い、まとめて還元する。 [等式重みの分割](https://eprint.iacr.org/2025/1117) · [World版の下段](https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/gkr/src/lib.rs#L477-L506)
- **後段sumcheckとring switch。** 後段の第1ラウンドは、偶数位置のビットと隣接ビットのXORから係数を求める。行と列に分かれた重みを使って、値と重みの全面展開を避ける。Ring switchではパックした128ビットから128個の部分評価を集計し、World版のビット表を使った重み付けをGPU向けに実装する。 [World版の第1ラウンド](https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/post_gkr/src/lib.rs#L208-L236) · [Flockのring switch](https://github.com/succinctlabs/flock/blob/879072249e52b8b9054bf0c6a034cec20f8f6fc7/crates/flock-core/src/pcs/ring_switch.rs#L1468)

CUDAでの確認では、証明がWorld版の検証器で通ることと、同じ入力・同じ範囲でCPUに対して実行時間が短いことをそれぞれ測る。区間ごとの体の積の回数、読み書き量、カーネル起動数も比較する。特にGKR下段の初回ラウンドは、全体の時間に隠れないよう個別に計測する。

### Goldilocks素体と3次拡大体の接続（別作業）

- **確認したい主張は、コミット済みのテンソル $T$ を、推論のsumcheckが指定した点 $r$ で評価すると $y$ になること。** テンソルの値は64ビットのGoldilocks素体。推論のsumcheckは乱数空間を広げるために3次拡大体を使うので、$r$ の各座標と $y$ は拡大体の要素になる。
- **BitZ論文の基本的なビット配置。** 値を1個ずつビット分解し、各値のビットを連続して並べる。64ビット幅で128行を選んだ例では、1列に2要素が入り、GKRの木1本は葉128個を持つ。行数は可変で、256行なら1列に4要素入る。packingは128ビット単位。128行は説明と計算に使った例。 [BitZ論文 §2.1](https://opencryptology.org/2026/2141/versions/20261128T184948Z.pdf#page=12) · [World版の形状設定](https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/common/src/shape.rs#L3-L63)
- **Goldilocks素体上のopeningは実行確認済み。** World公式のリビジョン `266d87f` で、公式テストの主張の体を素数 $p=2^{64}-2^{32}+1$ の `Fq<p>` に置き換えて実行した。10件すべて通過し、正しいopeningは受理され、評価値や証明の改変は拒否された。公式CLIは現行の128行の設定で121ビットの素数をトランスクリプトから引く。Goldilocks専用の公式設定や公式ベンチマークは確認できなかった。 [公式の汎用型](https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/field/src/fq.rs#L19-L43) · [実行した公式テストの原本](https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/tests/tests/prove.rs) · [CLIの素数抽選](https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/tooling/cli/src/end_to_end.rs#L401-L413)
- **採用方針は論文の拡大体向けの変換。** 論文は一般の有限拡大体を扱う。証明者はまず整数係数の多項式として評価結果を提示する。検証者は次数と係数の範囲を確認し、元の拡大体で評価すると $y$ に戻ることを確かめる。その後で素数 $q$ と代入点を引き、行と列の係数および主張値を同じ $\mathbb F_q$ に写す。変換した1本の主張を、同じコミットメントに対するBitZのopeningで検証する。 [BitZ論文 §5 Step 3–4](https://opencryptology.org/2026/2141/versions/20261128T184948Z.pdf#page=50) · [Construction 4.4 Round 1](https://opencryptology.org/2026/2141/versions/20261128T184948Z.pdf#page=37)
- **接続の流れは、推論のsumcheck → 論文の変換 → World BitZのopening。** 変換は独立した処理として実装できる。証明者と検証者は、変換後の $\mathbb F_q$ 上の `LinearClaim`、元のコミットメント、変換までを吸収したトランスクリプト状態をそのままWorld BitZへ渡す。テンソルの再コミットは不要で、変換後のopeningは1回。変換側の証明メッセージ形式と接続検証は、この別作業で扱う。
- **この方法はGoldilocksの3次拡大体にも適用できる。** 128行なら、121ビットの素数 $q$ は $\text{行数}\cdot q<2^{128}-1$ を満たす。実際の素数の範囲は、射影の健全性誤差を付録Aの式で評価して決める。今回の方針は、変換1ラウンドと素体上のopening1回。以前出した3回・6回は成分別に処理する案で、採用する方式から外した。World版の公開入口は素体の主張を受け取り、ArkLibには変換の一部のLean形式化がある。Goldilocksの3次拡大体からの一連のopeningは実装・実行とも未着手。 [公式の入力条件](https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/common/src/claim.rs#L20-L33) · [付録Aの誤差評価](https://opencryptology.org/2026/2141/versions/20261128T184948Z.pdf#page=81) · [ArkLibの形式化](https://github.com/Verified-zkEVM/ArkLib/pull/1440)
