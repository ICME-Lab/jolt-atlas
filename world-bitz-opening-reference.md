# World BitZ opening前半の実装資料

対象は [World BitZ のリビジョン 266d87fa](https://github.com/worldfnd/BitZ/tree/266d87fa36328be31482acafd64a14dde6c862d4) の通常の素体上の線形主張を開く経路。コードに存在する処理と、その計算量を減らすためにコードが使っている手法を記す。PoWはこのリビジョンの挙動を記す。CUDAで省く範囲は末尾に記す。列集計の乱数生成を変更した実装は第9節に記す。

## 1. 入力とトランスクリプト

- **開く主張。** コミット済みのビット表を $f_{i,j}$、公開の行重み・列重みを $u_i,v_j$、目標値を $\mu$ とする。入口の `LinearClaim<F>` は素体 $\mathbb F_q$ 上で $\sum_{i,j}u_i v_j f_{i,j}=\mu$ を主張する。重みは行と列の二つのベクトルで受け取る。後続のGKR、後段sumcheck、ring switchは別の体である $K=\mathrm{GF}(2^{128})$ を使う。法多項式は $X^{128}+X^7+X^2+X+1$。下位ビットから $X^0,X^1,\ldots$ の係数を持つ。 [線形主張の型と入力検査][claim] · [開封の入口][prove] · [二進体の表現][binary-field]
- **形状とpacking。** $R=2^t$ 行、$C=2^s$ 列、全体は $N=2^{t+s}$ ビット。パックした証人ではビット $f_{i,j}$ の位置は $jR+i$。行の下位7ビットが128ビット語の中の位置を表す。1列は $R/128$ 語。形状の検査は $t\ge7$、$20\le t+s\le35$ を確認し、`BitZParams` はさらに128列以上を要求する。World版の参考ベンチマークでは $t=\lceil3(t+s)/5\rceil$ を使う。これは参考形状の選び方。 [形状][shape] · [パック済みのビット表][table] · [パラメータ検査][params]
- **法と生成元。** 開封の入口では法 $q$ が確定している。`BitZParams` は $Rq<2^{128}-1$ と、生成元 $g$ が位数 $2^{128}-1$ を持つことを検査する。動的に素数を選ぶ入口では `prime_bits` が形状から幅を導出して100ビット未満を拒否する。固定素体の `BitZParams::new` と、動的な素数幅の導出は別の処理。 [形状からの素数幅][prime] · [生成元の検査][params]
- **開封を始める状態。** コミット時に `bitz/pcs/commit/v1`、ルート、PCS設定の順で吸収する。100ビットのPCSプロファイルでは、コミット時にパック済み多項式の領域外評価（OOD）の点を引き、証明者が評価値を送る。128ビットプロファイルにはこの初期評価がない。開封の開始時に証明者と検証者はともに **ルート → `BitZParams` → PCS設定 → `LinearClaim`** を追加で吸収する。元の線形主張は行重みの長さと全要素、列重みの長さと全要素、目標値の順で吸収される。 [コミットとの境界][commit] · [OOD][ood] · [開封開始時の吸収][prove] · [線形主張のエンコード][claim]
- **証明メッセージと乱数。** トランスクリプトはSpongefish 0.7.4の標準実装（SHAKE128ベース）。初期化はプロトコルID `bitz/v1`、セッション、インスタンスの順。公開情報は吸収だけを行い、証明者のメッセージは吸収して証明のメッセージ列にも書く。Flockの証明を収める補助データ（hint）は別の列に書き、SHAKEに吸収しない。検証は両方の列を最後まで消費する。 [初期化][transcript-domain] · [World版のトランスクリプト][transcript] · [依存関係の固定][cargo]

- **CPUの体演算。** World版は `aarch64` で `aes` ターゲット機能が有効なビルドで、64×64ビットのキャリーレス乗算命令 `PMULL` を使う。Apple Silicon向けの標準ビルドはこの経路を選ぶ。それ以外の条件では移植可能な実装を使う。CPUとの性能比較には、ビルドが報告する `KERNEL`（`neon` または `portable`）を記録する。 [体演算の選択][field-kernel] · [PMULLを使う乗算][pmull]

## 2. 列集計

- **証明者。** 行重みを $0,\ldots,q-1$ の整数代表元 $\gamma_i$ に持ち上げ、各列の整数和 $\eta_j=\sum_i\gamma_i f_{i,j}$ を計算する。証明には $\eta_j$ だけを列順に書く。証明者・検証者は両方とも $g^{\gamma_i}$ と $g^{\eta_j}$ を求める。PoWの位置を通過した後で $s$ 個の乱数 $\zeta$ を引き、列の出力 $g^{\eta_j}$ の多重線形拡張を $\zeta$ で評価した $e_0$ を得る。 [証明者の列集計][send-fold] · [共通の列集計と $e_0$ の算出][fold]
- **検証者。** 各 $\eta_j$ が $R(q-1)$ 以下であることと、$\sum_j v_j(\eta_j\bmod q)=\mu$ を確認してから乱数を引く。生成元の位数と範囲検査を合わせることで、許された範囲の異なる整数指数が同じ $g^\eta$ に写ることを防ぐ。 [検証者の列集計][receive-fold] · [範囲の根拠][params]
- **World版の削減。** パック済みの列を128ビット語で読み、立っているビットだけを走査する。行の整数への持ち上げは一度だけで、累乗にも同じ代表元を使う。累乗は固定底の窓表を共有し、指数ごとに平方の列を計算し直す費用を除く。窓幅8の場合は、128ビット指数を最大16回の体乗算で処理する。累乗の結果や列数は証明メッセージに追加しない。 [パック済み列の走査][fold] · [固定底の窓表][pow] · [列集計の記録順][send-fold]

## 3. 積の木とGKR

### 何を証明するか

各列 $j$ に対し、葉 $i$ は $f_{i,j}=0$ なら $1$、$f_{i,j}=1$ なら $g^{\gamma_i}$。列の積は $g^{\eta_j}$ になる。GKRは、検証者が列集計から得た出力層の評価 $(\zeta,e_0)$ を、積の木の各段のsumcheckで葉の評価に落とす。実装では積の木を葉から根へ作り、証明を根から葉へ進める。GKRで用いる配列の添字は、下位 $s$ ビットが列で、残りが木の中の位置になる。 [積の木の配置][lut-layout] · [GKR検証][gkr-verify]

- **各ラウンドで送るもの。** 左右の子の多重線形拡張を $L,R$ とし、親の点を $z$ とする。証明する和は $\sum_x \operatorname{eq}(z,x)L(x)R(x)$。そのラウンドの未確定座標について、証明者は左右の積を集計した二次多項式の、選ばれたブール点での値と最高次係数の2値を送る。すでに固定した座標に対応する等式重みも掛ける。ブール点は $z_i=0$ なら1、それ以外なら0。検証者は実行中の主張から残るブール点での値を復元し、乱数で新しい評価を計算する。各層では添字の上位座標から固定する。 [ラウンドの証明][gkr-round] · [ラウンドの検証][gkr-verify]
- **各層の終端。** 証明者は固定後の左右の評価を送る。検証者はその積に等式重みを掛けた値が直前の主張と一致することを確認してから、もう1個の乱数で左右を補間する。これが次の層への評価主張になる。最後は葉の評価から定数1を引き、$(g^{\gamma_i}-1)\operatorname{eq}(\alpha_{\mathrm{row}},i)$ と $\operatorname{eq}(\alpha_{\mathrm{col}},j)$ を行・列の重みにして、元のビット表との内積に帰着する。 [層の終端][gkr-verify] · [ビット表への帰着][reduce]

### World版がすでに省いている計算

- **下3層を体要素の配列にしない。** 葉を層0として、層0〜2はパックしたビットと4ビットの参照表を使う。層2の1ノードに属する4つの葉を1つの4ビット値にまとめ、同じノード位置の値を列順で連続させる。この配置は、元のパック済み入力をビットのまま別バッファへ転置して作る。転置先だけで入力と同じ $N/8$ バイトを確保する。転置は両軸に収まる幅の正方ブロック単位で行う。16通りの積の表は列間で共有する。表は以前に作った積を倍増させ、空集合と1要素の積を代入することで、1表を11乗算で作る。層3以降は体要素として保持する。下3層では**最初の乱数で折りたたんだ後**に左右の子を配列へ書き出し、3層で同じ作業領域を使い回す。 [参照表の配置][lut-layout] · [パックしたままのブロック転置][bit-transpose] · [11乗算の表生成][build-tree] · [下段の作業領域][gkr-entry]
- **葉とその一つ上の第1ラウンドは、同じパターンの重みを先に集める。** 葉では、4ビットのキーが同じ位置の等式重みを16個の箱にXORで集め、集約した重みと表の値を掛ける。葉の一つ上では、左右の4通りの積に対応する16個ずつの箱を使う。層2では組み合わせるキーが多いため、World版はこのラウンドをノードごとに計算する。**下段を圧縮しても、葉と層1で各要素の積を個別に求めれば、この削減は失われる。** [下3層の分岐][lut-round] · [パターン別の集計式][buckets]
- **等式重みの計算と適用を分ける。** 各段で低位と高位の二つの等式重み表を作る。表を延長する際は、前の値 $e$ に対する $ze$ を一度計算し、対になる値を $e-ze$ で得る。前段からの作業領域を使い回し、各座標の積を各添字でゼロから作らない。係数集計は内側の等式重みで部分和を作り、外側の等式重みを部分和に掛ける。体の積は可能な範囲で256ビットのままXORして、集約箇所で剰余還元する。最終ラウンドの空の等式積には乗算しない。 [等式表の生成][eq-tables] · [部分和と還元][gkr-sums]

- **折りたたみは配列内で行う。** 各ラウンドでは左・右の配列それぞれの前半に折りたたみ結果を上書きする。係数の集計で使った差分は書き出さず、乱数が決まってから再計算する。上段の体要素の配列は、各層の証明が済んだ時点で解放する。 [層の所有権と解放][gkr-entry] · [前半への上書きと差分の再計算][gkr-bind]

## 4. GKR後の二次sumcheck

- **公開の重みを吸収する。** World版は `bitz/pcs/bit-inner-product/v3`、ルート、PCS設定、行重みの長さ、列重みの長さ、全重みのBLAKE3ダイジェスト、目標値、`bitz/pcs/inner-product-sumcheck/v2` の順で吸収する。BLAKE3は鍵導出モードで、コンテキストは `bitz/pcs/bit-inner-product-weights/v1`。入力は行の重み、列の重みの順の正規エンコード。ここでは大きな重み配列をそのままSHAKE128に渡す処理を省いている。 [ラベルとダイジェストのコンテキスト][opening-labels] · [重みの結び付け][bind-product] · [sumcheckの呼び出し][pcs-open]
- **第1ラウンドはパック済みビットから直接求める。** 証明者はまず、立っているビットの重みから主張値を確かめる。第1ラウンドの定数係数 $a_0$ は偶数位置の立ったビットの重みを加算する。最高次係数 $a_2$ は隣接するビットが異なる箇所だけ、その2位置の重みの和を加算する。いずれも128ビット語内で行重みを集計し、その後で列重みを掛ける。ビットごとの体要素への展開と、第1ラウンドのビットに対する一般の体乗算を避ける。 [第1ラウンドの式と実装][post-first]
- **第1乱数の後は、World版では配列を展開する。** 値側はビット2個の組を $0,1,\rho_0,1+\rho_0$ のいずれかへ写す。重み側は、最下位の行変数を固定してから列重みとのテンソル積を作る。それぞれ元のビット数の半分の長さで、以降は隣り合う体要素を折りたたむ。さらに展開を省くGPU設計を提案する場合は、ここから先の変更として扱う。 [折りたたんだ重み][post-first] · [4通りの値からの展開][post-bind]
- **第2ラウンド以降と終端。** 各ラウンドで送る値は $(a_0,a_2)$ の2つ。検証者は現在の和から残る係数を復元する。World版は256ビットの積をXORで集計し、係数を書く段階で還元する。変数は下位から固定する。最後に証明者はビット表の評価 $f(\rho)$ を送り、検証者は公開重みの評価と掛け合わせてsumcheckが到達した値と比較する。これで元のコミットメントに対する1点のMLE開封主張 $(\rho,f(\rho))$ ができる。 [二次sumcheckの係数と検査][post-sum] · [低位座標からの折りたたみ][post-fold]

## 5. Ring switchとFlockへの受け渡し

- **128個の部分評価を送る。** `bitz/pcs/mle-opening/v1`、ルート、PCS設定、点の座標数、各座標、評価値の順で吸収する。その後、点 $\rho$ を下位7座標と残りに分ける。後者でパック済み128ビット語の位置に重みを付け、各ビット位置について部分評価を1つ求める。`bitz/pcs/mle-claims/v1` を吸収してから、128個の部分評価を証明に書いて吸収する。検証者は128個の部分評価を下位7座標の重みで足して、元の $f(\rho)$ に戻ることを確認する。 [Ring switchの検査][ring] · [公開主張とメッセージ順][pcs-ring]
- **パック済みの体上の1本へまとめる。** 部分評価を吸収し、PoWの位置を通過した後、`bitz/pcs/ring-switch-challenges/v1` を吸収してから7個の乱数を引く。128個の部分評価を体要素のビット基底で転置し、それに乱数から作った重みを掛けてパック後の目標値を作る。同じ重みから、パック済み証人に掛ける配列を作る。初期OOD主張を持つPCS設定では、7個の乱数の後に `bitz/pcs/ood-batching/v1` を吸収して別の係数を引き、OODの重みと評価も合算する。証明者はOODの等式重みを高位と低位に分け、両方の重みから既存の配列へ直接加算する。OOD用の全長の配列は確保しない。 [転置とバッチ化][ring] · [順序][pcs-ring] · [OOD用のラベルと加算][ood-basis]
- **Worldが呼ぶFlockにも集計の削減がある。** 部分評価の関数名は `fold_1b_rows_naive` だが、サポートする形状では **16語ずつビット転置し、4語ごとの部分集合和を共有する経路**を選ぶ。全形状のパック済み語数は16の倍数なので、この経路を比較対象に含める。パック後の重みを作る側では、バイト位置ごとに256通りを表に持つ。証人の各語に対応する等式重みを16バイトに分け、16回の表引きとXORでパック後の重みを1つ求める。検証者は完全な重み配列を保持せず、Flockが問い合わせた点で必要な値を求める。 [部分評価の実際の分岐][flock-fold] · [バイトごとの表][flock-basis] · [検証者側の簡潔な評価][ring]
- **受け渡し。** 残るのはパック済みの証人、追加した重み配列と目標値、コミット時のコード語とMerkle木、続きのトランスクリプト。World版は固定リビジョンのFlockに渡し、帰ってきたLigerito証明をhint列に書く。検証者がこの開封まで通し、証明の両方の列を消費して初めてコミットメントとの照合が完了する。 [Flockへの引数][flock-handoff] · [hint列への格納][hints] · [開封の最終検査][verify]

## 6. PoWの位置とCUDAで照合する境界

- **元のWorld版の前半にあるPoW。** 列和を送った後、GKRの各sumcheckラウンド、後段sumcheckの各ラウンド、ring switchの部分評価を送った後。列集計には $s$、GKRには3、後段sumcheckには2、ring switchには7または8を `grinding_bits` に渡す。難易度0は証明者・検証者とも何も書かず読み込まず、トランスクリプトを変えない。Ligerito内部のスケジュールはPCS側で別に決まる。 [列のPoW][send-fold] · [GKR][gkr-round] · [後段][post-sum] · [ring switch][pcs-ring] · [難易度の式と0の場合][security] · [証明側の0の挙動][no-pow-prover] · [検証側の0の挙動][no-pow-verifier]
- **バイト数で検査できる例。** $R=4096$、$C=256$、列和を16バイトで表す `FqDefault` の場合、前半のPoWを外したメッセージ列は、列和4,096バイト、GKRの162ラウンドと12層の終端で5,568バイト、後段sumcheckの20ラウンドと評価値で656バイト、ring switchで2,048バイトの合計12,368バイト。公開情報の吸収、コミット時の処理、Flockへ渡した後のメッセージはこの計算の範囲外。これは実装の記録数からの算出。 [列和][send-fold] · [GKRの記録数][gkr-verify] · [後段sumcheckの記録][post-sum] · [ring switchの記録][pcs-ring]
- **CUDA実装の扱い。** 列集計からring switchまで、上記の証明メッセージ、検査、乱数を引く位置を維持する。差分はこの区間のPoW省略。合否は同じPoW変更を入れたWorld版の検証器で判定する。性能比較では、固定底の窓表、GKRのビット転置・下段のパターン別集計・配列内の折りたたみ・等式表の漸化式、後段のパック済み第1ラウンド、ring switchの部分集合和とOODの直接加算を照合する。CPUの体演算の実装も記録する。CPUのコード構成やカーネル境界は実装上の選択として扱う。

## 7. CPU向けGKRの最適化経緯

2026年12月7日時点のWorld BitZでは、GKRが使う `GF(2^128)` の専用命令による高速化と、その性能計測はARM向けが先行している。比較に使った `266d87fa` では、Apple Siliconは `PMULL` を使い、x86-64はシフトとXORで乗算する `portable` を使う。 [体演算の選択][field-kernel]

- **7月28日から8月6日。** 汎用の二進体演算が先に入り、同日にARMの `PMULL` 実装が追加された。汎用版は、専用命令が使えない環境での実行と、SIMD版の出力を照合する基準の両方を担う。8月6日にマージされた初期PRは、x86のキャリーレス乗算を初期実装から意図的に外したことと、x86の実行検証をUbuntu CIで行う予定だったことを記録している。 [汎用版の追加][portable-intro] · [ARM版の追加][pmull-intro] · [初期PR #1][field-pr]
- **9月以降。** GKRの性能トラッカーはM3 Proを計測機に使い、sumcheckで複数の `PMULL` の計算を重ねる変更も記録している。9月24日にWorld自身のGKR向けにx86の `PCLMUL` 対応がIssue #118として登録された。12月7日時点でIssueは未解決。マージに至っていない理由は公開記録から確認できていない。 [GKR性能トラッカー #52][gkr-perf] · [x86対応Issue #118][x86-field-issue]
- **既存のx86実装。** FlockとBitZ-PoCにはすでにx86の `PCLMUL` 実装がある。WorldのGKRはWorld自身の体演算を呼ぶため、Flockのx86実装が使われる範囲はFlock側に限られる。Issue #118はBitZ-PoCをWorld向けの実装の参考に挙げている。 [Flockのx86実装][flock-x86] · [BitZ-PoCのx86実装][poc-x86] · [x86対応Issue #118][x86-field-issue]
- **計測結果の読み方。** 今回のEPYC上の倍率は、World公式のx86汎用版を基準にした値。同じM3 Proで体演算だけを切り替えると、測った2形状で `PMULL` 版が汎用版より116〜171倍速く、GKR出力はバイト単位で一致した。x86の専用命令版を基準にしたGPUとの比較は未計測。

## 8. CUDAの列集計直後にあるSHAKE128の待ち時間

2026年12月7日の計測メモ。列集計の結果は1列あたり16バイトで、SHAKE128に列順で吸収してからGKRの初期乱数を引く。このSHAKE128はB300上で動作する。 [列集計とSHAKE128の実装](world-bitz-cuda/columns.cuh#L87)

- **横長の `2^14` 行 × `2^21` 列。** 列集計結果は32 MiB。B300でSHAKE128に3.515秒かかり、積の木の構築と約102 ms分重なった。木がそろってからGKRが待った時間は3.413秒で、opening前半全体の6.648秒の約51%に当たる。 [横長入力の実測](world-bitz-cuda/results/b300-opening-ab-0a00ee2/results/b300/r14-c21/prefix-trace.log#L5)
- **縦長の `2^21` 行 × `2^14` 列。** 表の総ビット数は同じだが、列集計結果は256 KiB。SHAKE128の40.4 msは積の木の構築と重なり、GKRの待ちは計測上0 msだった。opening前半全体は3.274秒。 [縦長入力の実測](world-bitz-cuda/results/b300-opening-ab-0a00ee2/results/b300/r21-c14/prefix-trace.log#L5)
- **単一メッセージの基準。** Apple M3 ProのPython `hashlib` とOpenSSL 3.6.3で、準備済みの32 MiBを一つのSHAKE128に吸収して336バイトを出力。ウォームアップ後7回の中央値は25.1 msだった。B300の旧カーネルは約140倍の処理時間を要した。Mac側の値は単体計測で、BitZの状態構築やデバイス転送を含まない。
- **判断。** 32 MiBを168バイトずつ吸収する約20万回の状態更新には直列依存がある。旧CUDAはそれを1ワープで処理し、各更新の24ラウンドでスレッド間の集約と値の交換を行う。Macの単体計測から、秒単位の時間はSHAKE128の直列依存だけでは説明できない。横長では並行実行が隠せる時間が小さく、同じSHAKE128と吸収順を保ったまま、単一の状態を更新するCUDAカーネルのレイテンシが改善対象になる。 [SHAKE128の仕様](https://keccak.team/keccak_specs_summary.html) · [CUDAの状態更新](world-bitz-cuda/shake.cuh#L24)

Macでの再計測は、入力生成を計測区間の外に置き、次を1回ウォームアップした後に7回計測する。

```python
import hashlib
import statistics
import timeit

message = bytes(range(256)) * (1 << 17)
hashlib.shake_128(message).digest(336)
times = timeit.repeat(lambda: hashlib.shake_128(message).digest(336), number=1, repeat=7)
print(statistics.median(times) * 1000)
```

[portable-intro]: https://github.com/worldfnd/BitZ/commit/76b29b7c96556c44fbe11dd42bfcf0f9e0c52bfe
[pmull-intro]: https://github.com/worldfnd/BitZ/commit/5b83a72166ebc9a0d29eb75dd02d7092f2c4fd8f
[field-pr]: https://github.com/worldfnd/BitZ/pull/1
[gkr-perf]: https://github.com/worldfnd/BitZ/issues/52
[x86-field-issue]: https://github.com/worldfnd/BitZ/issues/118
[flock-x86]: https://github.com/succinctlabs/flock/blob/879072249e52b8b9054bf0c6a034cec20f8f6fc7/crates/flock-core/src/field/gf2_128/x86_64.rs
[poc-x86]: https://github.com/albert-garreta/BitZ-PoC/blob/6115da167f901bf8fd880042fecdf3703c3281df/vendor/field/src/gf128/x86_64.rs

## 9. 列集計の乱数生成をBLAKE3経由に変更

- World版では証明の列集計値を列順にSHAKE128へ直接吸収していた。変更後は固定幅のリトルエンディアン列集計値を同じ順で補助ストリームに載せる。証明者と検証者はそのバイト列の標準BLAKE3を計算し、`bitz/columns/blake3/v1`、LE64の列数、32バイトのダイジェストの順でSHAKE128に吸収する。ダイジェストはそれぞれが計算するため、証明に追加しない。検証者は列集計の範囲と元の主張の再構成を照合する。
- トランスクリプトの識別子を `bitz/v2` に更新した。未変更のWorld版検証器と以前の証明・ベンチマーク用入力は、新しい証明経路と互換性がない。列集計の後に行うGKR、後段sumcheck、ring switchの計算規則とPoWの設定は従来どおり。
- CUDAでは、列集計結果のGPUバッファから1 KiBずつ並列にBLAKE3の葉を計算する。専用ストリームで積の木の構築と重ね、残り64個以下のノードの集約とSHAKE128の乱数生成を1ワープのカーネルで行う。作業領域は `2^21` 列で1.5 MiB。列集計値の追加コピーやCPU往復は不要。
- 上の3.515秒と3.413秒は旧版の実測。新版のGPU実行時間は未計測。 [CPUの変更](world-bitz-cpu/column-transcript.patch) · [CUDAの変更](world-bitz-cuda/columns.cuh#L87)

## 10. CUDA GKRの下3層を軽くする実装

- 下3層の初期の折りたたみは、その時点の乱数で行の組とビットパターンごとの表を作り、列をまたいで使う。葉の第3ラウンドは2つの表引き結果のXORで求める。表は用途が済んだ作業領域に置くので、第2ラウンド全体の体要素を保存する必要はない。
- 圧縮された葉とその上の第1ラウンドは、World版のビットパターン別集計を保ち、グループを毎回作る方式をワープ別の共有メモリへのXORに置き換えた。展開済みのラウンドでは、同じ等式重みの範囲内で最大4タイルを1ブロックにまとめる。
- 比較は既存版、各変更単独の3版、全部入りの5版。入力とトランスクリプトを共通にして、時間・VRAM・証明の出力を比較する。GPUでの性能は未計測。 [CUDAの比較手順](world-bitz-cuda/README.md#gkr-optimization-comparison)

[claim]: https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/common/src/claim.rs#L20-L82
[prove]: https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/prover/src/prove.rs#L44-L83
[verify]: https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/verifier/src/verify.rs#L74-L106
[shape]: https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/common/src/shape.rs#L3-L63
[table]: https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/common/src/table.rs#L15-L81
[params]: https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/common/src/params.rs#L76-L113
[prime]: https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/common/src/params.rs#L37-L61
[commit]: https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/pcs/src/commitment.rs#L124-L176
[ood]: https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/pcs/src/ood.rs#L28-L75
[transcript]: https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/transcript/src/lib.rs#L1-L23
[cargo]: https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/Cargo.toml#L34-L46
[send-fold]: https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/prover/src/fold.rs#L20-L72
[receive-fold]: https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/verifier/src/fold.rs#L39-L76
[fold]: https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/common/src/fold.rs#L21-L183
[pow]: https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/field/src/gf128/pow.rs#L131-L198
[lut-layout]: https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/gkr/src/lib.rs#L332-L391
[gkr-entry]: https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/gkr/src/lib.rs#L29-L84
[gkr-round]: https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/gkr/src/lib.rs#L86-L165
[gkr-sums]: https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/gkr/src/lib.rs#L174-L286
[gkr-verify]: https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/gkr/src/lib.rs#L894-L929
[lut-round]: https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/gkr/src/lib.rs#L477-L545
[buckets]: https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/gkr/src/lib.rs#L547-L616
[build-tree]: https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/gkr/src/lib.rs#L964-L1051
[eq-tables]: https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/gkr/src/lib.rs#L753-L865
[reduce]: https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/prover/src/reduce.rs#L17-L46
[pcs-open]: https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/pcs/src/opening.rs#L136-L158
[bind-product]: https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/pcs/src/opening.rs#L334-L367
[post-first]: https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/post_gkr/src/lib.rs#L189-L247
[post-bind]: https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/post_gkr/src/lib.rs#L262-L291
[post-sum]: https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/post_gkr/src/sumcheck.rs#L125-L190
[post-fold]: https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/post_gkr/src/sumcheck.rs#L192-L215
[pcs-ring]: https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/pcs/src/opening.rs#L214-L331
[ring]: https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/pcs/src/mle.rs#L62-L152
[flock-fold]: https://github.com/succinctlabs/flock/blob/879072249e52b8b9054bf0c6a034cec20f8f6fc7/crates/flock-core/src/pcs/ring_switch.rs#L1312-L1369
[flock-basis]: https://github.com/succinctlabs/flock/blob/879072249e52b8b9054bf0c6a034cec20f8f6fc7/crates/flock-core/src/pcs/ring_switch.rs#L1468-L1514
[flock-handoff]: https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/pcs/src/ligerito.rs#L120-L156
[hints]: https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/pcs/src/ligerito.rs#L444-L461
[security]: https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/common/src/security.rs#L12-L31
[no-pow-prover]: https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/transcript/src/prover.rs#L25-L41
[no-pow-verifier]: https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/transcript/src/verifier.rs#L25-L42
[binary-field]: https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/field/src/gf128.rs#L1-L9
[opening-labels]: https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/pcs/src/opening.rs#L18-L24
[transcript-domain]: https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/transcript/src/domain.rs#L5-L37
[field-kernel]: https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/field/src/gf128.rs#L25-L49
[pmull]: https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/field/src/gf128/aarch64.rs#L70-L131
[bit-transpose]: https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/common/src/matrix.rs#L56-L146
[gkr-bind]: https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/gkr/src/lib.rs#L291-L312
[ood-basis]: https://github.com/worldfnd/BitZ/blob/266d87fa36328be31482acafd64a14dde6c862d4/crates/pcs/src/ood.rs#L70-L95
