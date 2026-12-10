# acc ブランチ 作業状況メモ

> **注意: このファイルは作業引き継ぎ用の一時ファイルです。upstream に PR を出す前に必ず削除してください。**

- 最終更新: 2026-11-27（eigenvalue を直した時点）
- 対象ブランチ: `acc`（`origin` = `github.com:RIKEN-RCCS/HeCBench`）

> **置き場所（2026-12-10）**: この作業メモは、PR に入らないように acc ブランチから削除し、RIKEN-RCCS のフォークの **`acc-notes` ブランチ**で管理する（ユーザーの決定）。以後の更新（報告の進み具合など）は `acc-notes` にコミットする。acc ブランチの作業の記録は、このブランチを作った時点（acc の `509e07486` の次のコミット）までのもの。

## 0. 作業中（セッションは2時間で強制終了されるので、ここを随時更新してコミットする）

- **現在の作業（2026-12-10）**: PR の前に、ユーザーが upstream の最新（`ba08a3ae6`、46コミット）を acc にマージした（`13d72d41a`、未 push）。acc 版に関係した変更を移植した: geodesic `110273507`（同じ点で0を返す、NaN を数える）、meanshift `983c644b9`（余ったスレッドの範囲外の読み込み）、multimaterial `5fe1bdb01`（近傍の和で中心のセルを除く）。simpleSpmv と lsqt の upstream の修正（#513 への対応）は cuda/hip/sycl だけで、acc 版は影響なし（確認済み）。CMake の本体の変更（テストのスキップ、新しいベンチマーク）は acc と関係しない。ユーザーの `git clean -f` で展開済みのデータが消えていたので、CMake の構成（UNZIPFILE）で展開し直し、gd のデータ（LIBSVM の `gisette_scale.bz2`）を取得、multimaterial の `volfrac.dat` を展開した。**最終テスト（26.11、GB200 2台）が終わり、問題なし**（2026-12-10）: (A) Makefile.nvc で245件ともビルドと run が正常（columnarSolver と deredundancy は、`git clean -f` で消えたデータを展開し直して実行し直した。UNZIPFILE のないデータ: columnarSolver-cuda, deredundancy-sycl, henry-cuda, snake-cuda のアーカイブ、multimaterial の volfrac.dat、gd の gisette_scale）。(B) CMake（Release）で245件ともビルドでき、全件が最後まで動いた（run の前提、medianfilter の大きな画像と mt のデータも用意した）。FAIL は両方とも、omp 版も FAIL する upstream の5件だけ（8.10: atomicIntrinsics, background-subtract, crc64, matern, s8n）。今回移植した geodesic, meanshift, multimaterial も正常（multimaterial は6回とも All tests passed）。
- **前の作業（2026-12-01）**: ユーザーが master を upstream に sync し、acc にマージした（`8f0014b0d`、upstream の46コミット、まだ push していない）。マージに伴う acc 版の修正の要否を調べ、そのあと最終テスト（26.11、Makefile と CMake）をやり直す。調べること: (1) omp 版の CMakeLists.txt が240件変わった（`CATEGORIES` を README の分類1つにする、データ用の新しいマクロ `REQUIREDATADIR`/`FETCHDATA`/`REQUIREDATAFILE`）→ acc 版に3方向マージで反映、(2) omp 版のソースや Makefile.nvc が変わった16件（ccs, cross, jacobi, keogh, medianfilter, mt, nbody, nlll, pathfinder, sobel, sph, ss, tonemapping, urng, clink/testSNAP は DATA-NOTICE だけ）→ acc 版への移植の要否、(3) acc 版が読む cuda 版などの共有ファイルの変更、(4) 8章の報告事項が upstream で直ったか。
  - **進み具合**: マージ後に全件をビルドすると nbody だけ失敗（共有の `../nbody-cuda/GSimulationReference.hpp` が変わった）。済: CMakeLists.txt の3方向マージ（`0f2d9867d`、衝突した11件は acc の追加を残して新しい分類を採用、swish は ml）、mt（`9ea80676c`、`../data/mt/fetch.sh` で NVIDIA から取得）、sobel/urng/tonemapping/ss（データを `../data/<name>/`、DVC の import。取得には scratchpad の dvcenv に `dvc` と `dvc-s3` を入れた）。
  - 済（続き）: nbody `fcc271ddc`（`nbody_step.inc` と `Integrate()`、検証を先に）、medianfilter `f08949d02`（範囲外への書き込みの修正、3840×2161 の画像での run）、keogh `5ad81d0b8`（逆数と相対誤差の許容。**8.10 の keogh は upstream で直った**）、pathfinder `dc5ea26e9`、cross `fc45528b6`、jacobi `06660588f`、nlll `5203e2568`。どれも 26.11 で PASS。acc 版が参照する共有ファイルの変更は、ほかにない。 **最終テストのやり直しが終わった**（2026-12-01、26.11、GB200 2台）: (A) Makefile.nvc で245件ともビルドと run が正常。(B) CMake（Release）で245件ともビルドでき、全件が最後まで動いた（medianfilter の2つ目の実行だけ、確認のスクリプトが Makefile の run で作る大きな画像を作っていなかったため失敗。画像を作って CMake の実行ファイルで実行し直すと PASS）。FAIL は omp 版も FAIL する upstream の5件だけ（8.10: atomicIntrinsics, background-subtract, crc64, matern, s8n。keogh は upstream で直り、adamw は 26.11 で PASS）。8章の対象で upstream が触ったのは medianfilter だけで、medianfilter-omp はまだ FAIL（8.13 は残る）。ccs（`unroll`）と sph（タイル化と CFL）は性能・アルゴリズムの変更なので移植しない予定。sobel-omp/tonemapping-omp の README は upstream でも古い置き場所の説明のまま（8.14 に記録。aes の run が削除された urng の画像を読むことも見つけた）。
- **直前に終えた作業（2026-12-01）**: **最終テスト（nvhpc 26.11、GB200 2台、`-gpu=cc100`）が終わった**。
  - (A) Makefile.nvc: 245件ともビルドと run が正常に終わった。(B) CMake（`openacc-nvidia-sm90` + `-DHECBENCH_ACC_TARGET_BACKEND=-gpu=cc100`、Release）: 245件ともビルドでき、Makefile.nvc の run と同じ引数で全件が最後まで動いた。FAIL は両方とも、omp 版も FAIL する upstream の6件（8.10: atomicIntrinsics, background-subtract, crc64, keogh, matern, s8n）だけ。adamw は 26.11 では PASS。
  - medianfilter-acc は 26.11 で新しく FAIL していたので直した（`3c0a708c9`。添字の中の後置インクリメント `uc4LocalData[iLocalPixOffset++].z` を 26.11 の `-O2` 以上が誤ってコンパイル。B の成分だけが誤る）。medianfilter-omp は 26.3 でも 26.11 でも FAIL（74.78%、8章の候補）。
  - (C) 26.3 の不具合の回避は 26.11 でも必要（以前確認済み: eigenvalue, pnpoly の `c = !c`, linearprobing, 7.2。pnpoly の `k = j++` だけは 26.11 で直っているが、今の書き方で問題ない）。
  - (D) `-mp=gpu` を `-mp` に変えた（`c1c9ad18a`、ユーザーと合意）。7.2 を避けるのも性能も、必要なのは OpenMP が有効なことで、GPU オフロードではなかった。26.11 では car の「OpenMP なしで200倍遅い」は直っているが、channelShuffle は OpenMP なしだと終わらない。
  - **NVIDIA への報告**: (e) medianfilter を 7.6、(a) hotspot3D を 7.7 として7章に加えた（ユーザーの指示、2026-12-01）。(d) boxfilter の multicore `-O0`/`-O1` を 7.8（優先度低）として加えた（ユーザーの指示）。(c) minisweep のポインタの入れ替えは、**仕様を確認した結果、報告しない**（下の minisweep の項）。(b) crc64/grrt の `-O0` は、**再現例を作る中で、コードの問題と分かった**（2026-12-01）: `acc routine seq` の関数が、`acc declare` のないファイルの static のグローバルな表を使っていた（OpenACC 3.4 の 2.13 では、accelerator の routine で使うグローバルなデータは declare が必要）。`-O1` 以上ではカーネルにインライン展開され、カーネルのデータ句の表が使われるので動いていた。`-O0` では nvc++ が W-1057/W-1053 "Static variables are not supported in acc routine" を出して routine を作らず、デバイスのコンパイラが "parse use of undefined value" で失敗する（警告のあとで分かりにくいエラーになるのは診断の問題だが、報告はしない）。全件を CMake の `-O0` でビルドして調べ、lci にも同じ問題を見つけた。直した: crc64 `d43a76567`（`acc declare copyin`）、grrt `615b606e9`（`acc declare copyin`、`6fb22a8a2` のカーネルの `copyin(K2_tab)` は外した）、lci `545ff9099`（`alpha()` が受け取っている引数の表を使う。omp 版も引数を使わずグローバルを読んでいる）。3件とも 26.3・26.11 の `-O0` と `-O3` でビルドでき、出力は変わらない。CMake の `-O0` で245件ともビルドでき、警告もなくなった。**NVIDIA への報告の候補は残っていない**。詳細は下の各項。
  - 確認に使ったスクリプトは scratchpad の `final/`（消えることがある）。
- **直前に終えた作業（2026-11-30）**: CMake への移行（ユーザーの指示）。nvc++ 26.3、GPU 2台。
  - コミット: `ec5c4f0ee`（CMake に `MODEL acc`、`HECBENCH_ENABLE_OPENACC` は既定 OFF、プリセット `openacc-nvidia-sm70/80/90`、`CMAKE_BUILD.md`）、`48d19eb07`（245件の CMakeLists.txt を upstream の omp 版から `MODEL acc` で作り直し、acc 版のソースと Makefile.nvc の既定のマクロに合わせた。詳細はコミットのメッセージ）、`f77517214`（spm-acc の OpenMP の名残）、`d0b8f2992`（face-acc の `OMP_TARGET` を `ACC_TARGET` に改名）。
  - **ユーザーの決定**: acc 版の CMakeLists.txt は、Makefile.nvc の既定と同じマクロを定義する（upstream の omp 版の CMake は定義していない）。
  - **確認**: `cmake -DCMAKE_BUILD_TYPE=Release --preset openacc-nvidia-sm90 -B <dir> -DHECBENCH_ACC_TARGET_BACKEND=-gpu=cc100` で245件ともビルドでき、Makefile.nvc の run と同じ引数で実行して、Makefile での結果と同じ（FAIL は 8.10 の7件だけ）。upstream では acc 版も omp 版も ctest のテストは登録されていないので、ctest は使えない。
  - **注意**: Release は nvc++ で `-fast -O3 -DNDEBUG`、C++ の規格は CMake が C++17（Makefile.nvc は多くが C++14）。`CMAKE_BUILD_TYPE` を指定しないと最適化なしになり、crc64 と grrt がデバイスのコード生成で失敗する（下の NVIDIA への報告の候補）。
  - **NVIDIA への報告の候補（未確定。7章に加えるかは要判断）**: (d) boxfilter-acc の multicore `-O0`/`-O1`（5章）。(a) hotspot3D-acc: C++17 で、`collapse(2)` のカーネルが illegal address で失敗（26.3, 26.11。C++14 なら正常、`collapse` を外すと正常、`-Minfo` は同じ。omp 版は影響なし）。CMakeLists.txt で C++14 を指定して回避。(b) crc64-acc, grrt-acc: `-O0` で、デバイスのコードに `acc routine seq` の関数の呼び出しだけがあり定義も宣言もない（NVVM の parse error。26.3, 26.11。単純な例では再現しない）。(c) minisweep（上の項目）。
  - pathfinder-acc/main.cpp は以前の `4359d4730` で CRLF が LF になっている（omp 版は CRLF。PR の差分には影響しない）。Python でファイルを書き換えるときは `newline=''` を使うこと。
- **直前に終えた作業（2026-11-30）**: Makefile を upstream の形にそろえた（ユーザーが決定）。nvc++ 26.3、GPU 2台。
  - **済**: `df2b0b529`（attention, softmax の main() の dummy 引数をやめ、upstream の引数に戻した）、`9b1d22d64`（245件を `Makefile.nvc` だけにした。Makefile.NVD を名前を変えて run を omp 版の Makefile.nvc に合わせ、icpx の Makefile、Makefile.cpu/clang、`src/include/*-NVIDIA` 491件を削除。実行ファイルの名前を upstream に合わせた6件、データのパスを直した gd/affine/easyWave/mcmd、cuda 版の引数にした mixbench/thomas、引数を変えない swish の詳細はコミットのメッセージ）。245件ともビルドと run が通る。`src/include` には upstream の2ファイルだけが残り、`SDKBitMap.h` の `_OPENACC` の1行の変更だけが差分。
  - **upstream の引数で FAIL するもの（omp 版も同じ。acc 版の問題ではない）**: 8.10 に記録した（7件）。mixbench と thomas の run の引数の不足は 8.11。
  - **minisweep-acc（直した `1cfecc12f`）**: 反復ごとに `vi` と `vo` のホストのポインタを入れ替えるが、データ句のないカーネルが、1回目のデバイスのアドレスを使い続けていた（2回目は入力に出力を上書き）。`present(vi[0:v_size], vo[0:v_size])` を加えて直した。26.11 でも同じ（`-mp=gpu` の有無によらない）。**NVIDIA への報告の候補**（データ句に書いたポインタ変数を領域の中で入れ替える書き方が、OpenACC の仕様で許されるかを確かめてから、7章に加えるかを決める）。
    - **仕様の確認（2026-12-01、OpenACC 3.4 と 3.3 の PDF）**: 2.6.2 によれば、`vi` と `vo` は外側の `acc data` のデータ句（"visible data clause": 計算構文、または同じ親の計算スコープを持つ字句的に外側のデータ構文のデータ句）に現れているので、カーネルでは暗黙のデータ属性が決められず、外側のデータ句が適用される。そのデータ句の動作（参照カウンタや attach）は「データ領域の入口と出口」で行われる（2.7.2, 2.7.6）。データ領域の中でその**ポインタ変数そのものを書き換えた場合に、カーネルの中の参照がどのデバイスのアドレスを指すかは、仕様に書かれていない**（2.7.1 の制限は「ポインタの配列の中のポインタを書き換えると未定義になりうる」で、単純なポインタの場合ではない）。したがって、元のコードは仕様で定義されていない動作に頼っており、nvc++ が領域の入口のアドレスを使い続けるのは、仕様の範囲内の解釈と言える。カーネルに `present(vi[0:v_size], vo[0:v_size])` を書けば、計算構文自身のデータ句として、その時点のポインタの値で入口の動作が行われるので、仕様どおりで移植性のある書き方になる（今の修正）。**コンパイラの不具合として報告しない**。OpenMP（omp 版）は `target` 構文ごとにその時点のアドレスで対応づけるので、omp 版では問題にならない。
  - **済（2026-11-30）**: `885f87b5f` で、upstream にない実行結果のファイル7つと使われない入力のコピー3つを削除し、clink, mt, testSNAP のアーカイブを omp 版と同じ `.dvc` と `.gitignore` に置き換えた（md5 は同じ。手元のアーカイブは残り、無視される）。その確認で、`9b1d22d64` の取りこぼしが見つかった: 19件の `Makefile.nvc` が依存先に削除した `Makefile` を挙げていて、cfd と easyWave がビルドできなくなっていた（全件の確認は削除の前だった）。`23f2bcf70` で `Makefile.nvc` に直し、245件とも `make -n` で依存先の不足と組み込みのルールへの切り替わりがないことを確かめた。
  - **済**: ace-acc の VERIFY=yes が nvc++ にない `-fopenacc` を指定していた（omp 版の `-fopenmp` を機械的に置き換えたもの。ほかの6件は `-DVERIFY` だけ）。omp 版と同じ `-DVERIFY -fopenmp` に直した（`f2d4f7c08`）。
  - 確認に使ったデータ: `diamond-sycl/long.fastq.gz`（data.tar.bz から）、`mt-acc/data/`（data.tar.gz から）を展開した（追跡されていない）。
- **直前に終えた作業（2026-11-30）**: multimaterial の実行コマンドを upstream に合わせた（`bdff80815`）。5章を整理した（`3a656bd65`）。
- **その前（2026-11-30）**: miniFE-acc（ソースがなかった）を、ユーザーの決定で PR から外した（`15ed8b540`）。**残る `-acc` は245件**。
- **その前（2026-11-30）**: blas-gemm-acc を、ユーザーの決定で PR から外した（`aa8875353`）。残りは246件になった。
- **その前に終えた作業（2026-11-30）**: myocyte-acc の出力が `nan` になる問題を、ユーザーと決めた案2で直した（原因1 `c9f44bf30`、原因2 `f0b34e101`）。以下は調べた内容。
  - **原因1（acc 版だけの問題）**: `kernel/embedded_fehlberg_7_8.c` で、13回の `master()` の呼び出しのたびに、呼び出しの後で `#pragma acc update self(finavalu)` をしていた。`master()` は中で結果をホストに戻し、`nan` と無限大を 0.0001 に置き換えるが、この後の `update self` がデバイスの置き換え前の値（`nan` を含む）でホストの値を上書きしていた。4回目の呼び出しの `finavalu[35]` の `nan` が広がり、誤差 `err` も `nan` になる（`err[i] > 0` が成り立たず、やり直しもされない）。omp 版にはこの余分な転送がない。**`update self(finavalu)` と、`master()` と重なる `update device(initvalu)` を13か所ずつ外すと、acc 版の出力は omp 版とバイト単位で一致する**。
  - **原因2（upstream に共通の問題）**: `embedded_fehlberg_7_8()` が各段階で入力の配列 `initvalu`（呼び出し元の `y[k-1]`）そのものを書き換える（cuda 版は作業用の `initvalu_temp` に書く）。そのため、出力の時刻 k-1 の値が最後の段階の値になり、`solver()` が誤差が大きいときにやり直す計算も、書き換えられた値から始まってしまう。omp 版の出力が発散しているのはこのため。**関数の最後で `memcpy(initvalu, initvalu_temp, ...)` で元に戻すと、acc 版の出力は cuda 版と一致する**（時刻0は完全に一致、100ステップで最大の相対誤差 3.8e-6）。
  - 結果: 原因1を直すと出力が omp 版と一致し、原因2も直すと cuda 版と一致する（`-time 100`）。既定の `-time 10000` では、解法の許容誤差が `10/xmax` = 1e-3 になり、29ステップ目から cuda 版との差が 1e-3 を超え、終わりのほうでは主に0に近い値で差が大きい（最大は 9190ステップ目の47番目、acc 0.0109、cuda -3.6e-5）。時間刻みを自動で選ぶ解法の、単精度の丸めの差による刻みの違いが積み重なったものと見られるが、確かめてはいない。既定の実行のカーネル時間は 12.9〜16.1秒（直す前は `nan` のためやり直しがなく 3.6秒）。
- **直前に終えた作業（2026-11-30）**: boxfilter を nvhpc 26.11 で確かめた（scratchpad のコピーで）。
  - 16バイトの指定がある元のコード: GPU の `-O3`（`-mp=gpu` あり・なし）で FAIL、`-O1` で PASS。**16バイトの指定の件は 26.11 でも起きる**ので、今の修正は必要。
  - 指定を外した今のコード: GPU は `-O3`・`-O1` とも PASS（26.3 で FAIL していた `-acc=gpu -O1` も 26.11 では PASS）。
  - CPU の `-acc=multicore -O1` は、指定の有無に関係なく 26.11 でも FAIL（別の原因）。
  - 16バイトの指定の件は、ユーザーの指示で7章「NVIDIA への報告事項」に 7.5 として加えた。
- **直前に終えた作業（2026-11-30）**: boxfilter-acc が FAIL する問題を、ユーザーと決めた案1で直した（`4a4cb78e5`。`float4` の 16バイトの指定を外した。既定のビルドと `-acc=gpu -O3` で PASS）。`-O1` の失敗は残っていて、別に調べる（5章）。以下は調べた内容。
  - 症状: 全画素が食い違い、R の成分（下位バイト）だけ正しく、G・B が小さい。omp 版も同じ値で FAIL、cuda 版は PASS。基準の実装（`boxfilter-sycl/reference.cpp`）は3つとも共通。
  - 切り分け: デバイスの行の方向のカーネルの結果（`uiTmp`）は、ホストの計算と完全に一致する。食い違いは**列の方向のカーネル**で起きる。演算子（`operator+=` など）や `rgbaUintToFloat4` の書き方を変えても直らないが、**`float4` の型の定義から `__attribute__((__aligned__(16)))` を外すと直る**（既定のビルドで既定の引数を5回とも PASS。カーネル 222µs）。列の方向のカーネルをスカラーで書き直しても直る。16バイト境界の構造体を、nvc++ がカーネルの中で誤って扱っている疑い（未確認）。
  - 残る問題: 指定を外しても、`-acc=gpu -O1` と `-acc=multicore -O1` では FAIL する。CPU の multicore の `-O1` では、行の方向のカーネルの結果も実行ごとに変わる（競合のような症状。作業用の配列 `uc4LocalData` を gang のループの中で宣言しても変わらない）。omp 版は、指定を外しても FAIL（`thread_limit(90)` のスレッド数をあてにした書き方による別の原因と見られる）。
- **直前に終えた作業（2026-11-30）**: 26.3 で回避した nvc++ の不具合が、nvhpc 26.11 でも起きるかを試した（リポジトリのコードは変えず、scratchpad のコピーで）。
  - 26.11 でも起きる: eigenvalue の `while` ループ（`-O2` 以上で止まる）、pnpoly の `c = !c`（`-O3` で FAIL）、linearprobing の `atomic_ref`（戻り値を使わないとエラー）、`-mp=gpu` なしの "Could not find allocated-variable index"。4件とも、ユーザーの指示で7章「NVIDIA への報告事項」に記録した。
  - 26.11 で直っている: pnpoly の `k = j++`（26.3 では "Unknown variable reference" で変換に失敗。26.11 ではビルドでき PASS）。
  - pnpoly のチェックサムは 26.11 では 3896505（26.3 では 3938029）。多角形の辺の近くの点の判定が浮動小数点の計算の仕方で変わるためと見られ、PASS（基準の結果と最適化版の一致）で判定する。
  - 未確認: `-acc=gpu` だけのビルドで遅くなる問題（car, channelShuffle）が 26.11 で起きるか（ユーザーの指示で中断）。
- **直前に終えた作業（2026-11-27）**: eigenvalue-acc が `-O2` 以上で止まる問題を直した（`4422219d7`）。nvc++ 26.3 が、`recalculateEigenIntervals()` の先頭の `while(currentIndex >= numEigenIntervals[index])` のループを、`-O2` 以上で終わらないループにコンパイルしていた。個数をいったんローカル変数に読む書き方にして回避した（動作は元と同じ）。
  - 調べ方: ファイルごとに `-O1` と `-O3` を組み合わせると、`main.cpp`（カーネルを含む）の最適化で止まる。OpenACC なしの逐次のビルドは `-O3` でも PASS。各繰り返しの個数を表示すると、`-O3` でも `-O1` と同じ値なのに、2回目の `recalculateEigenIntervals` の中で止まる。`-Kieee`, `nofma`, `-Mnoinline`, `-Mnofprelaxed` では直らず、ループを書き換えるとどの書き方でも直る。`-acc=multicore` でも `-mp=gpu` と一緒だと止まる。
  - 直した後: `-O3` で PASS（`-mp=gpu` あり・なし、`-acc=multicore`）。既定の実行（`10000 10000`）は20秒で、omp 版と同じ（カーネル 31.2µs、omp 30.0µs）。
- **直前に終えた作業（2026-11-27）**: lulesh-acc の結果の誤りを直した（`50172b606`）。原因は2つあり、どちらか一方だけでは直らない: ①hourglass の力を `fx[gnode] = fx_tmp` で上書きしていて、直前の応力による力が消え、メッシュが動かずエネルギーが初期値のままだった（upstream `7caccfdd9`、issue #237 で omp 版は `+=` に直っていたが、acc 版に移されていなかった）。②ループの後で `e` をホストに戻していなかった（omp 版にはある）。直した後は、いくつかの大きさで omp 版と出力が完全に一致し、時間も同じ（5.25秒と5.26秒）。
  - 調べ方: `-i 1 -s 10` では一致し、`-i 100 -s 10` では acc 版の値が1回目のまま。`-p` で各サイクルの dt を比べると、3サイクル目から acc 版だけ dt が1.2倍ずつ増え続けた（時間刻みの制限が効かない＝物理量が変わっていない）。そこで、指示文を除いてロジックを omp 版と比べ、`+=` の違いを見つけた。
  - 続けて、ユーザーの指示で残りの upstream の変更も移した（`c43538ec4`）: chrono 化（`74d92e8da`）、デバッグ用の出力を `VERIFY` → `DEBUG` にして Makefile で `-DDEBUG` を付け、`VERIFY` のときの乱数による初期化を削除（`7caccfdd9`）、負の体積・`determ`・QStop の確認を `VERIFY` の中に（`32e22157a`）、`ss4o3` をコメントに。デバッグ用の出力の誤った `acc target update host` も `acc update host` に直した。これで指示文以外は omp 版と同じ。既定の実行は 5.25秒 → 4.98秒（毎ステップの `determ` の転送がなくなった。omp 版は 4.93秒）。`VERIFY=yes`, `DEBUG=yes` でもビルドでき、結果は omp と一致。
- **直前に終えた作業（2026-11-26）**: 4章 A で残した3件の名残の確認の結果、deredundancy（`afdf11586`。切り分けのマクロ `OMP_REDUCE` も、ユーザーの指示で `ACC_REDUCE` に改名 `46077b084`。なお CMakeLists.txt はこのマクロを定義しないので、CMake でビルドすると `#else` 側が使われる。upstream の omp 版も同じ）と winograd（`0bf270f14`）を直した（どちらも両方のビルドで確認済み。deredundancy は `OPTIMIZE=yes` と `no` の両方で出力が omp と一致）。以下はその内容。deredundancy は `kernels.cpp` の `#ifdef OMP_REDUCE` の `#else` 側（既定のビルドでは使われない。`OPTIMIZE=no` のときだけ使われる）が未変換の CUDA 風のカーネルなので、OpenACC に直す。winograd は upstream `7a39ac5f7`（chrono 化）を移植する（acc 版は自前の `rtclock()` を残していたのでビルドは通っていた）。openmp のホストの OpenMP は、名残ではなくベンチマークの目的（ホストのスレッドが GPU を使う。CMake に移るときも `-mp` が必要）。
- **前の状態（2026-11-26）**: `prepare_data.sh` を呼んでいた29件の対応を終えた（29件とも `make run` が最後まで通ることを確認し、ベンチマークごとにコミット済み。結果は4章「`prepare_data.sh` の29件」）。コミットされていない変更はない。
  - **コミットの作者を直した（2026-11-26）**: GPU マシンの git に `user.name` / `user.email` がなく、このマシンでのコミット100件が `rku00196 <rku00196@cXXX.rikyu.r-ccs.riken.jp>` で記録されていた。ユーザーが `git config --global` で `Hitoshi Murai <h-murai@riken.jp>` を設定し（ホームディレクトリは共通なので、どの GPU マシンでも使われるはず）、`ae3af0359` より後の134件を `git filter-branch` で書き換えた（作者の日時は元のまま、ツリーは不変、マージは範囲内になし）。ハッシュが変わったので、コミットのメッセージの中の参照（3か所）とこのファイルの中の参照も、新しいハッシュに直した。
    - 2026-11-26 にユーザーが `git push --force-with-lease origin acc` で force push した（`b74e6bb7d`）。`origin/acc` に自動設定の作者は残っていない。
    - 書き換え前の状態のバックアップ（ローカルのブランチと `refs/original/`）は、force push の後にユーザーの指示で削除した。
- **前の状態（2026-11-26）**: 区切りのよいところ。コミットされていない変更はない。残る `-acc` は247件。push はユーザーが行う（このマシンには GitHub の認証情報がない）。
  - 直前に終えたこと: ビルドできなかった9件の対応（4章「ビルドできなかった9件の対応」）、その前は31件への `default(present)` の追加（4章）。
- **次の候補**（どれから進めるかは未定）:
  1. （完了）残した deredundancy, openmp, winograd の名残の確認
  2. （完了）`prepare_data.sh` の29件
  3. もともとの不具合: boxfilter の `-O0`/`-O1` は調べ終えた（コンパイラの問題の候補。5章）、kalman（upstream の判定。8.1 に記録）。myocyte は直した。eigenvalue は直した（`4422219d7`）。lulesh は直した（`50172b606`）
  4. （調べ終えた）gang だけのループ: 直す必要のあるものはなかった（4章の記録）
- **最終テストは nvhpc 26.11 で行う**（`module load nvhpc/26.11`）。それまでの作業は 26.3（`module load nvhpc` の既定）。26.11 では、全245件のビルドと実行に加えて、26.3 の不具合の回避（eigenvalue `4422219d7`、pnpoly `74cfca2e3`、linearprobing `d0872d728`、`default(present)` の31件）が必要か、`-acc=gpu` だけのビルドが遅くなる問題（car, channelShuffle）が起きるかを確かめ直す。
- **確認の手順**（scratchpad は日をまたぐと消える）:
  - **セッションの最初に GPU の数を確かめる**（`nvidia-smi --query-gpu=index,name,compute_cap --format=csv`）。数はセッションごとに変わる（4基、1基、2基を経験）。存在しない GPU を `CUDA_VISIBLE_DEVICES` で指定すると、GPU なしで動いて結果が誤る。
  - `module load nvhpc` の後、`cd src/<name>-acc && make -f Makefile.NVD clean && make -f Makefile.NVD SM=cc100 run`（結果は `log.std` / `log.err` / `log.time`）。`module load` をパイプにつなぐと反映されない。
  - OpenMP なしの確認は、`-mp=gpu` を `-acc=gpu` に置き換えた一時的な Makefile で行う。比較は `-omp`（`make -f Makefile.nvc SM=cc100`）や `-cuda`（`make ARCH=sm_100`）を同じ引数で実行する。
  - ビルドのログで `-acc` 付きでコンパイルされたかを確認する（依存先がないと、組み込みルールでフラグなしにビルドされる。4章 B）。
  - 変更の後は、クリーンビルドと実行をしてからコミットする。5分以上かかる実行はバックグラウンドで行う。

## 1. 目的と方針

- **目的**: upstream（ORNL/HeCBench `master`）に、OpenACC 版 `-acc` を追加する PR を出す。
- **方針**: acc ブランチと master の差分は「`-acc` ディレクトリと、それに最低限必要なもの」だけにする。
- main ブランチは近く削除するので、比較の対象にも作業の対象にもしない。

決定済みのこと:

| 項目 | 決定 | コミット・タグ |
|---|---|---|
| `src2/`, `status2/` | acc から削除。タグで保存 | `82329bd55`, タグ `archive/src2-final-20261109`（タグは `3e0a8367a` を指す） |
| `-omp_nvc` | acc から削除（`-omp` のコピーなので不要） | `9fac85448`（削除前の状態は `4359d4730`） |
| ans-acc, leukocyte-acc, shmembench-acc | 「OpenACC 版は Not yet implemented」として削除 | `73c766130` |
| 最終的なテストのコンパイラ | **nvhpc の最新版 26.11 で行う**（2026-11-25 に決定）。それまでの作業と確認は 26.3 で行っている | — |
| miniFE-acc | 「Not yet implemented」として PR から外す（2026-11-30 に決定）。omp 版からコピーした CMakeLists.txt と LICENSE しかなく、ソースも Makefile もなかった | `15ed8b540`（削除前の状態は `527772c66`） |
| blas-gemm-acc | 「Not yet implemented」として PR から外す（2026-11-30 に決定）。Intel 専用の omp 版（MKL の `omp dispatch`）を写しただけで、NVIDIA の環境では動かない。書き直すなら cuBLAS を `acc host_data use_device` で呼ぶ新しい移植になる | `aa8875353`（削除前の状態は `393d87c7b`） |
| heartwall-acc | 「Not yet implemented」として PR から外す（2026-11-26 に決定）。`main.cpp` に OpenACC の指示文がなく、`kernel/`, `util/` が一度も追加されていない | `1127101fe`（削除前の状態は `13dbbb84c`） |
| 4章 A のうちビルドできない73件と binomial（計74件） | 「Not yet implemented」として PR から外す（2026-11-19 に決定）。書き直しは後の別 PR で行う | `27d343993`（削除前の状態は `9e1d5df4f`） |
| `src/include/*-NVIDIA` | **すべて残す**。`-acc` がないベンチマーク向けの約170件も、将来 `-acc` を追加するかもしれないので残す | — |
| `src/include/SDKBitMap.h`, `src/hausdorff-cuda/reference.h` | `#if defined(_OPENACC)` の追加だけ。`-acc` に必要なので残す | PR #3 |

## 2. これまでの作業（PR #3 マージ後、`f1902eb1a` 以降）

```
74cfca2e3 [pnpoly-acc] port the data clauses and work around two nvc++ issues
d0872d728 [linearprobing-acc] port the data clauses, kernels and atomic compare to OpenACC
fee77cfb4 [kalman-acc] use OpenACC data clauses and map each series to one thread
461e892a1 [lci-acc] build with the OpenACC flags and fix the gang clause
8337638ae [ecdh-acc] mark the device functions with acc routine seq
9f64bc3dd [debayer-acc] mark the device functions with acc routine seq
60c3f042b [complex-acc] mark the device functions with acc routine seq
25141f5d3 [chacha20-acc] mark the device functions with acc routine seq
36717dadd Update ACC_WORK_STATUS.md after fixing the host-only OpenMP remnants (temporary; remove before the upstream PR)
613079143 [su3-acc] drop the unused omp.h include
b4adbd3d0 [rsc-acc] drop the unused omp.h includes
f942cf05d [rsbench-acc] time with clock_gettime instead of omp_get_wtime
1520707d9 [myocyte-acc] drop the unused omp.h include
1b9967d3c [mr-acc] use OpenACC data clauses and fix the atomic updates
40a2fc25a [backprop-acc] restore the host OpenMP pragmas in the #ifdef OPEN blocks
e7b77358c Update ACC_WORK_STATUS.md with the GPU check results (temporary; remove before the upstream PR)
c3d7ba4c4 [diamond-acc] map each sequence to one thread and use the upstream input
0535bfd62 [lr-acc] read the assets from lr-sycl like the OpenMP version
e9395c364 [sad-acc] extract data.tar.gz at build time like the other ports
c30419011 [diamond-acc] fix the data clauses and the host CPU loop pragma
e9e40fca5 [divergence-acc] read input.txt from divergence-cuda
f97c6388d [hausdorff-acc] keep the point coordinates in registers
6d4a47984 [pathfinder-acc] launch the pyramid kernels asynchronously
ae3af0359 Add ACC_WORK_STATUS.md (temporary hand-off notes; remove before the upstream PR)
73c766130 Remove ans-acc, leukocyte-acc and shmembench-acc (not yet implemented)
9fac85448 Remove the -omp_nvc ports
4359d4730 [pathfinder-acc] fix the launch geometry and verify results against a host checker
c2df6b098 [stencil1d-acc] keep warmup launches out of the timed loop
8fc7afa2e [gamma-correction-acc] reuse the image utilities; validate the user-input values; ...
cb5cea630 [sw4ck-acc] exit cleanly when the input is missing and run every case in the file
acd6a1d76 [bitonic-sort-acc] reduce kernel launches and verify results against std::sort
0b50eecba [hausdorff-acc] fail verification when the distance reset is set only once
afe12889b [lr-acc] validate the parallelized regression against the iterative one
b0c4179cb [sad-acc] verify the SAD array against a host reference
f39575303 [dct8x8-acc] include <stddef.h> for size_t
aa8acef40 [ccs-acc] index s_vect writes with MAXSAMPLE to match the reads
f7d7d449b [cfd-acc] correct the block-length warning
91a550fa1 [sad-acc] skip partial windows and index sad_array by window position
6994c7246 [tqs-acc] fix out-of-bounds task queue access
ddd4f1447 [divergence-acc] drop unused vectorization pragma macros
d8a8840c8 [fpdc-acc] address uninitialised variable warning
3d2b480a9 [ising-acc] prefer strrchr() to rindex()
9ae8ebb2a [mis-acc] validate an input graph with more constraints
23cea92b7 [gc-acc] validate undirected graph inputs
2ac3450a7 [bn-acc] initialize LG[0] and parent like the other ports
8660fae8d [b+tree-acc] keep print_leaves walking when verbose output is off
7f9643574 [su3-acc] align site on the struct type
9f904ae79 [hexciton-acc] index ham_imag with both arguments
1f9386ba7 [wsm5] initialize fallc_k and fallc_kp1 to zero in -acc and -omp_nvc
e8a3e305a Merge origin/master (upstream sync) into acc   ← master 8f44ff3e6 をマージ。diamond の unique_ptr 修正を含む
82329bd55 Remove src2/ and status2/ (archived at tag archive/src2-final-20261109)
3e0a8367a Use gang vector in black-scholes-acc and clenergy-acc single-gang loops
```

- `3e0a8367a`: AMB-work ブランチの `-acc_gv` から取り込んだもの。gv のほかの変更は、PR #3 の内容のほうが適切なので取り込まない（比較済み）。
- `e8a3e305a`: master（`8f44ff3e6`）をマージ。git のコンフリクトはなし。master が `diamond-sycl/src/basic/masking.h` を `unique_ptr` に変えたため、diamond-acc の `masking.cpp` も合わせて修正した。
- `9f904ae79`〜`4359d4730`（22コミット）: master が `-omp` などで直したバグや追加した検証を、`-acc` に移植したもの。各コミットのメッセージに、元になった upstream のコミットを書いてある。
  - pathfinder, bitonic-sort, gamma-correction, hausdorff, stencil1d, sw4ck は、master の新しい `-omp` 版をもとに ACC で書き直した。共有メモリの処理は、gang ごとの `private` 配列と、続けて並べた `loop vector` で表している（PR #3 の fwt-acc と同じ書き方）。
- `6d4a47984`〜`c3d7ba4c4`（7コミット）: GPU での確認（3章）で見つかった問題の修正。
- `40a2fc25a`〜`613079143`（6コミット）: 4章 C の修正（2026-11-17）。
- `25141f5d3`〜`74cfca2e3`（8コミット）: 4章 B の修正（2026-11-19）。

## 3. GPU での確認結果（2026-11-10, GB200 / cc100, nvc++ 26.3）

2章の変更を GPU で確認した。**ビルドできるものは、すべて正しい結果になることを確認済み。**

手順:
```bash
module load nvhpc
cd src/<name>-acc
make -f Makefile.NVD clean
make -f Makefile.NVD SM=cc100 run     # GB200 は cc100
cat log.std log.err log.time          # 実行コマンドは src/include/<name>-NVIDIA の COMMAND
```
比較には `-cuda`（`make ARCH=sm_100`）と `-omp`（`make -f Makefile.nvc SM=cc100`）を、同じ引数で実行した。

### 結果（カーネル時間）

| ベンチマーク | acc | cuda | omp | 判定 |
|---|---|---|---|---|
| pathfinder | 0.042s（修正前 0.159s） | 0.042s | 0.418s | PASS |
| bitonic-sort | 20.8ms | 25.5ms | 203ms | PASS |
| gamma-correction | 0.56ms | 0.46ms | 0.52ms | PASS |
| hausdorff | 8.8ms（修正前 27.2ms） | 7.0ms | 8.9ms | PASS |
| stencil1d | 1.66ms | 2.09ms | 9.21ms | PASS |
| sw4ck | 1.47 / 6.53ms | 1.21 / 5.40ms | 15.5 / 284ms | 誤差は omp と同じ程度 |
| black-scholes | 0.76ms | 0.70ms | 2.85ms | 出力の合計が omp と一致。gang の修正の効果を確認 |
| clenergy | 2.42ms/回 | 1.59ms/回 | 2.57ms/回 | 出力が omp・cuda と一致 |
| wsm5 | 290ms | 303ms | 310ms | チェックサムが omp と一致 |
| divergence | — | — | — | 修正後、omp と同じ値 |
| ccs | 10.9ms | — | 15.6ms | `Output.txt` が omp と完全に一致 |
| b+tree | 113µs | — | 1201µs | `output.txt` が omp と完全に一致 |
| cfd | 0.21s | — | 0.55s | 出力3ファイルが omp と完全に一致 |
| diamond | 2.60s | — | 2.73s | 検証エラー0件。`long_cur.m8` が omp と完全に一致 |
| sad, lr, su3, ising | — | — | — | PASS / SUCCESS |
| mis | — | — | — | 検証エラーなし（時間の表示は下記の注意を参照） |
| hexciton, bn, gc, tqs, fpdc, dct8x8 | — | — | — | 予想どおりビルドエラー（OpenMP の名残。4章 A） |

- 実行時間（real）が長いもの（gamma-correction 約110秒、hausdorff 約60秒、pathfinder 約30秒）は、ホスト側で逐次に検証しているため。GPU の問題ではない。

### この確認で直したもの（7コミット）
- **pathfinder**：10000回のカーネル起動のたびにホストと同期していた。`async(1)` を付け、最後に `wait(1)` を入れた。
- **hausdorff**：`float2` の点がローカルメモリに置かれていた。スカラーに分けて計算するようにした。
- **divergence**：`divergence-acc` に `input.txt` がなく、CPU・GPU ともに NaN になっていた。`../divergence-cuda/input.txt` を読むようにした。
- **diamond**：
  - `masking.cpp` の誤った2つの pragma を直した。データ句は `copy`/`copyin` にし、ホスト側の CPU 基準ループは omp 版と同じ `omp parallel for` に戻した。
  - マスク処理のループが gang だけになっていて、作業配列が共有メモリに置かれて競合し、約2250件の検証エラーが出ていた。`gang vector` に直した。
  - 入力を、外部の gerbil データから、omp と同じ DVC のデータ（`diamond-sycl/long.fastq.gz`）に変えた。
- **sad**：upstream `2c09431bc` を移植した。リポジトリに入っていた `bitmap_image.hpp` のコピーを削除し、ビルド時に `sad-cuda/data.tar.gz` を展開するようにした。それまでは、存在しないファイルに依存していたため、make の組み込みルールで CFLAGS なしにビルドされて失敗していた。
- **lr**：アセットを、omp と同じ `../lr-sycl/assets/` から読むようにした。

### 入力データ
- dvc はこのマシンに入っていない。確認には、scratchpad の venv に `pip install 'dvc[s3]'` で入れたものを使った。
- 取得したもの: `src/sad-cuda/data.tar.gz`, `src/ccs-cuda/data.tar.gz`, `src/lr-sycl/assets.tar.gz`, `src/data/b+tree/b+tree.tar.bz`, `src/data/cfd/cfd.tar.bz`, `src/diamond-sycl/data.tar.bz`（658MB）。
- 展開は、CMake の `UNZIPFILE` と同じく、アーカイブがあるディレクトリで `tar x` した。sad だけは Makefile が自動で展開する。

### 注意
- **mis**：`compute time: 0.000000 s` と表示される。ループ回数は100で固定なのに、時間を `repeat`（100000）で割っているため。upstream の mis-omp にも同じ不具合があり、acc 版はそれに合わせた状態（直していない）。
- **diamond-acc と diamond-omp** は、同じ `../diamond-sycl/src/*.o` にオブジェクトを出力する。並べてビルドすると互いに壊れるので、順番にクリーンビルドすること。
- `run_mem` ターゲットは `../scripts/m.sh` を呼ぶが、このファイルは `src/scripts/` にない（使わなければ問題ない）。

## 4. 未解決の課題：`-acc` に残る OpenMP の名残

`-acc` 322件を調べた結果、Makefile.NVD がビルドするコードに OpenMP の名残があるものが **96件** あった（コメント、`#if 0` の中、ビルドされないファイルは除外済み）。
- 名残の種類: CUDA 風のカーネル（`#pragma acc parallel teams num_teams() thread_limit()` の中に `#pragma omp parallel`、`omp_get_thread_num()`、`omp_get_team_num()`、`#pragma omp barrier`）、`#pragma acc data to:/from:` や `map(...)` のような OpenMP の書き方のデータ句、`#pragma omp declare target`、置換に失敗した存在しない関数（`omp_get_vector()`、`omp_get_gang()`）など。
- main ブランチ時代の status2（`archive/src2-final-20261109:status2/results_memory.md`）で ACC 版が build err/exe err だった82件のうち、78件がこの96件に含まれる。残りの4件は ans, leukocyte, shmembench（削除済み）と heartwall（名残以外が原因。未調査）。
- status2 で「正常」だったのに名残があるものは、`-mp=gpu` 付きでビルドしていたので OpenMP として通っていたと見られる。PR #3 などで `-acc=gpu` に変えると、通らなくなる可能性がある。

### 全件ビルドの結果（2026-11-19）

全322件を、OpenMP なし（`-mp=*` を `-acc=*` に置き換えた一時的な Makefile）でビルドした（実行はしない）。失敗したものは、通常の Makefile.NVD でも試した。

| 結果 | 件数 |
|---|---|
| OpenMP なしで通る | 205 |
| `-mp=gpu` があるときだけ通る | 34 |
| どちらでも通らない | 80 |
| Makefile.NVD がない（binomial, blas-gemm, miniFE） | 3 |

- **A の77件**: 73件がどちらでも通らない。通るのは deredundancy, openmp, winograd の3件だけで、残りの1件は Makefile.NVD のない binomial。最初の分類は、A についてはおおむね正しかった。
- **`-mp=gpu` があるときだけ通る34件**:
  - 31件が "Could not find allocated-variable index for symbol"。関数の引数のポインタを、データ句なしでカーネルの中で使っている（呼び出し元の `acc data` にある配列）。OpenACC としては正しいコードで、nvc++ 26.3 が OpenMP を無効にしたときだけ失敗する（`-std` や `-Minfo` の有無には関係しない）。`default(present)` で回避できる（kalman, linearprobing で確認済み）。対象: adamw atomicPerf boxfilter bwt car channelShuffle eigenvalue face flip ga glu grrt heat2d hogbom hypterm ising iso2dfd keccaktreehash lif lsqt mask md memtest permute perplexity resize scatterAdd surfel tonemapping vol2col wsm5
  - haversine: `../haversine-cuda/distance.h` が `sycl/sycl.hpp` を include している。
  - rainflow: `../rainflow-cuda/reference.h` の `double3` が未定義。
  - kmeans: `rmse.c:79` で "Cannot determine bounds for array"。
  - haversine と rainflow は、cuda 版の共有ヘッダーの `_OPENMP` の分岐に頼っていると見られる（PR #3 の SDKBitMap.h のように `_OPENACC` の分岐が必要かもしれない）。
- **A 以外でどちらでも通らないもの**: upstream のファイル構成の変更に、acc 版が追従していないものと見られる。
  - lud: `stopwatch` が未定義（`-I../lud-cuda/common`）
  - gd: `../gd-cuda/utils.h` で宣言されている `get_time()` の定義をビルドしていない
  - gpp: `gettimeofday` が未定義
  - goulash: `secs_elapsed` が未定義
  - heartwall: omp 版にある `kernel/` と `util/` がない
  - extend2: 依存先の `filelist.txt` がない
- **組み込みルールへの切り替わり**: `-acc` なしでコンパイルされた GPU のコードは、ない（lci は直した。b+tree の timer.c はホスト側のコード）。
- **（調べ終えた 2026-11-30）gang だけのループ**: 今のコードで `-Minfo` が gang だけと報告するループは18件・29か所。そのうち27か所は内側に vector のループがある普通の形（gang ごとに複数のスレッドが働く）。残る2か所は upstream が意図して1スレッドにしているもの: dslash の後ろ向きリンクの作成（`vector_length(1)`、"workgroup size 1"、測定の対象外）、secp256k1（反復1回のループ。omp 版は `num_teams(1) thread_limit(1)`）。**直す必要のあるものはなかった**。以下は当時の記録。
- **gang だけのループの候補**: ソースで gang/vector/worker/seq のどれも指定していない `acc parallel loop` が、202件・493か所ある。そのうち、`-Minfo` で `loop gang /* blockIdx.x */`（gang だけ）と報告されたものが33件:
  - accuracy adamw adjacent aidw amgmk attention bonds bspline-vgh channelSum chi2 dslash face fhd gd haccmk kmeans layout libor lsqt mcmd mdh meanshift multimaterial murmurhash3 nbody page-rank rfs s8n secp256k1 simpleSpmv snake softmax xsbench
  - 同じ領域で、共有メモリに配列が置かれている強い候補は5件。adamw と chi2 は PASS、libor は期待値どおり。meanshift と snake は入力データがなく、確認できなかった。
  - 正しさに問題がなくても、gang の中で1スレッドしか働かないので、性能は落ちている可能性が高い（kalman では gang vector にして 24倍速くなった）。
- **全件ビルドで見つけて直したもの**:
  - grrt, iso2dfd, tridiagonal の `make clean` が、`*.txt` の指定で追跡中の `CMakeLists.txt` を消していた。cuda・omp 版と同じく、ファイル名を個別に書くようにした（`d9fe5ac4b`, `35d096f2f`, `6b26486d0`）。
  - **私のコミット `f97c6388d` で hausdorff のビルドが壊れていた**。`hd()` を使われていないと判断して消したが、`../hausdorff-cuda/reference.h` が使っていた。消した後にビルドし直していなかった。`1dafdedf9` で戻した（8.8 ms、PASS）。教訓: 変更の後は、必ずクリーンビルドと実行をしてからコミットする。

### `prepare_data.sh` の29件（2026-11-26）

`include/*-NVIDIA` の実行コマンドの多くが、src2 の時代の `prepare_data.sh`（今はどこにもない）を呼んでいた。PR に残す `-acc` に関係する29件を直した（ほかの25件は、`-acc` を外したものか、もともと `-acc` がないもの）。

- **方針**: acc 版も最終的には CMake でビルドする。upstream の CMake は、設定のときに各版の CMakeLists.txt の `UNZIPFILE` でデータを展開する（有効にしたモデルに関係なく、全版の CMakeLists.txt を読み込む）。そこで、Makefile.NVD 用の展開の仕組みは作らず、`prepare_data.sh` の呼び出しを外して、入力のパスを upstream の `-omp` 版（＝CMake の展開先）に合わせた。Makefile.NVD を使う間は、データの展開を使う人に任せる（PR の説明に書く）。
- **パスも直したもの**: face（`../face-cuda/`）、lsqt（`../lsqt-cuda/examples/`）、medianfilter（`../medianfilter-sycl/data/`）、mriQ（`../mriQ-cuda/datasets/`）、geodesic（upstream `8060b37bc` を移植し、入力を引数で受け取る）、mcmd（`../mcmd-cuda/dataset` で実行。mcmd-acc にコミットされていた `dataset/`（実行の出力まで含む）を削除）。gd は `../gd-cuda/gisette_scale` のまま（DVC になく、README が gd-cuda で案内している）。
- **確認**: 24個のアーカイブを DVC で取得し、`UNZIPFILE` と同じ場所に展開して（scratchpad の `pd/prep_data.sh`）、29件とも `make run` が最後まで通ることを確かめた。PASS/FAIL を出すものはすべて PASS。geodesic と mcmd は出力が omp と一致（geodesic の「最大誤差 31.0」は omp も同じ）。
- **upstream の CMake でも用意されないデータ**（`UNZIPFILE` がない）: columnarSolver-cuda/data.tar.gz, deredundancy-sycl/testData.tar.gz, henry-cuda/data.tar.gz, snake-cuda/Datasets.tar.gz, tonemapping-sycl/input.tar.gz。ほかに multimaterial（実行するディレクトリの `volfrac.dat`。`multimaterial-cuda/volfrac.dat.tgz`）と gd（外部）。CMake に移っても手で用意する必要がある。
- 実行コマンドの引数の大きさ（mcpr, medianfilter など upstream と違うもの）は変えていない（multimaterial だけは、2026-11-30 に upstream に合わせた。`bdff80815`）。

### ビルドできなかった9件の対応（2026-11-26）

全件ビルドで、どちらのビルドでも通らなかった6件と、`-mp=gpu` があるときだけ通った3件。8件を直し、heartwall は PR から外した。直した8件は、通常のビルドと OpenMP なしのビルドの両方で、ビルドと実行ができることを確認した。

| ベンチマーク | 原因 | 対応（コミット） | 確認 |
|---|---|---|---|
| lud, gd, gpp, goulash | upstream が時間計測を chrono に変えたとき、共有ヘッダー（`../X-cuda/`）から古い関数（`stopwatch`, `get_time()` など）を消したが、acc 版が追従していなかった | upstream の変更（`c6589a71c`, `5f366260f`, `a04e3a290`, `6c899be7f`）を移植（`6af18f876`, `36276c754`, `602c2d435`, `4047eb78f`） | lud は検証で不一致なし、gd と goulash は PASS、gpp は結果が omp と一致 |
| extend2, nn | `filelist.txt` がない | src2 から戻した（`16214140e`, `0757c4c5b`） | 出力が omp と一致 |
| haversine, rainflow | cuda 版の共有ヘッダーが `_OPENMP` のときだけ型を定義していた | PR #3 と同じく `_OPENACC` の分岐を加えた。haversine は入力も upstream と同じ `../geodesic-cuda/locations.txt` に直した（`7f9d6576a`, `e4da713a7`） | haversine は omp と一致、rainflow は PASS |
| kmeans | ホスト側の `omp parallel for` が、誤った OpenACC の指示文に置き換えられていた | upstream と同じ指示文に戻した（`29acd7bfa`） | `OMP_NUM_THREADS=1` で omp と一致 |
| heartwall | OpenACC 版が作られていない（指示文がなく、`kernel/`, `util/` が一度も追加されていない） | PR から外した（`1127101fe`） | — |

- **`.txt` の抜け落ち**: ルートの `.gitignore` に `*.txt` があるため（upstream も同じ。追跡中の `.txt` は `git add -f` で追加されている）、src2 から src へのコピー（`c578731c9`）で `.txt` が抜け落ちていた。src2 と比べて洗い出し、extend2 と nn の `filelist.txt`、**ライセンスの minibude-acc/LICENSE.txt, nbody-acc/License.txt, su3-acc/License.txt**（`2fcbf3b34`）を戻した。omp 版にあって acc 版にないライセンスは、ほかにない（miniFE-acc の README だけ）。
- **入力データ**: gd の gisette_scale は LIBSVM のサイトから、nn, kmeans, haversine は DVC（`data/nn`, `data/kmeans`, `geodesic-sycl/locations.tar.gz`）から取得した（リポジトリには置いていない）。
- **upstream 側の問題**: extend2 は omp 版も "Error:" の不一致を10704行表示する。kmeans は、`rms_err()` の `omp parallel for` に `sum_euclid` の reduction がなく、通常のビルドでは結果が実行ごとに変わる（omp 版も同じ）。kmeans の OpenMP なしのビルドは 92秒かかる（通常は 21秒）。

### `default(present)` の追加（31件）（2026-11-25〜26）

全件ビルドで「`-mp=gpu` があるときだけ通る」と分かった34件のうち、"Could not find allocated-variable index" の31件に `default(present)` を付けた。ベンチマークごとにコミットした（flip `cfd1f6052` 〜 eigenvalue `e5b5db9eb`）。

- **確認の方法**: OpenMP なし（`-acc=gpu` だけ）でビルドできることを確かめたうえで、通常の Makefile.NVD（`-mp=gpu`）で、変更前（HEAD の git worktree）と変更後を同じ引数で実行し、時間・速度以外の出力が同じことを確かめた。通常のビルドの `-Minfo` も比べ、ループの割り当てと `memcpy` への置き換えが変わらないことを確かめた。
- **`default(present)` だけでは済まなかったもの**: カーネルがグローバル変数の配列を使っていると、実行時に "data in PRESENT clause was not found" になる。adamw（量子化の表）と grrt（`K2_tab`）は、その配列を `copyin(...)` で明示して直した。
- **入力データ**: face, hogbom, lsqt, tonemapping は DVC のデータが必要だった（`prepare_data.sh` がないので、比較用の worktree の中に手で展開した）。置き場所: face は `face-cuda/dataset.tar.gz` を実行するディレクトリ（face-acc）に、hogbom は `hogbom-cuda/data.tar.bz` を hogbom-cuda に、tonemapping は `tonemapping-sycl/input.tar.gz` を tonemapping-sycl に、lsqt は `lsqt-cuda/examples.tar.gz` を lsqt-hip と lsqt-cuda の両方に展開する（acc 版の実行コマンドは `../lsqt-hip/examples/input.txt` を読み、その中で `../lsqt-cuda/examples/...` を参照している）。
- **もともとの不具合（変更前から同じ）**: boxfilter は FAIL。eigenvalue は `-O2` 以上でビルドすると止まる（`-O1` なら PASS。eigenvalue-omp は `-O3` で PASS）。
- **重要な発見（2026-11-25）: OpenMP なしのビルドの性能**: nvc++ 26.3 は `-mp=gpu` の有無でコード生成そのものが変わる。OpenMP なし（`-acc=gpu` だけ）のビルドは、`default(present)` でビルドできるようになっても、大幅に遅くなることがある。
  - car: 外側の collapse(4) のループが `gang, vector(256)` から `gang` だけになり、内側が `vector(256)` になった。カーネル 0.0047s → 0.94s（200倍）。RMSE も 0.100244 → 0.100481 と変わった（和の順番が変わったためと見られる）。
  - channelShuffle: ループの割り当ては同じだが、OpenMP なしのときだけ、カーネルの中のループが "Recognized memory copy idiom"（`memcpy` への置き換え）になり、実行が15分近く終わらない（通常のビルドでは各カーネル 0.02〜0.04 ms）。
  - そのため、**Makefile.NVD を `-acc=gpu` にそろえるのは、今の nvc++ では勧められない**。`default(present)` の追加は、通常のビルド（`-mp=gpu`）で結果が変わらないことを確認したうえでコミットする。

### A. カーネルの書き直しが必要（77件・263カーネル）：**74件を PR から外した**（2026-11-19, `27d343993`）

全件ビルドで、73件が `-mp=gpu` があってもビルドできないことを確認したので、binomial（Makefile.NVD なし）と合わせて74件を「Not yet implemented」として外した。OpenMP なしでビルドできた deredundancy, openmp, winograd の3件は残した（ただし名残がある）。以下は、外す前の記録。

gang のループと `loop vector` で組み直し、`barrier` で区切られた部分は別々の vector ループに分ける必要がある。括弧内はカーネル数（`acc parallel teams` の数）。

adv(1) aes(2) aop(5) assert(2) asta(1) axhelm(2) binomial(1) bn(1) cm(3) cmp(2) convolutionSeparable(2) crs(20) d2q9-bgk(1) dct8x8(2) ddbp(8) deredundancy(1) dxtc2(1) expdist(1) fdtd3d(1) fft(2) filter(1) fpc(2) fpdc(1) frna(10) gc(2) gmm(10) grep(1) hexciton(9) histogram(0) hybridsort(6) lanczos(3) langford(1) lavaMD(1) lda(1) ldpc(4) lid-driven-cavity(11) match(10) merge(2) metropolis(4) morphology(2) nms(2) ntt(1) nw(2) openmp(0) p4(1) particlefilter(3) particles(9) permutate(0) pns(2) prna(8) qtclustering(4) quicksort(2) radixsort(6) randomAccess(1) reaction(6) recursiveGaussian(3) rng-wallace(1) s3d(27) scan(2) scan2(3) slu(6) sobol(1) softmax-online(2) sort(3) split(1) sptrsv(1) srad(1) tqs(1) tridiagonal(8) tsa(1) tsp(1) vmc(5) wedford(1) winograd(0) wlcpow(1) xlqc(4) zmddft(3)

- カーネル数 0 の histogram, openmp, permutate, winograd は、`teams` はないが `#pragma omp parallel` や `omp_get_*()` などが残っているもの。
- status2 で正常だったもの: deredundancy, openmp, winograd。記載がないもの: binomial。ほかはすべて build err。

### B. pragma の置き換えで直る（12件）：**8件完了、残り2件**（2026-11-19）

数え直し（OpenMP なし、つまり `-mp=gpu` を `-acc=gpu` に置き換えた一時的な Makefile で、実際にビルドして実行した）の結果と対応:

| ベンチマーク | 実際の状況 | 対応（コミット） | 結果 |
|---|---|---|---|
| chacha20, complex, debayer, ecdh | `omp declare target` が残っていた（nvc++ は自動でデバイス向けにするので動いていた） | 関数ごとの `acc routine seq` に置き換えた（`25141f5d3`, `60c3f042b`, `9f64bc3dd`, `8337638ae`） | PASS（debayer はチェックサムが omp と一致） |
| lci | Makefile.NVD の依存先 `tables.h` が存在せず、組み込みルールで `-acc` なしにビルドされていた（**CPU で実行されていた**）。依存先を直すと `gang(1)` がエラーになった | 依存先を `../lci-cuda/tables.h` に直し（Makefile も）、`gang vector num_gangs(1) vector_length(96)` にした。routine も置き換えた（`461e892a1`） | `-DDUMP` の出力が CPU のビルドと一致 |
| kalman | OpenMP の書き方のデータ句で、ビルドできなかった | `copyin/create`、`update self` に直した。カーネルを `gang vector` にした（gang だけだと作業配列が共有メモリに置かれ、内側のループが vector に割り当てられていた。カーネル 1.9s → 0.08s）。OpenMP なしでもビルドできるよう `default(present)` を付けた（`fee77cfb4`） | **FAIL のまま**（下記） |
| linearprobing | データ句と `num_teams/thread_limit` が OpenMP の書き方。OpenACC にない `acc atomic compare capture` を使っていた | `copyin/create`、`update device/self`、`gang vector num_gangs/vector_length` に直した。compare-and-swap は C++20 の `std::atomic_ref::compare_exchange_strong` にした（`-std=c++20`）。`default(present)` も付けた（`d0872d728`） | PASS |
| pnpoly | OpenMP の書き方のデータ句で、ビルドできなかった | `copyin/copyout` に直し、カーネルを `gang vector` にし、範囲を明示した `present` を付けた。nvc++ の不具合を2つ回避した（下記）（`74cfca2e3`） | PASS。チェックサムが multicore のビルドとホストでの検算に一致 |
| diamond | — | **修正済み**（`c30419011`, `c3d7ba4c4`） | — |
| lulesh | 名残（18件の `acc target update host`）は、すべて `#ifdef VERIFY`（既定はオフ）の中で、使われない | 変更なし | **結果が誤っている**（下記。名残とは無関係） |
| multimaterial | `omp_get_wtime` は `#ifdef DEBUG` の中、`omp simd` は CPU で実行する基準の実装（upstream と同じ） | 変更なし | 2000×2000 で All tests passed（下記） |
| blas-gemm | Makefile.NVD がない。MKL 向けの `omp dispatch` を使っている | **PR から外した**（`aa8875353`、2026-11-30） | — |

kalman の FAIL について:
- 予測値が1億程度まで膨らむのに、upstream の reference（`kalman-cuda/reference.h`）は絶対誤差 1e-3 で判定している。kalman-cuda も8回中7回 FAIL する。acc 版の相対誤差は 1e-6 未満（n_diff=0 で 2.4e-8）で、`-gpu=nofma` にしてもほぼ変わらない。判定は upstream の共有コードなので変えていない。

この作業で分かった、ほかにも当てはまりそうなこと:
- **gang だけのループの競合**：外側のループに `gang vector` を書かないと、nvc++ は内側にループがあるときに gang だけを割り当てる。すると、反復ごとの作業配列が gang の共有メモリに置かれ、内側のループが vector に割り当てられて競合する（diamond, kalman, pnpoly で発生）。`-Minfo` で `CUDA shared memory used for ...` と `loop gang /* blockIdx.x */` が出ていたら疑う。ほかの `-acc` にも残っている可能性がある。
- **組み込みルールへの切り替わり**：パターンルールの依存先が存在しないと、make は組み込みルールで CFLAGS なしにビルドする（sad, lci で発生）。全322件を `make -n` で調べた結果、`-acc` なしでビルドされていた GPU のコードは lci だけ。extend2, heartwall, lavaMD, srad は依存先がなく、make が始まらない。
- **nvc++ 26.3 の不具合**（pnpoly で回避）：ループの増分の式の `k = j++` が変換に失敗する。`pnpoly_base` の `c = !c` が `-O2` 以上で誤ってコンパイルされる（`c ^= 1` で回避）。
- **compare-and-swap**：nvc++ の OpenACC では、`__atomic_compare_exchange_n` が逐次実行になり、結果も誤る。`std::atomic_ref` は使えるが、`compare_exchange_strong` の戻り値を使わないと、デバイス向けのコンストラクタが作られずエラーになる。
- **`-mp=gpu` なしで出るエラー**：関数の引数のポインタを、データ句なしでカーネルの中で使うと、`-acc=gpu` だけのとき "Could not find allocated-variable index" になる（kalman, linearprobing）。`default(present)` で直る。

### C. ホスト側だけの名残（7件）：**完了**（2026-11-17）

調べ直すと、実際の状況は次のとおりだった。7件とも、`-mp=gpu` を `-acc=gpu` に置き換えた一時的な Makefile（OpenMP なし）でビルドでき、実行して結果を確認した。

| ベンチマーク | 実際の状況 | 対応 | 結果 |
|---|---|---|---|
| backprop | `#ifdef OPEN`（未定義でビルドされない）の中で、`omp parallel for` が誤って `acc loop ... schedule(static)` に置き換えられていた。このブロックは cuda・omp 版にもある upstream 共通のホスト側コード | ほかの版と同じ `omp parallel for` に戻した（`40a2fc25a`） | PASS |
| mr | `acc parallel data map(...)`、`acc update to/from` が残っていた。また、`acc atomic update` の式の中で関数を呼んでいて、もともとビルドできなかった | `acc data copyin/create`、`update device/self` に直し、関数の結果をローカル変数に入れてから atomic で加えるようにした（`1b9967d3c`） | PASS（初めてビルドが通った） |
| rsbench | `rsbench.h` に `#define OPENMP` があり、`omp_get_wtime()` を実際に使っていた | `clock_gettime(CLOCK_MONOTONIC)` に置き換えた（ソースが .c なので chrono ではなくこれにした）。表示も「OpenACC Init」に直した（`f942cf05d`） | Valid |
| myocyte, rsc, su3 | 使っていない `#include <omp.h>` があった | 削除した（`1520707d9`, `b4adbd3d0`, `613079143`） | rsc：Test Passed、su3：SUCCESS、myocyte：5章を参照 |
| simplemoc | `OPENMP` が未定義なので、OpenMP のコードは使われていない。cuda 版と同じ書き方 | 変更なし | 動作を確認 |

- 当初の分類（Mac 上のスクリプト）は `_OPENMP` だけを未定義として扱っていたため、`OPEN` や `OPENMP` のような独自のマクロで囲まれた、ビルドされないコードも「名残」として数えていた。A と B の件数にも、同じように数えすぎているものがあるかもしれない。

### `-mp=gpu` について（GPU マシンで確認）
Makefile.NVD の約250件が `-mp=gpu` を指定している（`-acc=gpu` は約60件）。多くは `CC = nvc++ -acc` も指定しているので、OpenACC と OpenMP のオフロードが両方とも有効になり、OpenMP の名残があってもビルドが通ってしまう。名残をなくした後に、`-acc=gpu` にそろえるかを決める必要がある。

### 決める必要があること
1. B は8件を直した（2026-11-19）。残りは lulesh（結果が誤っている。名残とは無関係）と blas-gemm（書き直しが必要）。C の7件は完了。
2. A の77件の扱い:
   - (a) ans などと同じく「Not yet implemented」として PR から外す（ディレクトリを削除）
   - (b) 書き直す（263カーネル分。1カーネルのものから順に、など）
   - (c) 両方：まず (a) で PR を出し、書き直しは後の別 PR にする

## 5. そのほかの未解決の課題

2026-11-30 に整理した。直したもの、PR から外したもの、8章に移したものは、末尾の「片付いた項目」に1行ずつ残した。

- **（調べ終えた 2026-11-30。コードは変えない）boxfilter-acc の `-O0`/`-O1`**: OpenACC なし（ホストで逐次）ならどのレベルでも PASS、`-O2` 以上は GPU も multicore も PASS。`-O0`/`-O1` の失敗は2つに分かれる。(a) GPU（26.3 のみ。26.11 は PASS）: 行の方向は正しく、列の方向のカーネルが誤る。(b) multicore（26.3, 26.11）: 行の方向のカーネルで、約0.1〜1%の画素の1成分が1ずれ、数は実行ごとに変わる（作業用の配列 `uc4LocalData` から別の値を読んでいる）。宣言を gang のループの中に移す、`private(uc4LocalData)`、内側のループを `seq` にする、のどれでも直らない。コードは OpenACC として正しいので、**NVIDIA への報告の候補**（multicore の低い最適化で gang ごとの局所配列が分かれない疑い）。既定は GPU の `-O3` なので優先度は低い。
- **simplemoc**: カーネル時間が約220秒、実行全体で約5分かかる（コードは変えていない）。

### 片付いた項目

- 通常の Makefile（icpx 向け）と Makefile.NVD: `Makefile.nvc` だけにした（`9b1d22d64`, `23f2bcf70`）。
- CMake: `MODEL acc` で245件を登録した（`ec5c4f0ee`, `48d19eb07`）。
- Makefile.NVD がなかった binomial, blas-gemm, miniFE: どれも PR から外した（1章の表）。
- heartwall（build err）, dct8x8（カーネルの中の `omp_get_thread_num()`）: PR から外した（1章の表、4章 A）。
- myocyte-acc の出力が `nan`: 直した（`c9f44bf30`, `f0b34e101`）。upstream の問題は 8.9。
- eigenvalue-acc が `-O2` 以上で止まる: 回避した（`4422219d7`）。nvc++ の問題は 7.3。
- lulesh-acc の結果の誤り: 直した（`50172b606`）。
- multimaterial の実行コマンドが大きすぎた（6000×6000 で約66GB 以上）: upstream の run ターゲットと同じ 2000×2000 の6回に直した（`bdff80815`。6回とも PASS、23秒、最大 8.5GB）。入力 `volfrac.dat` は `multimaterial-cuda/volfrac.dat.tgz` を実行するディレクトリに展開する必要がある。
- upstream の Makefile.nvc の誤り（myocyte-omp, eigenvalue-omp, lci-omp）: 8.2。
- kalman-omp の異常終了（系列数 100000）: 8.1 の「関連」。pnpoly-omp のチェックサム: 8.5。
- `prepare_data.sh` を呼んでいた実行コマンド: PR に残す29件を直した（4章の「`prepare_data.sh` の29件」）。残る `include/*-NVIDIA` の呼び出しは、PR から外した版のものと、kmeans・urng のコメント行だけ。

## 6. 参考

- 保存してあるもの: `src2/`、`status2/` → タグ `archive/src2-final-20261109`。`-omp_nvc` → `4359d4730`。削除した3件 → `9fac85448`。
  - 取り出し方の例: `git worktree add ../hecbench-src2 archive/src2-final-20261109`
- 関連ブランチ: `AMB-work`（`src3/` に `-acc_gv` 版がある。上の比較で、取り込むものは black-scholes と clenergy だけと判断済み）。
- 3章の確認には、scratchpad に書いた一時的なスクリプトを使った（ベンチマークごとに clean、build、run を行い、`log.*` を集めるもの）。リポジトリには入っていない。
- 4章の分類は、Mac 上のスクリプトで出したもの（コメントを除き、`unifdef -k -D_OPENACC -U_OPENMP` で使われない分岐を取り除き、Makefile.NVD がビルドするソースとそこから `#include` されるファイルだけを対象にした）。スクリプトはリポジトリに入っていない。必要なら作り直す。

## 7. NVIDIA への報告事項（nvc++ の不具合）

ユーザーの指示で記録する（2026-11-30、7.6〜7.8 は 2026-12-01）。7.1〜7.5、7.7、7.8 は nvc++ 26.3 と 26.11、7.6 は 26.11 だけで起きることを確認した（aarch64, GB200, `-gpu=cc100`）。7.8 は優先度が低い（既定でない multicore の低い最適化だけで起きる）。報告するときは、ベンチマークから取り出した小さな再現コードを添える。

### 7.1 `std::atomic_ref` の `compare_exchange_strong` の戻り値を使わないと、OpenACC の計算領域でエラーになる

- **症状**: OpenACC の計算領域の中で `std::atomic_ref<uint32_t>(x).compare_exchange_strong(expected, desired);` と書き、戻り値を使わないと、`NVC++-S-1061-Procedures called in a compute region must have acc routine information - std::atomic_ref<unsigned int>::atomic_ref(unsigned int&)` になる。戻り値を変数に入れる（`bool ok = ...`）と、ビルドでき、正しく動く。
- **条件**: `-std=c++20`。`-acc=gpu` だけでも `-mp=gpu` ありでも同じ。カーネルが `main` の中にあっても、別の関数にあっても同じ。
- **期待する動作**: 戻り値を使うかどうかに関係なく、ビルドできること。
- **回避策**: 戻り値を使う（linearprobing-acc `d0872d728`）。
- **関連**: OpenACC には `atomic compare` がない。`__atomic_compare_exchange_n` は、計算領域の中で使うとループが逐次実行になり（"Loop without integer trip count will be executed in sequential mode"）、結果も誤る（26.3 で確認）。
- **再現の手がかり**: `#pragma acc parallel loop gang vector copy(tab[0:S])` の中で `uint32_t prev = 0xffffffffu; std::atomic_ref<uint32_t>(tab[slot]).compare_exchange_strong(prev, key);` とするだけで起きる（scratchpad で確認した例: `t6.cpp` 相当）。

### 7.2 OpenMP を有効にしないと、関数の引数のポインタを使うカーネルの変換に失敗する（"Could not find allocated-variable index"）

- **症状**: 関数の引数で受け取ったポインタを、データ句なしで計算領域の中で使う（データは呼び出し元の `acc data` が確保している）と、`-acc=gpu` だけのビルドで `NVC++-S-0155-Compiler failed to translate accelerator region (see -Minfo messages): Could not find allocated-variable index for symbol - <ポインタ名>` になる。同じコードを `-mp=gpu` も付けてビルドすると通り、`-Minfo` では `Generating implicit copyin(p[:]) [if not already present]` になる。
- **条件**: `-acc=gpu` だけ（OpenMP なし）。CPU 向けの `-mp`（`-mp=gpu` でなく）を付けるだけでも通る（26.11 で car, flip, channelShuffle の `default(present)` 前の版で確認、2026-12-01）。OpenACC の計算領域の変換が、OpenMP の有効・無効で変わっている。`-std` や `-Minfo` の有無には関係しない。全322件のビルドで、31件のベンチマークがこれで失敗した（4章「全件ビルドの結果」）。
- **期待する動作**: OpenMP の有無に関係なく、長さの分からないポインタについて暗黙のデータ転送（"if not already present"）が作られ、ビルドできること。
- **回避策**: カーネルに `default(present)` を付ける（31件。例: flip-acc `cfd1f6052`）。ただし、カーネルがデータ領域にないグローバル配列を使う場合は、その配列を `copyin(...)` で明示する必要がある（adamw, grrt）。
- **再現の手がかり**: flip-acc の `default(present)` を付ける前の `main.cpp`（`cfd1f6052^`）を `nvc++ -acc=gpu -gpu=cc100 -O3 -I../flip-cuda -c main.cpp` でコンパイルすると、`in_tensor` で起きる。
- **関連して見つかったこと**: OpenMP なしのビルドでは、コード生成そのものが変わり、大幅に遅くなる場合がある（car が200倍、channelShuffle はカーネルの中のループが `memcpy` に置き換えられて終わらない。26.3 で確認。4章の `default(present)` の節）。26.11 では car は直っている（3通りとも 0.0047 s）が、channelShuffle は OpenMP なしでは26.11 でも終わらない。どちらも `-mp`（CPU 向け）で `-mp=gpu` と同じ速さになる。

### 7.3 `-O2` 以上で、OpenACC のカーネルの `while` ループが終わらなくなる（誤ったコンパイル）

- **症状**: eigenvalue-acc の `recalculateEigenIntervals()`（`kernels.cpp`）の先頭の次のループが、`-O2` 以上でコンパイルすると終わらない。入力（`numEigenIntervals` の値）は `-O1` のときとまったく同じで、合計は `width` に一致している（各繰り返しで値を表示して確認した）。
  ```cpp
  uint index = 0;
  while(currentIndex >= numEigenIntervals[index])   // numEigenIntervals: const uint *__restrict
  {
    currentIndex -= numEigenIntervals[index];
    ++index;
  }
  ```
- **条件**: `#pragma acc parallel loop vector_length(256) default(present)` の中。`-O2`, `-O3` で起き、`-O1` では起きない。`-acc=gpu` でも、`-acc=multicore` に `-mp=gpu` を加えた場合でも起きる。`-Kieee`, `-gpu=nofma`, `-Mnoinline`, `-Mnofprelaxed` では直らない。OpenACC なしのビルドや、同じ本文の eigenvalue-omp（`-mp=gpu -O3`）では起きない。
- **期待する動作**: `-O1` と同じくループが終わること。ソースに未定義動作はない（範囲外の読み込みはなく、`uint` は符号なしでオーバーフローが定義されている。`__restrict` の約束も守られている。各スレッドは読むだけ）。
- **回避策**: 個数をいったんローカル変数に読む（`uint cnt = numEigenIntervals[index]; while (currentIndex >= cnt) { currentIndex -= cnt; ++index; cnt = numEigenIntervals[index]; }`）。`index < width` の条件を足す、`for` と `break` にする、でも直る（eigenvalue-acc `4422219d7`）。
- **再現の手がかり**: `4422219d7^` の eigenvalue-acc を `nvc++ -acc=gpu -gpu=cc100 -O3` でビルドし、`./main 16 1` を実行すると終わらない（`-O1` なら PASS）。生成コードは未確認（`-acc=multicore -mp=gpu` でも再現するので、CPU 向けのアセンブリで調べられる）。

### 7.4 `-O2` 以上で、OpenACC のカーネルの `c = !c` が誤った結果になる（誤ったコンパイル）

- **症状**: pnpoly-acc の `pnpoly_base()`（`kernel.h`、多角形の点の内外判定）で、交差のたびに `c = !c;` で `int c` を反転させるループが、`-O2` 以上で誤った結果を出す（26.3 では、基準の結果が先頭20万点のうち67868点でホストでの計算と食い違った）。`c ^= 1;` に変えると正しくなる。`c` を配列（`int c[1]`）にしても正しくなる。
- **条件**: `#pragma acc parallel loop gang vector vector_length(256)` の中。`-O1` と `-O0` では起きない。`-acc=multicore` では起きない（26.3 で確認）。ループの書き方を変えたり（`k` をループの外で引き継がない）、`#pragma acc loop seq` を付けたりしても直らない（26.3 で確認）。
- **期待する動作**: `c ^= 1` と同じ結果になること（`c` は 0 か 1）。
- **回避策**: `c ^= 1;` にする（pnpoly-acc `74cfca2e3`）。
- **再現の手がかり**: 今の pnpoly-acc の `kernel.h` の `c ^= 1;` を `c = !c;` に戻し、`nvc++ -acc -mp=gpu -gpu=cc100 -O3 main.cpp` でビルドして `./main 2` を実行すると FAIL（26.11 で確認）。

### 7.5 16バイト境界にそろえた構造体を使うと、OpenACC のカーネルの計算結果が誤る（誤ったコンパイル）

- **症状**: boxfilter-acc の列の方向のカーネル（`BoxFilterGPU()` の後半、`#pragma acc parallel loop vector_length(64)`）で、次の型の局所変数を使って4成分の和を計算すると、`x` の成分だけが正しく、`y` と `z` の成分が誤った（小さい）値になる。全画素が検証で食い違う。
  ```cpp
  typedef struct __attribute__((__aligned__(16)))
  {
    float x; float y; float z; float w;
  } float4;
  ```
  計算には `#pragma acc routine seq` を付けた `rgbaUintToFloat4()`, `operator+=`, `operator-=`, `operator*`, `rgbaFloat4ToUint()` を使っている（`-Minfo` では、これらの局所変数は "Local memory used for ..." になる）。
- **条件**: GPU の `-O3`（`-mp=gpu` あり・なし）で起き、`-O1` では起きない（26.11 で確認）。`-acc=multicore -O3` では起きない。同じカーネルの前半（行の方向のカーネル）の結果は正しく、ホストの計算と一致する。
- **効かなかったこと**（26.3 で確認）: 演算子から `acc routine seq` を外す、`operator+=` / `operator-=` を値で返す形にする、`rgbaUintToFloat4()` を中かっこの初期化や明示的な型変換で書く、`top_color * f4iRadius` を成分ごとに展開する、`firstprivate(fScale)` を明示する。
- **期待する動作**: 16バイトの指定の有無で結果が変わらないこと。この型はデバイスのメモリの配置には使われず、局所変数だけに使われている。
- **回避策**: `__attribute__((__aligned__(16)))` を外す（boxfilter-acc `4a4cb78e5`）。列の方向のカーネルを成分ごとのスカラーで書き直しても直る。
- **再現の手がかり**: `4a4cb78e5^` の boxfilter-acc を既定の Makefile.NVD（`-O3 -mp=gpu`）でビルドし、`./main ../boxfilter-sycl/data/lenaRGB.ppm 100` を実行すると FAIL（最初の食い違いは `10240 00050230 001f0d30`。下位バイトは一致）。
- **関連**: upstream の boxfilter-omp も同じ型の定義を使い、nvc++ で同じ値で FAIL する。ただし omp 版は、指定を外しても `thread_limit(90)` のスレッド数をあてにした書き方のために FAIL するので、別の原因も重なっている。

### 7.6 `-O2` 以上で、添字の中に後置インクリメントがある構造体の要素の読み出しが誤る（誤ったコンパイル、26.11 で新しく発生）

- **症状**: medianfilter-acc の計算のカーネル（`MedianFilterGPU()` の2つ目の `#pragma acc loop vector`）で、3×3 の近傍の画素を、次の形で読んで比較している（`uc4LocalData` は gang ごとの `uchar4` の局所配列で、CUDA の共有メモリに置かれる）。
  ```cpp
  uiHighCount[0] += (fMedianEstimate[0] < uc4LocalData[iLocalPixOffset].x);
  uiHighCount[1] += (fMedianEstimate[1] < uc4LocalData[iLocalPixOffset].y);
  uiHighCount[2] += (fMedianEstimate[2] < uc4LocalData[iLocalPixOffset++].z);
  ```
  26.11 の `-O2` 以上では、後置インクリメントのある `.z`（B の成分）の結果だけが誤り、出力のバイトの 37.58%（すべて B）が食い違う。R と G は正しい。結果は毎回同じ。
- **条件**: 26.11 の `-O2` と `-O3` で起きる。26.11 の `-O1` と 26.3（`-O3` を含む）では起きない。`-mp` の有無によらない。`-Mnounroll`, `-Mnolre`, `-Mnoautoinline`, `-Mnovect`, `-Mnoidiom`, `-Mnofma`, `-gpu=nofma`, `-Mnoinline` のどれを付けても直らない。`uchar4` の `__aligned__(4)` を外しても、gang のループで宣言した変数を vector のループの中で計算し直しても直らない。`-Minfo` は 26.3 と 26.11 でほぼ同じ（26.11 は gang のループの変数を implicit private と報告する）。
- **期待する動作**: 後置インクリメントを別の文に分けた場合と同じ結果になること（同じ文の中で `iLocalPixOffset` を読み書きするのは添字の中の1か所だけで、C++ として定義された動作）。
- **回避策**: `uc4LocalData[iLocalPixOffset].z); iLocalPixOffset++;` と、インクリメントを別の文にする（medianfilter-acc `3c0a708c9`）。速さは変わらない。
- **再現の手がかり**: `3c0a708c9^` の medianfilter-acc を 26.11 で `nvc++ -acc=gpu -mp -gpu=cc100 -O3 -std=c++14 -I. -I../boxfilter-sycl -I../medianfilter-cuda main.cpp ../boxfilter-sycl/shrUtils.cpp ../medianfilter-cuda/MedianFilterHost.cpp` とビルドし、`./a.out ../medianfilter-sycl/data/SierrasRGB.ppm 10` を実行すると FAIL（`37.58(%) of bytes mismatched`）。`-O1` か 26.3 なら PASS。

### 7.7 C++17 でコンパイルすると、`collapse(2)` のカーネルが illegal address で失敗する

- **症状**: hotspot3D-acc（`3D.cpp`）の時間のループの中のカーネル（`#pragma acc parallel loop collapse(2) vector_length(256) async(1) present(tIn,tOut,pIn)`、行と列の2重ループを畳み込み、内側で層の方向に逐次に計算する）が、`-std=c++17` のときだけ実行時に `call to cuLaunchKernel returned error 700 (CUDA_ERROR_ILLEGAL_ADDRESS)` で失敗する。`-std=c++14` では正しく動く（Root-mean-square error 4.009109e-03）。
- **条件**: 26.3 と 26.11、`-O3`、`-mp` の有無によらない。`collapse(2)` を外すと C++17 でも正しく動く。`async(1)` を外す、`vector_length(256)` を外す、`present` を外す、`present` に範囲（`tIn[0:size]` など）を書く、外側のループ変数の名前を変える（内側の `j` が外側の `j` を隠している）、ポインタの入れ替えの `auto` を `float *` にする、のどれでも直らない。`-Minfo=accel` の出力は C++14 と C++17 でまったく同じ。omp 版（`target teams distribute parallel for collapse(2)`）は C++17 でも正しく動く。
- **期待する動作**: C++ の規格によらず同じ結果になること（このコードには C++14 と C++17 で意味の変わる部分は見当たらない）。
- **回避策**: C++14 でコンパイルする（hotspot3D-acc の CMakeLists.txt で `CXX_STANDARD 14`、`48d19eb07`。Makefile.nvc は元から `-std=c++14`）。`collapse(2)` を外しても直るが、性能に影響する可能性がある。
- **再現の手がかり**: hotspot3D-acc を `nvc++ -acc=gpu -gpu=cc100 -O3 -std=c++17 3D.cpp 3D_helper.cpp` でビルドし、`./a.out 512 8 5000 ../data/hotspot3D/power_512x8 ../data/hotspot3D/temp_512x8 output.out` を実行すると失敗（`-std=c++14` なら正常）。入力は `src/data/hotspot3D/hotspot3D.tar.bz`（DVC）を展開したもの。

### 7.8 （優先度低）multicore の `-O0`/`-O1` で、gang ごとの局所配列の値が乱れる

- **症状**: boxfilter-acc の行の方向のカーネル（`BoxFilterGPU()` の前半）は、`#pragma acc parallel num_gangs(numTeams) vector_length(blockSize)` の中で、gang ごとの作業用の配列 `uchar4 uc4LocalData[90]` に入力を読み込み（1つ目の `#pragma acc loop vector`）、それを使って近傍の和を計算する（2つ目の `#pragma acc loop vector`）。`-acc=multicore` の `-O0` と `-O1` では、出力の約0.1〜1%の画素で、1つの成分が1だけずれる。ずれる画素の数は実行ごとに変わる。和は整数の値の和なので丸めの差ではなく、作業用の配列から別の値を読んでいると見られる。
- **条件**: `-acc=multicore` の `-O0` と `-O1`（26.3, 26.11）。`-O2` 以上の multicore、GPU（26.11 は `-O1` も）、OpenACC なしの逐次実行では、正しく動く。
- **効かなかったこと**（26.11 で確認）: 配列の宣言を gang のループの中に移す、`#pragma acc loop gang private(uc4LocalData)` にする、内側の2つのループを `#pragma acc loop seq` にする、`uchar4` の `__aligned__(4)` を外す。
- **期待する動作**: 最適化のレベルによらず、OpenACC なしの逐次実行と同じ結果になること（gang ごとの配列は gang ごとに別々で、競合はない）。
- **回避策**: `-O2` 以上でビルドする。既定のビルド（GPU の `-O3`）には影響しないので、コードは変えていない。
- **再現の手がかり**: boxfilter-acc を `nvc++ -acc=multicore -O1 -std=c++14 -I. -I../boxfilter-sycl main.cpp ../boxfilter-sycl/shrUtils.cpp ../boxfilter-sycl/cmd_arg_reader.cpp ../boxfilter-sycl/reference.cpp` でビルドし、`./a.out ../boxfilter-sycl/data/lenaRGB.ppm 10` を何回か実行すると、毎回 FAIL する（`-O3` なら PASS）。行の方向のカーネルの結果（`uiTmp`）をホストの計算と比べると、食い違う画素の数が実行ごとに変わる。

## 8. upstream（ORNL/HeCBench）への報告事項

**既存の issue との照合（2026-12-02）**: ORNL/HeCBench の issue 147件（未解決12件）と PR 377件を、GitHub の API で取得し、各項目のベンチマーク名などで検索した。**8.1〜8.14 のどれも、同じ内容の issue はなかった**。関連するもの: 8.2 → #82（2024年、myocyte-omp の icpx 向け Makefile の誤り。閉じている。Makefile.nvc の今回の誤りとは別）。8.11 → #140（mixbench の引数を2つにした PR。omp の Makefile.nvc の run が追随していないのが今回の項目）。8.13 → #475/#476（medianfilter の範囲外への書き込み。直ったが、omp 版の FAIL は残る）。8.4 → #112〜#115（boxfilter-cuda のメモリの問題。閉じている。omp 版の FAIL とは別）。8.14 → #507（未解決。sobel, ss, tonemapping, urng などで `dvc pull` が失敗する。原因は GitHub への git の接続の環境と見られていて、aes の run の古いパスには触れていない）。ほかに、未解決の #513（simpleSpmv, groupnorm, dct8x8, matrixT, bscan, lsqt-hip, hungarian-hip のデータ競合）を acc 版で確かめた（2026-12-02）: acc 版があるのは simpleSpmv と lsqt だけで、**どちらも影響を受けない**。simpleSpmv-acc の `vector_mv_csr_parallel` は、cuda 版の warp のシャッフル（全スレッドが `y[m]` に書く）ではなく、`#pragma acc loop vector reduction(+:temp)` で和をとり、`y[i] = temp` をリダクションの後に vector のループの外で1回書く（`-Minfo` で `Generating reduction(+:temp)` を確認）。lsqt-acc の内積（`gpu_find_inner_product_1/2`）も `acc loop reduction(+: ...)` で、hip 版の同期のない共有メモリの warp の和は使っていない。

ユーザーの指示で記録する（2026-11-30）。acc 版の作業の中で見つかった、upstream の他の版（`-cuda`, `-omp` など）や共有のファイルの問題。

### 8.1 kalman: 検証の許容誤差が値の大きさに合っておらず、cuda 版も FAIL する

- **症状**: kalman の検証（共有ファイル `src/kalman-cuda/reference.h`）は、デバイスの予測値の分散 `F_fc` とホストの基準の値を、**絶対誤差 1e-3** で比べている（`if (fabs(F_fc[i] - d_F_fc[i]) > 1e-3)`）。この入力（`T` の要素がすべて 1.0）では値が 1億程度（最大 1.194e+08）まで膨らむため、計算の順番のわずかな違いでも FAIL になる。**kalman-cuda も8回の比較（`n_diff = 0〜7`）のうち7回 FAIL する**（`n_diff = 0` だけ PASS）。
- **測った誤差**（nvc++ 26.3, GB200, `./main 100000 100 3 1`）:

  | | n_diff = 0 | n_diff = 1〜7 |
  |---|---|---|
  | 値の最大（絶対値） | 2.651e+07 | 1.194e+08 |
  | cuda 版の最大の絶対誤差 / 相対誤差 | 0 / 0 | 1.274e-01 / 5.3e-08 |
  | acc 版の最大の絶対誤差 / 相対誤差 | 2.104e-01 / 2.4e-08 | 8.154e+01 / 6.8e-07 |

  どちらも相対誤差は 1e-6 未満で、計算は正しいと考えられる（acc 版は `-gpu=nofma` にしてもほぼ変わらない）。
- **提案**: 相対誤差（例えば `fabs(F_fc[i] - d_F_fc[i]) > 1e-6 * fabs(F_fc[i])` のような形）で判定する。または、値が膨らまない入力（`T` を 1.0 ばかりにしない）にする。
- **関連**: kalman-omp は、系列数を 100000 にすると、何も出力せずに異常終了する（rc=134、`./main 100000 100 3 1`。既定の `2500000 100 3 1` では動く）。原因は調べていない。
- acc 版での扱い: 判定は共有ファイルにあるので変えていない（acc 版は FAIL と表示するが、計算は正しい）。

### 8.2 myocyte-omp, eigenvalue-omp, lci-omp: Makefile.nvc の誤り

- **myocyte-omp/Makefile.nvc**: リンクのルール（`./main:`）の行の続け方（`\`）が誤っていて、`make -f Makefile.nvc` が `No rule to make target 'nvc++', needed by 'main'` で失敗する。比較のときは手でビルドした。
- **eigenvalue-omp/Makefile.nvc**: 存在しない `main2.o` を要求して、`No rule to make target 'main2.o', needed by 'main'` で失敗する。比較のときは `nvc++ -O3 -mp=gpu main.cpp reference.cpp` で手でビルドした。
- **lci-omp/Makefile.nvc**: パターンルール `%.o: %.cpp kernels.h tables.h` の依存先 `tables.h` が存在しない（`main.cpp` が include しているのは `../lci-cuda/tables.h`）。そのため make はこのルールを使わず、組み込みルールで **`-mp=gpu` などのフラグなしにコンパイルする**（GPU を使わず CPU で実行される）。lci-acc にも同じ誤りがあり、直した（`../lci-cuda/tables.h` を依存先にした）。

### 8.3 CMake: `UNZIPFILE` がなく、データが展開されないベンチマーク

DVC で管理されているのに、どの CMakeLists.txt にも `UNZIPFILE` がなく、CMake の設定のときに展開されないアーカイブ:
- `src/columnarSolver-cuda/data.tar.gz`
- `src/deredundancy-sycl/testData.tar.gz`
- `src/henry-cuda/data.tar.gz`
- `src/snake-cuda/Datasets.tar.gz`
- `src/tonemapping-sycl/input.tar.gz`

ほかに、multimaterial は実行するディレクトリの `volfrac.dat`（`src/multimaterial-cuda/volfrac.dat.tgz`）を読むが、これも展開されない。

また、README.md の DVC の節は `dvc pull` までで、取得したアーカイブを展開する必要があること（CMake の設定のときに自動で展開されること、Makefile でビルドするときは手で展開する必要があること）が書かれていない。

### 8.4 boxfilter-omp: nvc++ で FAIL する

- **症状**: boxfilter-omp を nvc++（`Makefile.nvc`, `-mp=gpu`）でビルドすると、全画素が検証で食い違う（最初の食い違いは `10240 00050230 001f0d30`。下位バイトの R の成分だけ一致）。boxfilter-cuda は PASS。
- **原因の候補**: ①`float4` の `__attribute__((__aligned__(16)))` に関する nvc++ の不具合（acc 版で見つけた。7.5）。②行の方向のカーネルが `#pragma omp target teams num_teams(numTeams) thread_limit(blockSize)` の中で `omp_get_thread_num()` を画素の位置として使い、ちょうど `blockSize`（= 90）個のスレッドで実行されることをあてにしている（OpenMP の実装は、`thread_limit` より少ないスレッドで実行してよい）。acc 版で 16バイトの指定を外すと PASS したが、omp 版は外しても FAIL するので、②も重なっていると見られる。
- **提案**: ②は、チームの中のスレッドの数に依存しないように、`for (lid = omp_get_thread_num(); lid < blockSize; lid += omp_get_num_threads())` のような形にする。

### 8.5 pnpoly-omp: チェックサムがホストでの計算と合わない

- **症状**: pnpoly-omp は PASS（基準のカーネル `pnpoly_base` と最適化版の結果が一致）と表示するが、チェックサムは 1297432 で、ホストで独立に計算した結果（3938029）と合わない（nvc++ 26.3, `-mp=gpu -O3`）。基準と最適化版が、同じように誤っている可能性がある。
- **関連**: acc 版では、`pnpoly_base` の `c = !c` が `-O2` 以上で誤ってコンパイルされる nvc++ の不具合を見つけた（7.4）。omp 版にも同じことが起きているのかは確かめていない。検証が「基準のカーネルと最適化版のカーネルの一致」だけなので、どちらも GPU で誤ると見逃される。
- **提案**: ホストで計算した結果とも比べる。

### 8.6 kmeans: `rms_err()` の並列ループに reduction の指定がなく、結果が実行ごとに変わる

- **症状**: `rmse.c` の `rms_err()` の `#pragma omp parallel for` のループで、共有の `sum_euclid` に足し込んでいるのに `reduction(+:sum_euclid)` がない。そのため、ホストのスレッドが複数あると結果が実行ごとに変わる（"Best number of clusters" が 9, 8, 11 などと変わる。kmeans-omp も 13）。`OMP_NUM_THREADS=1` なら 15 で一定。
- **提案**: `reduction(+:sum_euclid)` を付ける（kmeans-cuda, kmeans-omp とも同じ書き方）。acc 版は upstream と同じ書き方に戻してあるので、同じ問題がある。

### 8.7 extend2: omp 版も acc 版も "Error:" の不一致を大量に表示する

- **症状**: extend2-omp も extend2-acc も、`check()` の不一致として "Error: ..." を10704行表示する（acc 版の出力は omp 版と完全に一致する）。どちらが正しいのか（参照の値が古いのか、計算が誤っているのか）は調べていない。

### 8.8 mis: 時間の表示が実際の回数と合っていない

- **症状**: `computeMIS()` のループは `for (int n = 0; n < 100; n++)` と100回に固定されているのに、時間を引数の `repeat`（既定の実行コマンドでは 100000）で割っているため、`compute time: 0.000000 s` と表示され、スループットも過大になる。mis-omp も同じ（mis-cuda は `n < repeat` で正しい）。acc 版は omp 版に合わせた状態。
- **提案**: ループを `n < repeat` にする（cuda 版と同じ）。

### 8.9 myocyte-omp: Runge-Kutta-Fehlberg の各段階が入力の値を書き換え、結果が発散する

- **症状**: myocyte-omp の `output.txt` の時刻0の値（`y[0][0][0]=1.13e30` など）が、入力 `data/myocyte/y.txt` の先頭（1.37e-3）と合わず、値は発散している。myocyte-cuda は正しい（時刻0が入力と一致する）。
- **原因**: `kernel/embedded_fehlberg_7_8.c` が、各段階の入力を `initvalu[i] = initvalu_temp[i] + h * (...)` と、入力の配列 `initvalu`（呼び出し元の `y[k-1]`）に書いている。cuda 版は `initvalu_temp[i] = initvalu[i] + h * (...)` と作業用の配列に書く（omp 版にもその行がコメントとして残っている）。そのため、ステップの後の `y[k-1]` が最後の段階の値になり、出力の時刻 k-1 の値が誤り、`solver()` が誤差が大きいときに同じステップをやり直す計算も、書き換えられた値から始まる。
- **提案**: 関数の最後で `memcpy(initvalu, initvalu_temp, sizeof(fp)*EQUATIONS)` で元に戻す（acc 版 `f0b34e101`。acc 版はこれで cuda 版と一致する）か、cuda 版と同じく作業用の配列に書く。
- **ほかに見つけたこと**: 同じ関数が `finavalu_temp[i]`（13個）を解放せずに `free(finavalu_temp)` だけしているので、メモリが漏れる。

### 8.10 nvc++ で、upstream の run の引数のとき FAIL する omp 版（7件。keogh は upstream の 5036d3345 で直った）

- **確かめた条件**: upstream の `<name>-omp/Makefile.nvc` の run ターゲットそのまま（`make -f Makefile.nvc SM=cc100 run`）、nvc++ 26.3、GB200。ほかのコンパイラや GPU では確かめていない。acc 版も同じ引数で FAIL する（acc 版の問題ではないと判断した。acc 版の Makefile を upstream の引数に合わせた `9b1d22d64` の確認で見つかった。以前の src2 の引数では問題として記録されていなかった）。
- **adamw-omp**（`./main 1000000 100`）: `fused_4bit_kernel`（`kernels.h` 233行目）で `cuMemcpyDtoHAsync returned error 719 (CUDA_ERROR_LAUNCH_FAILED)` となり、異常終了する。acc 版は最後まで動くが `Absolute maximum error: 0.012295`、FAIL。
- **atomicIntrinsics-omp**（`./main 27 100`）: `atomicInc failed: 8 != 0`、`atomicDec failed: 106 != 0`、FAIL。acc 版も同じ値。
- **background-subtract-omp**（`./main 4096 2048 0 102` と `... 1 102`）: 2回とも `Max error is 203`、FAIL。acc 版も同じ。
- **crc64-omp**（`./main 10 5 33554432`）: 10回のテストがすべて `fail fail`。acc 版も同じ。
- **keogh-omp**（`./main 256 20000000 100`）: 1か所で結果が食い違い（`278 7891330.500000 7891331.000000`、単精度の丸めの差に見える）、FAIL。acc 版も FAIL（食い違いの場所と値は違う: `64 79391.398438 79391.367188`）。許容誤差が厳しすぎる可能性がある。
- **matern-omp**（`./main 300 100`）: 4つの長さのスケールすべてで check = FAIL（例: `actual=0.055472 expected=0.091104`）。acc 版も FAIL（`actual=0.000000`。値は omp と違う）。
- **s8n-omp**（`./main 1513 2048 100`）: FAIL。acc 版も同じ。
- **提案**: それぞれ、検証の方法か実装を見直してもらう。keogh は許容誤差、ほかは結果そのものが違うので実装の問題の可能性がある。

### 8.11 mixbench-omp, thomas-omp: run ターゲットの引数が足りない

- **mixbench-omp**: `Makefile.nvc` の run は `./main 8192` だが、プログラムは `<compute iterations> <repeat>` の2つを要求し、`Usage:` を表示して終わる。cuda 版の run は `./main 8192 1000`。
- **thomas-omp**: run は `./main 1024 16384 64` だが、プログラムは `[system size] [#systems] [thread block size] [repeat]` の4つを要求する（`argc != 5`）。cuda 版の run は `./main 1024 16384 64 100`。
- **提案**: omp 版の run を cuda 版と同じ引数にする。acc 版はそうした（`9b1d22d64`）。

### 8.12 CMake: Makefile と違う条件でビルドされる omp 版（マクロの定義の欠け）

- **GPU を使わない版になるもの**: face-omp, frna-omp, gc-omp, spm-omp は、ソースが `OMP_TARGET` で `omp declare target` やデータ領域を切り替え、Makefile（`Makefile`, `Makefile.nvc`, `Makefile.aomp`）では `-DOMP_TARGET` を定義するのに、CMakeLists.txt では定義していない。CMake でビルドすると GPU を使わない版になる（prna-omp は定義している）。
- **計算の条件が違うもの**: Makefile.nvc が既定で定義するマクロを、CMakeLists.txt が定義していない: cfd `-DOUTPUT`、mallocFree `-DUM`、md `-DSINGLE_PRECISION`、streamcluster `-DPROFILE_TMP`、deredundancy `-DOMP_REDUCE`、su3 `-DMILC_COMPLEX`、dslash `-DMILC_COMPLEX -DLDIM=32 -DPRECISION=2`、winograd `-DMAP_SIZE`、lsqt `-DDEBUG`（乱数の種の固定）と fastmath。multimaterial は Makefile が3つの版（なし、`-DFUSED`、`-DFUSED -DLINKED`）を作るが、CMake は1つ。
- **提案**: CMakeLists.txt の `COMPILE_OPTIONS` で Makefile と同じマクロを定義する（acc 版はそうした。`48d19eb07`）。

### 8.13 medianfilter-omp: nvc++ で FAIL する

- **症状**: medianfilter-omp を nvc++（`Makefile.nvc` 相当、`-mp=gpu -O3`）でビルドすると、26.3 でも 26.11 でも `74.78(%) of bytes mismatched`、FAIL。acc 版は PASS（26.11 では `3c0a708c9` の回避が必要）。原因は調べていない。

### 8.14 AMD のサンプルの入力を src/data に移した後も、古い置き場所を参照している（aes の run、README）

- **背景**: upstream の `58304e1de`（sobel, urng, tonemapping）と `e8bb94a6e`（ss）で、AMD のサンプルの入力を各 sycl のディレクトリに置くのをやめ、DVC の import で `src/data/sobel`, `src/data/urng`, `src/data/tonemapping`, `src/data/ss` に移した。各ベンチマーク自身の run ターゲットは新しい場所に直っている。
- **aes の run ターゲット（実行できない）**: aes は urng の画像を入力に使うが、`aes-cuda/Makefile`, `aes-hip/Makefile`, `aes-omp/Makefile`, `aes-omp/Makefile.aomp`, `aes-omp/Makefile.nvc`, `aes-sycl/Makefile` の run が、削除された `../urng-sycl/URNG_Input.bmp` を読む（`48028e0d7` で確認）。`../data/urng/URNG_Input.bmp` にする必要がある。aes の acc 版は PR から外したので、acc 版には影響しない。
- **README（古い説明）**: `sobel-cuda`, `sobel-hip`, `sobel-omp` の README は「sobel-sycl のディレクトリで画像を展開する」、`tonemapping-cuda`, `tonemapping-hip`, `tonemapping-omp` の README は「tonemapping-sycl で input.tar.gz を展開する」、`aes-cuda`, `aes-hip`, `aes-omp`, `aes-sycl` の README は「urng-sycl の image.tar.gz から画像を展開する」のまま。今は `dvc pull`（`src/data/<name>/*.dvc`）で取得する。acc 版の sobel-acc, tonemapping-acc の README は omp 版と同じ内容のまま残している（upstream に合わせて直すかは、upstream の対応に合わせる）。
- **提案**: aes の run を `../data/urng/URNG_Input.bmp` に直す。README を新しい取得方法の説明にする（または削除する）。
