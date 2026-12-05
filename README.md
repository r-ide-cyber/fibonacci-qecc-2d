# 2D Fibonacci-QECC

Li・Boyle の Appendix E.2 に従い、2本の有限周期 Fibonacci 列のデカルト積を用いて、サイト消失に対する訂正可能性、局所識別不能性、回復可能性を調べるプロジェクトです。縦横を周期境界とし、各サイトを4準位で表します。1次元リポジトリの、テーマ別のフォルダ、日本語の説明と数式、冒頭の設定セル、実行出力を残す例示 Notebook という構成を引き継いでいます。 [論文 Appendix E.2](https://arxiv.org/html/2311.13040v2#A5.SS2)・[1次元リポジトリ](https://github.com/r-ide-cyber/fibonacci-qecc)・[1次元の有限サイズ Notebook](https://github.com/r-ide-cyber/fibonacci-qecc/blob/main/fibonacci_finite_size_scaling/fibonacci_finite_size_scaling.ipynb)

## Notebook と結果

各テーマの `analysis.ipynb` は設定を編集して再計算するファイル、`example.ipynb` は既定の小規模系で実行した結果を収録したファイルです。例を開くと、再計算せずに表と図を閲覧できます。

## Mac／Ubuntu で開く

ターミナルでこの `fibonacci-qecc-2d` フォルダを開き、Python 3.11 以上で以下を実行します。仮想環境内に依存関係をインストールします。カーネルの実行に特殊なハードウェアは不要です。 [Project Jupyter のインストール手順](https://jupyter.org/install)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab
```

JupyterLab のファイル一覧から対象テーマの `analysis.ipynb` を開き、同じ環境の Python カーネルで上から実行します。Mac に Homebrew の JupyterLab と数値計算ライブラリが入った `qec` カーネルがある場合は、既存の `jupyter lab` を起動して `Python 3.11 (qec)` を選択できます。付属の実行例は Mac の `qec` 環境の ipykernel で実行して保存しました。

## サイズの読み方

`解析条件の設定（ユーザーが変更する場所）` セルで `N` と `N_MODE` を指定します。`axis_bits` は各辺の長さ、`sites` は全格子のサイト数、`physical_qubits` は1サイトを2量子ビットで表した換算値です。指定以下の最も近い有効サイズを採り、差があれば確認表とメッセージに表示します。

Fibonacci 数を $f_0=f_1=1$、$f_{n+2}=f_{n+1}+f_n$ とします。0 と 1 の個数が $(k_0,k_1)$ の seed では $L_n=k_0f_n+k_1f_{n+1}$ です。`common/settings.py` は置換に伴う個数の更新 $(k_0,k_1)\mapsto(k_1,k_0+k_1)$ を使い、両 seed が共通の辺長になる候補を調べます。同じサイズを複数の回数で得られる場合は最小回数を使います。両 seed の組成が異なると警告し、共通の辺長を持つ候補だけを選びます。 [論文 Appendix E.1](https://arxiv.org/html/2311.13040v2#A5.SS1)

既定 seed の最小サイズは各辺6ビット、36サイト、72物理量子ビット相当です。`N=15`、`N_MODE="axis_bits"` では、インフレーション回数2、縦15×横15、225サイト、450物理量子ビット相当となります。設定表の論理量子ビット数2は4つの予定基底から得られる設計値です。

`04_finite_size_effect` の `N_LIST=[9, 15, 24]` は、`N_MODE` の設定にかかわらず各辺の目標長として扱います。各候補の採用辺長とインフレーション回数を確認表で比較できます。

## 解析テーマ

| フォルダ | 解析テーマ |
| --- | --- |
| [01_kl_condition](01_kl_condition/README.md) | 2次元符号空間の構成と KL 条件 |
| [02_erasure_performance](02_erasure_performance/README.md) | 連結消失とランダム消失の訂正性能 |
| [03_shape_dependence](03_shape_dependence/README.md) | 消失領域の形状依存性 |
| [04_finite_size_effect](04_finite_size_effect/README.md) | 有限サイズ効果 |
| [05_recoverability](05_recoverability/README.md) | 古典的回復可能性と KL 条件 |
| [06_information_leakage](06_information_leakage/README.md) | 論理情報漏洩量 |
| [07_collision](07_collision/README.md) | 消失・残存領域の Collision |
| [08_scaling_and_punctured_erasure](08_scaling_and_punctured_erasure/README.md) | 種列を変えた大規模走査、穴あき消失、Pauli誤りへの接続 |
| [09_toric_location_comparison](09_toric_location_comparison/README.md) | 同じ格子・サイト・消失マスクによるトーリック符号との比較 |

各テーマの `results/example/` に CSV・JSON、`figures/example/` に PNG・PDF を収録しています。編集用 Notebook で保存すると、結果は `results/analysis/` と `figures/analysis/` に出力します。実行中の JSON は `running`、終了時は `completed` を記録します。設定に基づくメモリ概算は実行前に表示し、`ALLOW_LARGE_RUN=True` の場合も上限を検査します。密な計算は制限した一次元因子に限ります。上限で求められないノルムは欠測として記録し、可能なら上界・下界を出力します。

## 既定条件の主な結果

- 15×15格子では、一辺3の理論保証内の正方形と一辺4の正方形でKL条件が成立しました。一辺5と全格子を斜めに横切る対角線消失では対角条件が不成立、全消失では両条件が不成立でした。
- 約5%の目標消失率で11サイトを消失させた試行では、連結成長で8/100、固定個数一様で0/100がKL条件を満たしました。Bernoulli消失はサイト数が試行ごとに変動します。95% Wilson区間は Notebook と CSV に表示しています。
- 9サイトの3×3正方形では成立し、同じ9サイトの対角線と直線では不成立でした。消失数を固定しても射影や配置で合否が変わります。
- 辺長9、15、24で調べた最大訂正可能正方形の一辺は、それぞれ2、4、7です。有限個の正方形の走査結果です。
- 15×15格子を横切る対角線消失では全400配置を古典的に一意復元でき、対角KL条件は不成立でした。

## 実装と検証

| Step | 実装・数学・確認内容 |
| --- | --- |
| 1–2 | 依存環境とNotebookの共通設定。記号数の漸化式から目標以下のサイズを選択。3単位で選択、丸め、最小サイズを検査。 |
| 3 | `common/fibonacci.py` で置換 \(1\to10, 0\to1\) と周期隣接交換のseed条件を実装。実際の列長を \(k_0f_n+k_1f_{n+1}\) と照合。 |
| 4 | `common/cartesian_product.py` で \(P_{ij}=(a_i,b_j), T_{ij}=2a_i+b_j\) を計算し、式(E2)、(E3)の例と照合。 |
| 5 | `common/code_states.py` で両軸の重複除去済み巡回軌道とその積を構成。配置数を \(M\)、振幅を \(1/\sqrt M\) とし、内積行列を検査。 |
| 6 | `common/erasure.py` で両軸の周期境界を持つマスクを生成。消失・残存射影を独立に求め、乱数シードと4近傍連結性を検査。 |
| 7 | `common/partial_trace.py`、`common/kl_condition.py` で残存パターンの一致を整数計数し、2軸の演算子の積として全16ブロックを表現。対角は交差積、非対角は零判定。 |
| 8 | 小規模系で16演算子を直接計算と要素ごとに照合。消失なし・全消失・周期平行移動・理論保証内を検査。既存1次元結果の2サイト消失144/276を2次元へ埋め込んで再現。 |
| 9 | 代表消失領域の内積行列、4×4のKL判定表、縮約演算子の非零要素とFrobeniusノルムを出力。 |
| 10 | 5種類の消失分布で \(P_{\mathrm{KL}}=N_{\mathrm{pass}}/N_{\mathrm{trials}}\) と95% Wilson区間を評価。 |
| 11 | 消失サイト数、両軸への射影、連結性、周長などで同面積の例を比較。縦横の交換対称性を検査。 |
| 12 | 正方形を走査し、最大面積 \(l_{\max}^2\) と相対面積 \(l_{\max}^2/L^2\) を比較。 |
| 13 | 残存するサイトの行・列ビットの抽出と、候補配置の照合による2種類の古典的回復を評価。 |
| 14 | \(D_{\alpha\beta}=\frac12\lVert\rho_K^{\alpha\alpha}-\rho_K^{\beta\beta}\rVert_1\)、非対角のトレースノルム、最大逸脱量、スペクトルを評価。 |
| 15 | 局所パターンごとに \(\binom{m_\alpha}{2}\) または \(m_\alpha m_\beta\) を足し、消失側と残存側のCollisionを評価。 |
| 16 | Macで例示Notebookを実行して結果と図を保存し、共通コードをテスト。 |

プロジェクトのルートから次のコマンドでテストを再実行できます。既存1次元解析との回帰試験の参照値はそのREADMEにあります。 [1次元の回復可能性とKL条件](https://github.com/r-ide-cyber/fibonacci-qecc/blob/main/fibonacci_recoverability_kl/README.md)

```bash
python -m unittest discover -s tests -v
```

最小サイズの $n=0$ では Appendix E.3.1 の局所識別不能性の基底段階は長さ1です。既定 seed では長さ2の巡回パターン `00` の出現が A で2回、B で0回なので、2×2は対角KL条件を満たしません。保証の比較にはこの基底段階とseed条件を適用します。 [論文 Appendix E.3.1](https://arxiv.org/html/2311.13040v2#A5.SS3.SSS1)

ランダム試行の訂正率は、指定した分布から生成したマスクに対するKL条件の成立率です。実際の量子デコーダーの成功確率や、無限サイズの閾値を推定するには別の実験が必要です。

追加解析08では種列5組をインフレーション16回まで調べました。小規模の直接KL判定と、大きな格子での厳密な巡回部分列の頻度比較を併用します。15×15格子の4×4窓について、内部の全65,536通りを直接確認しました。 [追加解析の実行結果](08_scaling_and_punctured_erasure/example.ipynb)
