# 消失位置と形状を揃えたトーリック符号との比較

周期15×15格子、225サイト、2物理量子ビット相当／サイト、2論理量子ビットを揃えます。トーリック符号では各頂点から列方向と行方向の正の向きに出る辺を1サイトにまとめます。どちらの符号も消失位置が既知の理想的な回復を評価します。[Kitaevの原論文](https://arxiv.org/pdf/quant-ph/9707021#page=3)・[Staceらの消失解析](https://arxiv.org/pdf/0904.3556#page=2)

[example.ipynb](example.ipynb) はMacで実行した結果です。[analysis.ipynb](analysis.ipynb) の冒頭で条件を変更できます。

## 既定の結果

| 条件 | Fibonacci | トーリック |
| --- | ---: | ---: |
| 任意の位置・形状で保証されるサイト数 | 1 | 14 |
| 訂正できる最大正方形 | 4×4（16サイト） | 14×14（196サイト） |
| 5×5窓内から一様に9サイトを選ぶ場合 | 44,881 / 2,042,975（約2.20%） | 100% |

長方形は縦横それぞれ一辺1から15までを厳密に判定しました。Fibonacciでは4×4に収まる16種類、トーリックでは14×14に収まる196種類の長方形が訂正可能です。トーリックの判定器は、消失辺だけで元の格子または双対格子に非自明な巻き付きが作れるかを調べます。[長方形の比較図](figures/example/01_rectangle_comparison.png)・[全225条件 CSV](results/example/rectangles.csv)

同じ15サイトでも、3×5長方形と主対角線はトーリックで成立し、横一列と逆向き対角線は不成立でした。主対角線は $j=i$、逆向きは $j=-i\bmod L$ です。この対角線の違いは辺をサイトに束ねた向きに依存します。 [同一マスクの比較図](figures/example/02_same_masks.png)・[判定 CSV](results/example/same_masks.csv)

4×4窓内の消失は両符号が訂正できます。5×5窓での訂正率は消失サイト数ごとの全配置を数えた値です。16サイトの場合、Fibonacciで成立するのは四隅の4×4に一致する4通り（約0.000196%）、トーリックでは全配置です。[窓内の訂正率の図](figures/example/03_window_conditioned_rates.png)・[組合せ計数 CSV](results/example/window_conditioned_rates.csv)
