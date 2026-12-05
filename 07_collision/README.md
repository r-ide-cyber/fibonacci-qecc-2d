# 消失・残存領域の Collision

消失・残存パターンの一致を軌道内と軌道間に分け、KL、漏洩、古典的復元との対応を調べます。

- [example.ipynb](example.ipynb) にMacで実行した表と図を収録しています。
- [analysis.ipynb](analysis.ipynb) の冒頭で条件を変更できます。
- [代表グラフ PNG](figures/example/collision_matrix.png)・[PDF](figures/example/collision_matrix.pdf)
- [数値結果 CSV](results/example/collision_pairs.csv)・[解析条件 JSON](results/example/conditions.json)

## 既定の実行結果

同じラベル内では異なる2配置の順不同ペア、ラベル間では異なるラベルの全組合せで率を正規化します。代表マスクで部分パターンの頻度を出力します。領域ごとにパターンが2,000種類を超える場合は種類数と出力状態を記録します。

起動方法と他の解析は [プロジェクト README](../README.md) を参照してください。
