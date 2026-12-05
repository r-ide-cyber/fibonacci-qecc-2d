# 論理情報漏洩量

全6組の対角トレース距離、向きのある12組の非対角トレースノルム、最大逸脱量、固有値とエントロピーを調べます。

- [example.ipynb](example.ipynb) にMacで実行した表と図を収録しています。
- [analysis.ipynb](analysis.ipynb) の冒頭で条件を変更できます。
- [代表グラフ PNG](figures/example/leakage_by_erasure_rate.png)・[PDF](figures/example/leakage_by_erasure_rate.pdf)
- [数値結果 CSV](results/example/leakage_rate_summary.csv)・[解析条件 JSON](results/example/conditions.json)

## 既定の実行結果

9サイトの3×3正方形の最大漏洩量は0で、同面積の直線・対角線では1です。上限で厳密に求められない量は欠測または上下界として出力します。

起動方法と他の解析は [プロジェクト README](../README.md) を参照してください。
