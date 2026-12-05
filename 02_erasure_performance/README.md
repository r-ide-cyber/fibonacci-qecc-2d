# 連結消失とランダム消失の訂正性能

5種類の消失形と確率モデルを比較します。ランダム標本に95% Wilson区間を付けます。

- [example.ipynb](example.ipynb) にMacで実行した表と図を収録しています。
- [analysis.ipynb](analysis.ipynb) の冒頭で条件を変更できます。
- [代表グラフ PNG](figures/example/performance_by_rate.png)・[PDF](figures/example/performance_by_rate.pdf)
- [数値結果 CSV](results/example/summary.csv)・[解析条件 JSON](results/example/conditions.json)

## 既定の実行結果

目標消失率5%の11サイトにおいて、連結成長は8/100、固定個数一様は0/100でした。成長法は全連結領域の一様抽出と異なる分布を定めます。

起動方法と他の解析は [プロジェクト README](../README.md) を参照してください。
