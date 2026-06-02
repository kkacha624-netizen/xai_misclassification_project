## 実験全体の目的
本研究では、XAIを用いて画像分類モデルの誤分類要因を可視化・分析し、その分析結果をデータ拡張による再学習に反映することで、XAIがモデル改善の方針決定に有効であるかを検証する。

### 確認したいこと
- 誤分類分析
  -  XAIによって、モデルがどこを見て間違えたかを確認できるか
- 改善方針
  -  XAIの結果から、どのようなデータ拡張が有効そうか判断できるか
- 改善効果
  -  XAIに基づく改善後、分類精度や説明領域が改善するか、またその理由を説明できるか

特に、「XAIによって改善の理由を説明できるか」が重要

## 使用するもの
- データセット
  - CIFAR-10
- モデル
  - ResNet18

## 作成するもの
- 実験ID
  - 形式：　exp{3ケタの番号}_{名称}
  - 具体(今後変更される可能性有)
    - exp001_baseline_resnet18
    - exp002_extract_misclassfiled
    - exp003_gradcam_misclassified
    - exp004_gradcam_correct
    - exp005_compare_correct_misclassified
    - exp006_xai_guided_improvement

- 実験ディレクトリ構成
  - 基本構成
    ```
    expXXX_experiment_name/
    ├─ config.yaml
    ├─ result.md
    ├─ metrics.csv または results.csv
    ├─ logs/
    └─ figures/
    ```

  - 管理方針
    - 各実験は1つのディレクトリで管理する
    - 実験結果は`config.yaml`に記録する
    - 実験結果と考察は`result.md`に記録する
    - 数値結果はCSV形式で保存する
    - 図や可視化結果は`figures/`に保存する
    - 重いモデルファイルや大量の画像はGit管理しない

  - 具体
    ```
    experiments/
    ├─ README.md
    ├─ exp001_baseline_resnet18/
    │  ├─ config.yaml
    │  ├─ result.md
    │  ├─ metrics.csv
    │  ├─ logs/
    │  │  └─ .gitkeep
    │  └─ figures/
    │     └─ .gitkeep
    ├─ exp002_extract_misclassified/
    │  ├─ config.yaml
    │  ├─ result.md
    │  ├─ misclassified_samples.csv
    │  ├─ correct_samples.csv
    │  ├─ logs/
    │  │  └─ .gitkeep
    │  └─ figures/
    │     └─ .gitkeep
    ├─ exp003_gradcam_misclassified/
    |   ├─ config.yaml
    |   ├─ result.md
    |   ├─ gradcam_results.csv
    |   ├─ logs/
    |   │  └─ .gitkeep
    |   └─ figures/
    |       ├─ originals/
    |       │  └─ .gitkeep
    |       ├─ heatmaps/
    |       │  └─ .gitkeep
    |       └─ overlays/
    |           └─ .gitkeep
    ├─ exp004_gradcam_correct/
    |   ├─ config.yaml
    |   ├─ result.md
    |   ├─ gradcam_results.csv
    |   ├─ logs/
    |   │  └─ .gitkeep
    |   └─ figures/
    |       ├─ originals/
    |       │  └─ .gitkeep
    |       ├─ heatmaps/
    |       │  └─ .gitkeep
    |       └─ overlays/
    |           └─ .gitkeep
    ├─ exp005_compare_correct_misclassified/
    |   ├─ config.yaml
    |   ├─ result.md
    |   ├─ compare_results.csv
    |   ├─ logs/
    |   │  └─ .gitkeep
    |   └─ figures/
    |       └─ .gitkeep
    └─ exp006_xai_guided_improvement/
       ├─ config.yaml
       ├─ result.md
       ├─ results.csv
       ├─ logs/
       │  └─ .gitkeep
       └─ figures/
          └─ .gitkeep
    ```

## 実験一覧
- exp001_baseline_resnet18
  - 目的：まず分類モデルの性能を確認する
  - 内容：ResNet18のベースライン性能の確認 
- exp002_extract_misclassfiled
  - 目的：XAIを適用する対象を作る
  - 内容：誤分類画像の抽出
- exp003_gradcam_misclassified
  - 目的：誤分類時の注目領域を見る
  - 内容：誤分類画像へのGrad-CAM適用
- exp004_gradcam_correct
  - 目的：正分類時の注目領域を見る
  - 内容：正分類画像へのGrad-CAM適用
- exp005_compare_correct_misclassified
  - 目的：注目領域の違いを分析する
  - 内容：正分類・誤分類の比較
- exp006_xai_guided_improvement
  - 目的：XAIを精度向上に活かせるか確認する
  - 内容：XAIに基づく改善実験