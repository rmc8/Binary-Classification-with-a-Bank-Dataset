## プロジェクト概要

Kaggle Playground Series S5E8（Binary Classification with a Bank Dataset）に取り組むためのリポジトリです。  
Kaggle CLIでデータやディスカッションを取得し、marimoノートを用いて分析とモデリングを行います。

## セットアップ

1. 依存関係のインストール
   ```bash
   pip install -r requirements.txt
   ```
2. Kaggle APIのセットアップ  
   `~/.kaggle/kaggle.json` を配置し、必要であれば権限を制限します。
   ```bash
   chmod 600 ~/.kaggle/kaggle.json
   ```

## データ取得

競技ページで規約に同意した上で、以下を実行します。

```bash
kaggle competitions download -c playground-series-s5e8 -p data/raw
unzip -d data/raw/playground-series-s5e8 data/raw/playground-series-s5e8.zip
```

ディスカッションを取得する場合は、例として次のコマンドが利用できます。

```bash
kaggle competitions discussions -c playground-series-s5e8 --sort-by hot --page-size 20 --page 1 > data/raw/discussions_hot_page1.jsonl
```

## marimoノートの利用

分析は `notebooks/playground_s5e8_starter.mo.py` をベースに進めます。

```bash
marimo edit notebooks/playground_s5e8_starter.mo.py
```

LightGBMベースラインセルを実行すると `data/working/submission_lightgbm.csv` が自動保存され、同じ内容をダウンロードボタンから取得できます。

ノート内では、`data/raw` 配下にあるCSVを自動で探索・読み込みできるヘルパーを用意しています。

## 今後のタスク（例）

- 特徴量の基本統計量・欠損値の確認
- 特徴量組合せ・ターゲット統計の可視化
- LightGBM / CatBoost などのツリーモデルでのベースライン構築
- クロスバリデーション戦略とハイパーパラメータチューニング
- 提出ファイル作成とスコア記録
