## プロジェクト運用メモ

- このリポジトリではmarimoノートブック（`.mo.py`）を利用しています。marimoでは同じセルあるいは後続セルで同一の変数名を再定義すると警告・エラーになるため、データフレームなど共有したいオブジェクトは一意の名前で管理してください。  
  - 例: サンプル提出ファイルと推論結果を別々に扱う場合は、`sample_submission_df` / `lgb_submission_df` のように明示的に名前を分ける。
- marimo 0.17系では `mo.ui.download` は存在せず、`mo.download(...)` を利用してCSVなどをダウンロードさせる必要があります。データフレームを渡す場合は `lambda: df.to_csv(index=False).encode("utf-8")` のようにバイト列化してください。
- LightGBMベースラインセルは `data/working/submission_lightgbm.csv` を自動で書き出します。ファイル名や出力先を変えたい場合は同セル内の `submission_path` を変更してください。
- 依存パッケージは `requirements.txt` に追記し、必要に応じて `pip install -r requirements.txt` を再実行してください。
- Kaggle CLIを使う際は競技規約への同意とAPIキー権限設定（`chmod 600 ~/.kaggle/kaggle.json`）を忘れずに。
