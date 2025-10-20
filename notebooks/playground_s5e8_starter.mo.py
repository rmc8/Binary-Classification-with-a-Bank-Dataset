import marimo

__generated_with = "0.17.0"
app = marimo.App()


@app.cell
def _():
    import marimo as mo
    return (mo,)


@app.cell
def _(mo):
    mo.md(
        r"""
    # Kaggle Playground Series S5E8 Starter

    Playground Series S5E8（銀行データのバイナリ分類）向けのmarimoノートです。  
    `marimo edit notebooks/playground_s5e8_starter.mo.py` で起動してください。
    """
    )
    return


@app.cell
def _():
    import pathlib

    PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
    DATA_DIR = PROJECT_ROOT / "data"
    RAW_DIR = DATA_DIR / "raw"
    WORK_DIR = DATA_DIR / "working"

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    RAW_DIR, WORK_DIR
    return (RAW_DIR,)


@app.cell
def _():
    import zipfile
    return (zipfile,)


@app.cell
def _(RAW_DIR, zipfile):
    zip_files = list(RAW_DIR.glob("*.zip"))
    extracted = []

    for zip_path in zip_files:
        with zipfile.ZipFile(zip_path) as zf:
            target_dir = RAW_DIR / zip_path.stem
            if not target_dir.exists():
                zf.extractall(target_dir)
            extracted.append(target_dir)

    extracted
    return


@app.cell
def _(RAW_DIR):
    import pandas as pd


    def load_csv(name: str, subdir: str | None = None) -> pd.DataFrame:
        base_dir = RAW_DIR if subdir is None else RAW_DIR / subdir
        path = next((p for p in base_dir.glob(f"**/{name}.csv")), None)
        if path is None:
            raise FileNotFoundError(f"{name}.csv が見つかりません: {base_dir}")
        return pd.read_csv(path)


    load_csv
    return (load_csv,)


@app.cell
def _(mo):
    mo.md(
        r"""
    ## データ読み込み

    `load_csv("train")` のように呼び出すと、`data/raw` 配下のCSVを自動で探索して読み込みます。  
    データが未ダウンロードの場合は、以下のセルでセットアップコマンドを確認してください。
    """
    )
    return


@app.cell
def _(load_csv):
    train_df = load_csv("train")
    test_df = load_csv("test")
    sample_submission_df = load_csv("sample_submission")

    train_df, test_df, sample_submission_df


@app.cell
def _(mo, test_df, train_df):
    mo.md(
        rf"""
    ### データ概要

    - train: {train_df.shape[0]:,}行 × {train_df.shape[1]:,}列
    - test: {test_df.shape[0]:,}行 × {test_df.shape[1]:,}列
    """
    )
    return


@app.cell
def _(train_df):
    train_df.head()
    return


@app.cell
def _(train_df):
    summary = train_df.describe(include="all").T
    summary
    return


@app.cell
def _(mo, train_df):
    missing = (
        train_df.isnull()
        .sum()
        .to_frame(name="missing")
        .assign(missing_rate=lambda df: df["missing"] / len(train_df))
        .query("missing > 0")
        .sort_values("missing", ascending=False)
    )

    if missing.empty:
        mo.md("欠損値は見つかりませんでした。")
    else:
        missing
    return


@app.cell
def _(mo):
    mo.md(r"""### ターゲット分布""")
    return


@app.cell
def _(mo, train_df):
    target_counts = (
        train_df["y"]
        .value_counts()
        .rename_axis("y")
        .to_frame(name="count")
        .sort_index()
        .assign(rate=lambda df: df["count"] / df["count"].sum())
    )

    target_counts
    mo.md(f"陽性率（y=1）は約 {train_df['y'].mean():.2%} です。")
    return


@app.cell
def _(train_df):
    import matplotlib.pyplot as plt
    import seaborn as sns

    fig, ax = plt.subplots(figsize=(4, 3))
    sns.countplot(data=train_df, x="y", ax=ax)
    ax.set_title("Target distribution")
    ax.set_xlabel("y")
    ax.set_ylabel("count")
    fig.tight_layout()
    fig
    return


@app.cell
def _(mo):
    mo.md(
        r"""
    ## ベースラインモデル

    LightGBMを用いて5分割の層化クロスバリデーションを行い、OOF AUCと推論結果を確認します。
    """
    )
    return


@app.cell
def _(mo, test_df, train_df):
    import lightgbm as lgb
    import numpy as np
    from pathlib import Path
    from lightgbm import LGBMClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    target_col = "y"
    drop_cols = ["id", target_col]
    feature_cols = [col for col in train_df.columns if col not in drop_cols]

    categorical_cols = (
        train_df[feature_cols].select_dtypes(include="object").columns.tolist()
    )

    X = train_df[feature_cols].copy()
    X_test = test_df[feature_cols].copy()
    y = train_df[target_col]

    for col in categorical_cols:
        X[col] = X[col].astype("category")
        X_test[col] = X_test[col].astype("category")

    params = dict(
        objective="binary",
        learning_rate=0.05,
        n_estimators=500,
        num_leaves=31,
        colsample_bytree=0.8,
        subsample=0.8,
        random_state=42,
        n_jobs=-1,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_pred = np.zeros(len(train_df))
    fold_scores = []

    for fold, (train_idx, valid_idx) in enumerate(cv.split(X, y), start=1):
        model = LGBMClassifier(**params)
        model.fit(
            X.iloc[train_idx],
            y.iloc[train_idx],
            eval_set=[(X.iloc[valid_idx], y.iloc[valid_idx])],
            eval_metric="auc",
            categorical_feature=categorical_cols,
            callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)],
        )
        oof_pred[valid_idx] = model.predict_proba(X.iloc[valid_idx])[:, 1]
        score = roc_auc_score(y.iloc[valid_idx], oof_pred[valid_idx])
        fold_scores.append({"fold": fold, "auc": score})

    oof_auc = roc_auc_score(y, oof_pred)

    final_model = LGBMClassifier(**params)
    final_model.fit(
        X,
        y,
        categorical_feature=categorical_cols,
    )
    test_pred = final_model.predict_proba(X_test)[:, 1]

    lgb_submission_df = test_df[["id"]].copy()
    lgb_submission_df[target_col] = test_pred

    working_dir = Path("data/working")
    working_dir.mkdir(parents=True, exist_ok=True)
    submission_path = working_dir / "submission_lightgbm.csv"
    lgb_submission_df.to_csv(submission_path, index=False)

    fold_scores_df = mo.ui.table(fold_scores)

    mo.md(
        rf"""
    - OOF AUC: **{oof_auc:.4f}**
    - 1行目は簡易パラメータでのbaselineです。今後のハイパーパラメータ探索や特徴量エンジニアリングの基準値として利用してください。
    - 推論結果を `{submission_path}` に保存しました。
    """
    )

    fold_scores_df
    lgb_submission_df.head()
    return lgb_submission_df, submission_path


@app.cell
def _(mo, lgb_submission_df, submission_path):
    download_button = mo.download(
        data=lambda: lgb_submission_df.to_csv(index=False).encode("utf-8"),
        filename=submission_path.name,
        mimetype="text/csv",
        label="submission_lightgbm.csv をダウンロード",
    )
    download_button
    return


@app.cell
def _(mo):
    mo.md(
        r"""
    ## Kaggle CLI によるデータ取得

    まだデータをダウンロードしていない場合は、ターミナルで以下を実行してください。

    ```bash
    kaggle competitions download -c playground-series-s5e8 -p data/raw
    unzip -d data/raw/playground-series-s5e8 data/raw/playground-series-s5e8.zip
    ```

    Kaggleで競技規約への同意が必要です。403エラーが出る場合は、ブラウザで競技ページを開き規約に同意してください。
    """
    )
    return


@app.cell
def _(mo):
    mo.md(
        r"""
    ## TODO

    - 特徴量の基本統計量・欠損値チェック
    - ターゲット分布の可視化
    - ベースラインモデル（例: LightGBM, CatBoost）の実装
    - クロスバリデーション戦略の検討
    - 提出ファイルの生成と追跡
    """
    )
    return


if __name__ == "__main__":
    app.run()
