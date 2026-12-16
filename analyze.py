"""Phân nhóm khách hàng và dự đoán khách có mua lại trong 90 ngày tới."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, silhouette_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from data import clean, load_raw
from features import FEATURES, rfm, will_buy

OUT = Path(__file__).parent / "results"
SEED = 42
DAYS = 90


def segment_customers(df):
    table = rfm(df, df.date.max().normalize() + pd.Timedelta(days=1))
    cols = ["recency", "frequency", "monetary"]
    x = StandardScaler().fit_transform(np.log1p(table[cols]))  # log vì phân phối lệch mạnh
    scores = {}
    for k in range(2, 9):
        labels = KMeans(k, n_init=10, random_state=SEED).fit_predict(x)
        scores[k] = silhouette_score(x, labels)
    print("silhouette:", {k: round(v, 3) for k, v in scores.items()})
    # k=2 chỉ tách "mua nhiều / mua ít"; chọn k tốt nhất từ 3 trở lên để có ích cho marketing
    k = max((k for k in scores if k >= 3), key=scores.get)
    table["cluster"] = KMeans(k, n_init=10, random_state=SEED).fit_predict(x)
    summary = table.groupby("cluster").agg(customers=("recency", "size"), recency=("recency", "median"),
                                           frequency=("frequency", "median"), monetary=("monetary", "median"),
                                           revenue=("monetary", "sum"))
    summary["% khách"] = 100 * summary.customers / summary.customers.sum()
    summary["% doanh thu"] = 100 * summary.revenue / summary.revenue.sum()
    summary = summary.sort_values("revenue", ascending=False).round(1)
    summary.to_csv(OUT / "segments.csv", encoding="utf-8-sig")
    plt.figure(figsize=(6, 4))
    plt.scatter(table.recency, table.monetary, c=table.cluster, s=6, cmap="viridis")
    plt.yscale("log"); plt.xlabel("Số ngày từ lần mua cuối"); plt.ylabel("Tổng chi tiêu (bảng Anh, thang log)")
    plt.tight_layout(); plt.savefig(OUT / "segments.png", dpi=130); plt.close()
    print(summary.to_string())
    return {"k": k, "silhouette": scores[k], "silhouette_k2": scores[2]}


def predict_repurchase(df):
    """Chia theo thời gian: học trên quý trước, kiểm tra trên quý sau. Không trộn ngẫu nhiên."""
    test_cut = df.date.max().normalize() + pd.Timedelta(days=1) - pd.Timedelta(days=DAYS)
    train_cut = test_cut - pd.Timedelta(days=DAYS)
    x_train, x_test = rfm(df, train_cut), rfm(df, test_cut)
    y_train, y_test = will_buy(df, x_train.index, train_cut, DAYS), will_buy(df, x_test.index, test_cut, DAYS)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    log = FunctionTransformer(np.log1p)
    models = {
        "Logistic Regression": (make_pipeline(log, StandardScaler(), LogisticRegression(max_iter=1000)),
                                {"logisticregression__C": [0.01, 0.1, 1, 10]}),
        "Random Forest": (RandomForestClassifier(400, n_jobs=-1, random_state=SEED), {"min_samples_leaf": [5, 20, 50]}),
        "Gradient Boosting": (HistGradientBoostingClassifier(random_state=SEED),
                              {"learning_rate": [0.03, 0.1], "max_leaf_nodes": [7, 15]}),
    }
    # quy tắc đơn giản để so sánh: mua càng gần đây thì càng dễ mua lại
    rule = (x_test.recency <= DAYS).astype(int)
    rows = [{"mô hình": "Quy tắc: mua trong 90 ngày qua", "cv ROC-AUC": np.nan, "test ROC-AUC": roc_auc_score(y_test, -x_test.recency),
             "test PR-AUC": average_precision_score(y_test, -x_test.recency), "test F1": f1_score(y_test, rule)}]
    best = None
    for name, (model, grid) in models.items():
        search = GridSearchCV(model, grid, scoring="roc_auc", cv=cv, n_jobs=-1).fit(x_train, y_train)
        prob = search.predict_proba(x_test)[:, 1]
        rows.append({"mô hình": name, "cv ROC-AUC": search.best_score_, "test ROC-AUC": roc_auc_score(y_test, prob),
                     "test PR-AUC": average_precision_score(y_test, prob), "test F1": f1_score(y_test, prob >= 0.5)})
        if best is None or search.best_score_ > best[0]:
            best = (search.best_score_, name, search, prob)
    table = pd.DataFrame(rows).round(4)
    table.to_csv(OUT / "repurchase.csv", index=False, encoding="utf-8-sig")
    _, name, search, prob = best
    top = np.argsort(-prob)[: len(prob) // 5]
    imp = permutation_importance(search.best_estimator_, x_test, y_test, scoring="roc_auc", n_repeats=10, random_state=SEED)
    info = {"train_cut": str(train_cut.date()), "test_cut": str(test_cut.date()), "n_train": len(x_train), "n_test": len(x_test),
            "base_rate_train": float(y_train.mean()), "base_rate_test": float(y_test.mean()), "best_by_cv": name,
            "precision_top20": float(y_test.to_numpy()[top].mean()),
            "importance": dict(sorted(zip(FEATURES, imp.importances_mean.round(4).tolist()), key=lambda t: -t[1]))}
    print(table.to_string(), "\n", json.dumps(info, ensure_ascii=False, indent=1))
    return info


def main():
    OUT.mkdir(exist_ok=True)
    raw = load_raw()
    df = clean(raw)
    info = {"rows_raw": len(raw), "rows_clean": len(df), "customers": int(df.customer.nunique())}
    print(info)
    info |= {"segments": segment_customers(df), "repurchase": predict_repurchase(df)}
    (OUT / "summary.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
