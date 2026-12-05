"""
Shared metrics script by abdelhadi ;)
this file contains the functions that are used to evaluate the models and compare them.

how to use this file:
for each model u want to evaluate u need to import this file and the call the fucntions in it 
like this "from metrices import evaluate, plot_confusion, plot_roc, plot_gains, compare"

"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, roc_curve,
                             ConfusionMatrixDisplay)


def get_scores(model, X):
    """Churn probability for each customer (column 1 = class 'churn')."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)  #  SVM without probability=True


def evaluate(model, X_test, y_test, name="model", threshold=0.5):
    """Main function: returns one row of the comparison table."""
    scores = get_scores(model, X_test)
    if hasattr(model, "predict_proba"):
        y_pred = (scores >= threshold).astype(int)
    else:
        y_pred = model.predict(X_test)
    return {
        "model": name,
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, scores),
    }


def plot_confusion(model, X_test, y_test, name="model", threshold=0.5, ax=None):
    """2x2 table: real (rows) vs predicted (columns)."""
    scores = get_scores(model, X_test)
    y_pred = (scores >= threshold).astype(int) if hasattr(model, "predict_proba") else model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    ConfusionMatrixDisplay(cm, display_labels=["Stays", "Churns"]).plot(ax=ax, colorbar=False)
    (ax or plt.gca()).set_title(f"Confusion matrix: {name}")
    return cm


def plot_roc(models, X_test, y_test, ax=None):
    """ROC curves of several models. models = {"name": fitted_model, ...}"""
    ax = ax or plt.gca()
    for name, model in models.items():
        scores = get_scores(model, X_test)
        fpr, tpr, _ = roc_curve(y_test, scores)
        ax.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc_score(y_test, scores):.3f})")
    ax.plot([0, 1], [0, 1], "k--", label="Random (AUC = 0.5)")
    ax.set_xlabel("False positive rate (loyal customers wrongly flagged)")
    ax.set_ylabel("True positive rate = recall (churners caught)")
    ax.set_title("ROC curve")
    ax.legend()


def gains_table(y_test, scores, n_bins=10):
    """Sort customers from most to least risky, cut into 10 groups (deciles),
    and count what share of all churners we catch by contacting the top k groups."""
    df = pd.DataFrame({"y": np.asarray(y_test), "score": scores})
    df = df.sort_values("score", ascending=False).reset_index(drop=True)
    df["decile"] = pd.qcut(df.index, n_bins, labels=range(1, n_bins + 1))
    t = df.groupby("decile", observed=True)["y"].agg(customers="count", churners="sum")
    t["pct_customers_contacted"] = t["customers"].cumsum() / t["customers"].sum()
    t["pct_churners_caught"] = t["churners"].cumsum() / t["churners"].sum()
    t["lift"] = t["pct_churners_caught"] / t["pct_customers_contacted"]
    return t


def plot_gains(models, X_test, y_test, ax=None):
    """Cumulative gains curve of several models."""
    ax = ax or plt.gca()
    for name, model in models.items():
        t = gains_table(y_test, get_scores(model, X_test))
        ax.plot([0, *t["pct_customers_contacted"]], [0, *t["pct_churners_caught"]], marker="o", label=name)
    ax.plot([0, 1], [0, 1], "k--", label="Random")
    ax.set_xlabel("Share of customers contacted (riskiest first)")
    ax.set_ylabel("Share of all churners caught")
    ax.set_title("Cumulative gains curve")
    ax.legend()


def compare(results):
    return pd.DataFrame(results).set_index("model").sort_values("roc_auc", ascending=False).round(3)
