import os
import json
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression

import joblib
import matplotlib.pyplot as plt

try:
    import seaborn as sns
    HAS_SNS = True
except Exception:
    HAS_SNS = False

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:
    HAS_XGB = False

OUTPUT_DIR = "outputs"
M2_SEL_PARQUET = os.path.join(OUTPUT_DIR, "module2_features_selected.parquet")
M2_SEL_CSV = os.path.join(OUTPUT_DIR, "module2_features_selected.csv")
OUT_MODELS_PKL = os.path.join(OUTPUT_DIR, "module4_models.joblib")
OUT_METRICS_JSON = os.path.join(OUTPUT_DIR, "module4_metrics.json")
FIG_DIR = os.path.join(OUTPUT_DIR, "graphs")

MAX_JOBS = 1
CV_FOLDS = 3
USE_RF_RANDOM_SEARCH = True
USE_XGB = True

def read_module2_selected():
    if os.path.isfile(M2_SEL_PARQUET):
        return pd.read_parquet(M2_SEL_PARQUET)
    if os.path.isfile(M2_SEL_CSV):
        return pd.read_csv(M2_SEL_CSV, encoding="utf-8")
    raise FileNotFoundError(f"Module2 selected features not found:\n{M2_SEL_PARQUET}\n{M2_SEL_CSV}")

def infer_modal_columns(df):
    drop = {"user_id", "gse_label"}
    cols = [c for c in df.columns if c not in drop]
    text_cols, img_cols, other_cols = [], [], []
    for c in cols:
        cl = c.lower()
        if cl.startswith(("bert_", "liwc_", "nrc_")):
            text_cols.append(c)
        elif cl.startswith("df_") or cl in ["left_eye_ratio", "right_eye_ratio", "mouth_ratio"]:
            img_cols.append(c)
        else:
            other_cols.append(c)
    return text_cols, img_cols, other_cols

def clean_numeric(df_sub):
    X = df_sub.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return X.values.astype(np.float32)

def modality_activity_score(X):
    if X.shape[1] == 0:
        return np.zeros((X.shape[0],), dtype=np.float32)
    return np.mean(np.abs(X), axis=1).astype(np.float32)

def compute_adaptive_weights(text_activity, img_activity, eps=1e-6):
    n = len(text_activity)
    wt = np.full(n, 0.6, dtype=np.float32)
    wi = np.full(n, 0.6, dtype=np.float32)
    text_missing = text_activity <= eps
    img_missing = img_activity <= eps
    wt[text_missing & ~img_missing] = 0.2
    wi[text_missing & ~img_missing] = 1.0
    wt[~text_missing & img_missing] = 1.0
    wi[~text_missing & img_missing] = 0.2
    wt[text_missing & img_missing] = 0.2
    wi[text_missing & img_missing] = 0.2
    return wt, wi

def plot_confusion_matrix(cm, labels, title, out_path):
    plt.figure(figsize=(6, 5))
    if HAS_SNS:
        sns.heatmap(cm, annot=True, fmt="d", xticklabels=labels, yticklabels=labels)
    else:
        plt.imshow(cm, interpolation="nearest")
        plt.xticks(range(len(labels)), labels, rotation=45)
        plt.yticks(range(len(labels)), labels)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                plt.text(j, i, str(cm[i, j]), ha="center", va="center")
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)

    df = read_module2_selected()
    df.columns = [c.strip() for c in df.columns]

    if "gse_label" not in df.columns:
        raise ValueError("Expected column 'gse_label' in module2 output.")
    if "user_id" not in df.columns:
        df["user_id"] = np.arange(len(df))

    y = df["gse_label"].astype(str).fillna("Unknown")

    text_cols, img_cols, other_cols = infer_modal_columns(df)

    Xt = clean_numeric(df[text_cols]) if text_cols else np.zeros((len(df), 0), dtype=np.float32)
    Xi = clean_numeric(df[img_cols]) if img_cols else np.zeros((len(df), 0), dtype=np.float32)
    Xo = clean_numeric(df[other_cols]) if other_cols else np.zeros((len(df), 0), dtype=np.float32)
    Ximg = np.concatenate([Xi, Xo], axis=1) if (Xi.shape[1] + Xo.shape[1]) > 0 else np.zeros((len(df), 0), dtype=np.float32)

    idx = np.arange(len(df))
    tr_idx, te_idx = train_test_split(idx, test_size=0.30, random_state=42, stratify=y)
    ytr, yte = y.iloc[tr_idx], y.iloc[te_idx]

    if Xt.shape[1] > 0:
        scaler_t = StandardScaler(with_mean=True, with_std=True)
        Xt_scaled = scaler_t.fit_transform(Xt)
        pca_dim = int(min(50, Xt_scaled.shape[1]))
        if pca_dim >= 2 and pca_dim < Xt_scaled.shape[1]:
            pca = PCA(n_components=pca_dim, random_state=42)
            Xt_pca = pca.fit_transform(Xt_scaled).astype(np.float32)
        else:
            pca = None
            Xt_pca = Xt_scaled.astype(np.float32)
    else:
        scaler_t, pca = None, None
        Xt_pca = np.zeros((len(df), 0), dtype=np.float32)

    if Ximg.shape[1] > 0:
        scaler_i = StandardScaler(with_mean=True, with_std=True)
        Ximg_scaled = scaler_i.fit_transform(Ximg).astype(np.float32)
    else:
        scaler_i = None
        Ximg_scaled = np.zeros((len(df), 0), dtype=np.float32)

    t_act = modality_activity_score(Xt_pca)
    i_act = modality_activity_score(Ximg_scaled)
    wt, wi = compute_adaptive_weights(t_act, i_act, eps=1e-6)

    Xt_w = Xt_pca * wt.reshape(-1, 1) if Xt_pca.shape[1] > 0 else Xt_pca
    Xi_w = Ximg_scaled * wi.reshape(-1, 1) if Ximg_scaled.shape[1] > 0 else Ximg_scaled
    X_fused = np.concatenate([Xt_w, Xi_w], axis=1).astype(np.float32)

    scaler_f = StandardScaler(with_mean=True, with_std=True)
    X_fused_scaled = scaler_f.fit_transform(X_fused).astype(np.float32)

    Xtr, Xte = X_fused_scaled[tr_idx], X_fused_scaled[te_idx]

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=42)

    rf = RandomForestClassifier(random_state=42, n_jobs=1, class_weight="balanced_subsample")

    if USE_RF_RANDOM_SEARCH:
        rf_param_dist = {
            "n_estimators": [150, 250, 400, 600],
            "max_depth": [None, 10, 15, 25],
            "min_samples_leaf": [1, 2, 4],
            "max_features": ["sqrt", "log2"]
        }
        rf_search = RandomizedSearchCV(
            rf,
            param_distributions=rf_param_dist,
            n_iter=12,
            cv=cv,
            scoring="accuracy",
            n_jobs=MAX_JOBS,
            verbose=1,
            random_state=42,
            pre_dispatch="1*n_jobs",
            error_score="raise"
        )
    else:
        rf_grid = {
            "n_estimators": [200, 400],
            "max_depth": [None, 15],
            "min_samples_leaf": [1, 2],
            "max_features": ["sqrt"]
        }
        rf_search = GridSearchCV(
            rf,
            rf_grid,
            cv=cv,
            scoring="accuracy",
            n_jobs=MAX_JOBS,
            verbose=1,
            pre_dispatch="1*n_jobs",
            error_score="raise"
        )

    rf_search.fit(Xtr, ytr)
    best_rf = rf_search.best_estimator_

    ada = AdaBoostClassifier(random_state=42)
    ada_grid = {
        "n_estimators": [100, 200, 300],
        "learning_rate": [0.3, 0.6, 1.0]
    }
    ada_search = GridSearchCV(
        ada,
        ada_grid,
        cv=cv,
        scoring="accuracy",
        n_jobs=MAX_JOBS,
        verbose=1,
        pre_dispatch="1*n_jobs",
        error_score="raise"
    )
    ada_search.fit(Xtr, ytr)
    best_ada = ada_search.best_estimator_

    best_xgb = None
    if USE_XGB and HAS_XGB:
        xgb = XGBClassifier(
            objective="multi:softprob",
            eval_metric="mlogloss",
            random_state=42,
            n_jobs=1
        )
        xgb_param_dist = {
            "n_estimators": [200, 400, 600],
            "max_depth": [3, 5, 7],
            "learning_rate": [0.03, 0.05, 0.1],
            "subsample": [0.8, 0.9, 1.0],
            "colsample_bytree": [0.8, 0.9, 1.0],
            "reg_lambda": [0.5, 1.0, 2.0]
        }
        xgb_search = RandomizedSearchCV(
            xgb,
            param_distributions=xgb_param_dist,
            n_iter=10,
            cv=cv,
            scoring="accuracy",
            n_jobs=MAX_JOBS,
            verbose=1,
            random_state=42,
            pre_dispatch="1*n_jobs",
            error_score="raise"
        )
        xgb_search.fit(Xtr, ytr)
        best_xgb = xgb_search.best_estimator_

    estimators = [("rf", best_rf), ("ada", best_ada)]
    if best_xgb is not None:
        estimators.append(("xgb", best_xgb))

    stack = StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(max_iter=5000, class_weight="balanced"),
        passthrough=True,
        n_jobs=1
    )
    stack.fit(Xtr, ytr)

    def eval_model(name, model):
        pred = model.predict(Xte)
        acc = float(accuracy_score(yte, pred))
        pr, rc, f1, _ = precision_recall_fscore_support(yte, pred, average="macro", zero_division=0)
        rep = classification_report(yte, pred, output_dict=True, zero_division=0)
        cm = confusion_matrix(yte, pred)
        return {
            "name": name,
            "accuracy": acc,
            "precision_macro": float(pr),
            "recall_macro": float(rc),
            "f1_macro": float(f1),
            "report": rep,
            "confusion_matrix": cm.tolist()
        }, cm

    results = []
    cms = {}

    r_rf, cm_rf = eval_model("RandomForest", best_rf)
    results.append(r_rf)
    cms["RandomForest"] = cm_rf

    r_ada, cm_ada = eval_model("AdaBoost", best_ada)
    results.append(r_ada)
    cms["AdaBoost"] = cm_ada

    if best_xgb is not None:
        r_xgb, cm_xgb = eval_model("XGBoost", best_xgb)
        results.append(r_xgb)
        cms["XGBoost"] = cm_xgb

    r_st, cm_st = eval_model("StackingEnsemble", stack)
    results.append(r_st)
    cms["StackingEnsemble"] = cm_st

    names = [r["name"] for r in results]
    accs = [r["accuracy"] for r in results]

    plt.figure(figsize=(8, 4))
    plt.bar(names, accs)
    plt.ylim(0, 1.0)
    plt.ylabel("Accuracy")
    plt.title("Module 4 – Model Accuracy Comparison (70/30 split)")
    for i, a in enumerate(accs):
        plt.text(i, a + 0.02, f"{a:.3f}", ha="center", fontsize=9)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "module4_accuracy_comparison.png"), dpi=200)
    plt.close()

    labels_sorted = sorted(list(set(y.astype(str).tolist())))
    for k, cm in cms.items():
        plot_confusion_matrix(cm, labels_sorted, f"Module 4 – Confusion Matrix ({k})", os.path.join(FIG_DIR, f"module4_cm_{k}.png"))

    out = {
        "split": {"train": 0.70, "test": 0.30, "random_state": 42, "stratified": True},
        "feature_counts": {
            "text_cols": len(text_cols),
            "img_cols": len(img_cols),
            "other_cols": len(other_cols),
            "text_pca_dim": int(Xt_pca.shape[1]),
            "img_dim": int(Ximg_scaled.shape[1]),
            "fused_dim": int(X_fused.shape[1])
        },
        "adaptive_weighting": {
            "rule": "If modality activity ~ 0 -> weight reduced; otherwise balanced",
            "example_weights": {"balanced": [0.6, 0.6], "text_missing": [0.2, 1.0], "img_missing": [1.0, 0.2]}
        },
        "models": results
    }

    with open(OUT_METRICS_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    joblib.dump(
        {
            "text_cols": text_cols,
            "img_cols": img_cols,
            "other_cols": other_cols,
            "scaler_text": scaler_t,
            "pca_text": pca,
            "scaler_img": scaler_i,
            "scaler_fused": scaler_f,
            "best_rf": best_rf,
            "best_ada": best_ada,
            "best_xgb": best_xgb,
            "stack_model": stack
        },
        OUT_MODELS_PKL
    )

    print("Module 4 completed.")
    for r in results:
        print(f"{r['name']}: acc={r['accuracy']:.4f}, f1_macro={r['f1_macro']:.4f}")
    print("Saved metrics:", OUT_METRICS_JSON)
    print("Saved models :", OUT_MODELS_PKL)
    print("Saved graphs :", FIG_DIR)

if __name__ == "__main__":
    main()