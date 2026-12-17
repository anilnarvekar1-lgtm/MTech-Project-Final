
import os
import json
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, StackingClassifier

import joblib

OUTPUT_DIR = "outputs"

M2_SEL_PARQUET = os.path.join(OUTPUT_DIR, "module2_features_selected.parquet")
M2_SEL_CSV     = os.path.join(OUTPUT_DIR, "module2_features_selected.csv")

M3_MODELS_PKL   = os.path.join(OUTPUT_DIR, "module3_models_v2.joblib")
M3_METRICS_JSON = os.path.join(OUTPUT_DIR, "module3_metrics_v2.json")


def read_module2():
    if os.path.isfile(M2_SEL_PARQUET):
        return pd.read_parquet(M2_SEL_PARQUET)
    if os.path.isfile(M2_SEL_CSV):
        return pd.read_csv(M2_SEL_CSV, encoding="utf-8")
    raise FileNotFoundError(
        f"Module2 output not found. Expected:\n{M2_SEL_PARQUET}\nOR\n{M2_SEL_CSV}"
    )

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

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df = read_module2()
    df.columns = [c.strip() for c in df.columns]

    if "gse_label" not in df.columns:
        raise ValueError("Expected column 'gse_label' in module2 output.")
    if "user_id" not in df.columns:
       
        df["user_id"] = np.arange(len(df))

    
    y = df["gse_label"].astype(str).fillna("Unknown")

   
    text_cols, img_cols, other_cols = infer_modal_columns(df)

    print("Detected features:")
    print("  text_cols :", len(text_cols))
    print("  img_cols  :", len(img_cols))
    print("  other_cols:", len(other_cols))

    
    Xt = clean_numeric(df[text_cols]) if text_cols else np.zeros((len(df), 0), dtype=np.float32)
    Xi = clean_numeric(df[img_cols])  if img_cols  else np.zeros((len(df), 0), dtype=np.float32)
    Xo = clean_numeric(df[other_cols]) if other_cols else np.zeros((len(df), 0), dtype=np.float32)

    
    idx = np.arange(len(df))
    tr_idx, te_idx = train_test_split(idx, test_size=0.30, random_state=42, stratify=y)

    ytr, yte = y.iloc[tr_idx], y.iloc[te_idx]

    
    if Xt.shape[1] > 0:
        scaler_t = StandardScaler(with_mean=True, with_std=True)
        Xt_scaled = scaler_t.fit_transform(Xt)

        
        pca_dim = int(min(200, Xt_scaled.shape[1], max(20, Xt_scaled.shape[1] // 4)))
        pca = PCA(n_components=pca_dim, random_state=42)
        Xt_pca = pca.fit_transform(Xt_scaled)

        
        base_svm = LinearSVC(class_weight="balanced", random_state=42)
        text_clf = CalibratedClassifierCV(base_svm, method="sigmoid", cv=3)

        Xt_tr, Xt_te = Xt_pca[tr_idx], Xt_pca[te_idx]
        text_clf.fit(Xt_tr, ytr)
    else:
        scaler_t, pca, text_clf = None, None, None
        Xt_pca = np.zeros((len(df), 0), dtype=np.float32)

    
    Ximg_tab = np.concatenate([Xi, Xo], axis=1) if (Xi.shape[1] + Xo.shape[1]) > 0 else np.zeros((len(df), 0))
    if Ximg_tab.shape[1] > 0:
        img_clf = RandomForestClassifier(
            n_estimators=800,
            max_depth=None,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced_subsample",
            min_samples_leaf=2
        )
        Ximg_tr, Ximg_te = Ximg_tab[tr_idx], Ximg_tab[te_idx]
        img_clf.fit(Ximg_tr, ytr)
    else:
        img_clf = None

    
    X_fused = np.concatenate([Xt_pca, Ximg_tab], axis=1).astype(np.float32)

    scaler_f = StandardScaler(with_mean=True, with_std=True)
    X_fused_scaled = scaler_f.fit_transform(X_fused)

    Xtr, Xte = X_fused_scaled[tr_idx], X_fused_scaled[te_idx]

    
    lr = LogisticRegression(max_iter=4000, class_weight="balanced", n_jobs=-1)
    gb = GradientBoostingClassifier(random_state=42)

    stack = StackingClassifier(
        estimators=[
            ("lr", lr),
            ("gb", gb),
        ],
        final_estimator=LogisticRegression(max_iter=4000, class_weight="balanced"),
        passthrough=True,
        n_jobs=-1
    )

    stack.fit(Xtr, ytr)
    pred = stack.predict(Xte)

    acc = float(accuracy_score(yte, pred))
    rep = classification_report(yte, pred, output_dict=True)
    cm  = confusion_matrix(yte, pred).tolist()

    import matplotlib.pyplot as plt

   
    plt.figure(figsize=(6, 4))
    plt.bar(["Stacking Ensemble"], [acc])
    plt.ylim(0, 1.0)
    plt.ylabel("Accuracy")
    plt.title("Module 3 – Multimodal Fusion Accuracy")

    plt.text(0, acc + 0.02, f"{acc:.3f}", ha="center", fontsize=10)

    plt.tight_layout()
    acc_img_path = os.path.join(OUTPUT_DIR, "module3_accuracy.png")
    plt.savefig(acc_img_path, dpi=200)
    plt.close()


    out = {
        "stacking_accuracy": acc,
        "classification_report": rep,
        "confusion_matrix": cm,
        "feature_counts": {
            "text_cols": len(text_cols),
            "img_cols": len(img_cols),
            "other_cols": len(other_cols),
            "text_pca_dim": int(Xt_pca.shape[1]),
            "fused_dim": int(X_fused.shape[1])
        }
    }

   
    joblib.dump(
        {
            "text_cols": text_cols,
            "img_cols": img_cols,
            "other_cols": other_cols,
            "scaler_text": scaler_t,
            "pca_text": pca,
            "text_model": text_clf,
            "img_model": img_clf,
            "scaler_fused": scaler_f,
            "stack_model": stack
        },
        M3_MODELS_PKL
    )

    with open(M3_METRICS_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("========================================")
    print("Module 3 (UPDATED) completed ")
    print("Stacking Accuracy:", acc)
    print("Saved models  :", M3_MODELS_PKL)
    print("Saved metrics :", M3_METRICS_JSON)
    print("========================================")


if __name__ == "__main__":
    main()
