"""
PRODUCTION-LEVEL FRAUD DETECTION MACHINE LEARNING SYSTEM
Dataset: Credit Card Fraud Detection – 2013 European Cardholders

Steps:
  1. Load & Explore Dataset
  2. Preprocessing (scaling, splitting, SMOTE)
  3. Train 4 Models (LR, RF, XGBoost, Gradient Boosting)
  4. Evaluate with imbalanced-class metrics
  5. Auto-select best model
  6. Threshold tuning
  7. Real-time fraud alert function
"""

import warnings
warnings.filterwarnings("ignore")

import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score,
    roc_curve, precision_recall_curve, confusion_matrix,
    classification_report
)
from imblearn.over_sampling import SMOTE

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("[WARNING] XGBoost not installed. Substituting HistGradientBoostingClassifier.")

RANDOM_STATE = 42
TEST_SIZE    = 0.20
OUTPUT_DIR   = "fraud_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)


# ─────────────────────────────────────────────────────────────
# STEP 1 — LOAD & EXPLORE DATASET
# ─────────────────────────────────────────────────────────────

def load_dataset(filepath: str) -> pd.DataFrame:
    print("\n" + "="*65)
    print("  STEP 1 — LOAD & EXPLORE DATASET")
    print("="*65)

    fraud_detection = pd.read_csv(filepath)

    print(f"\n  Shape   : {fraud_detection.shape[0]:,} rows x {fraud_detection.shape[1]} columns")
    print(f"\n  Columns : {list(fraud_detection.columns)}")

    class_counts = fraud_detection["Class"].value_counts()
    class_pct    = fraud_detection["Class"].value_counts(normalize=True) * 100

    print("\n  Class Distribution:")
    print(f"    Non-Fraud (0) : {class_counts[0]:>7,}  ({class_pct[0]:.4f}%)")
    print(f"    Fraud     (1) : {class_counts[1]:>7,}  ({class_pct[1]:.4f}%)")
    print(f"    Imbalance Ratio : {class_counts[0]/class_counts[1]:.1f}:1")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].bar(["Non-Fraud", "Fraud"], class_counts.values, color=["steelblue", "crimson"])
    axes[0].set_title("Class Distribution (Count)")
    axes[0].set_ylabel("Count")
    for i, v in enumerate(class_counts.values):
        axes[0].text(i, v + 500, f"{v:,}", ha="center", fontweight="bold")
    axes[1].pie(class_counts.values, labels=["Non-Fraud", "Fraud"],
                autopct="%1.3f%%", colors=["steelblue", "crimson"],
                startangle=90, explode=(0, 0.1))
    axes[1].set_title("Class Distribution (Proportion)")
    plt.suptitle("Credit Card Fraud — Class Imbalance", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/01_class_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n  [Saved] {OUTPUT_DIR}/01_class_distribution.png")

    return fraud_detection


# ─────────────────────────────────────────────────────────────
# STEP 2 — PREPROCESSING
# ─────────────────────────────────────────────────────────────

def preprocess(fraud_detection: pd.DataFrame):
    print("\n" + "="*65)
    print("  STEP 2 — DATA PREPROCESSING")
    print("="*65)

    # Missing values
    missing = fraud_detection.isnull().sum()
    if missing.sum() == 0:
        print("\n  [2a] No missing values found.")
    else:
        print(f"\n  [2a] Missing values:\n{missing[missing > 0]}")
        for col in missing[missing > 0].index:
            fraud_detection[col].fillna(fraud_detection[col].median(), inplace=True)
        print("       Imputed with column median.")

    # Scale Amount and Time
    scaler = StandardScaler()
    fraud_detection["Amount_Scaled"] = scaler.fit_transform(fraud_detection[["Amount"]])
    fraud_detection["Time_Scaled"]   = scaler.fit_transform(fraud_detection[["Time"]])
    fraud_detection.drop(["Amount", "Time"], axis=1, inplace=True)
    print("\n  [2b] Amount and Time scaled. V1-V28 are already PCA-normalised.")

    # Features and target
    X = fraud_detection.drop("Class", axis=1)
    y = fraud_detection["Class"]
    feature_cols = X.columns.tolist()
    print(f"\n  [2c] X: {X.shape}  |  y: {y.shape}")

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"\n  [2d] Train: {X_train.shape[0]:,} samples | Fraud: {y_train.sum():,}")
    print(f"       Test : {X_test.shape[0]:,} samples  | Fraud: {y_test.sum():,}")

    # SMOTE on training data only
    sm = SMOTE(random_state=RANDOM_STATE, k_neighbors=5)
    X_train_sm, y_train_sm = sm.fit_resample(X_train, y_train)
    sm_counts = pd.Series(y_train_sm).value_counts()
    print(f"\n  [2e] SMOTE applied (training only):")
    print(f"       Before -> Non-Fraud: {y_train.value_counts()[0]:,} | Fraud: {y_train.value_counts()[1]:,}")
    print(f"       After  -> Non-Fraud: {sm_counts[0]:,} | Fraud: {sm_counts[1]:,}")

    return X_train_sm, X_test, y_train_sm, y_test, X_train, y_train, feature_cols


# ─────────────────────────────────────────────────────────────
# STEP 3 — BUILD & TRAIN MODELS
# ─────────────────────────────────────────────────────────────

def build_models(pos_neg_ratio: float) -> dict:
    models = {}

    models["Logistic Regression"] = LogisticRegression(
        C=0.01,
        solver="saga",
        class_weight="balanced",
        max_iter=1000,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    models["Random Forest"] = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_split=10,
        min_samples_leaf=4,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    if XGBOOST_AVAILABLE:
        models["XGBoost"] = XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=pos_neg_ratio,
            eval_metric="aucpr",
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
    else:
        models["XGBoost (GBM fallback)"] = HistGradientBoostingClassifier(
            max_iter=100,
            learning_rate=0.05,
            max_depth=5,
            min_samples_leaf=4,
            class_weight="balanced",
            random_state=RANDOM_STATE
        )

    models["Gradient Boosting"] = HistGradientBoostingClassifier(
        max_iter=100,
        learning_rate=0.05,
        max_depth=5,
        min_samples_leaf=4,
        class_weight="balanced",
        random_state=RANDOM_STATE
    )

    return models


def train_models(models: dict, X_train, y_train, X_test, y_test) -> dict:
    print("\n" + "="*65)
    print("  STEP 3 — TRAINING MODELS")
    print("="*65)

    results = {}
    for name, model in models.items():
        print(f"\n  > Training: {name} ...")
        model.fit(X_train, y_train)
        results[name] = {
            "model":   model,
            "y_pred":  model.predict(X_test),
            "y_proba": model.predict_proba(X_test)[:, 1],
        }
        print(f"    Done.")

    return results


# ─────────────────────────────────────────────────────────────
# STEP 4 — EVALUATION
# ─────────────────────────────────────────────────────────────

def evaluate_models(results: dict, y_test: pd.Series) -> pd.DataFrame:
    print("\n" + "="*65)
    print("  STEP 4 — MODEL EVALUATION")
    print("="*65)

    rows = []
    for name, res in results.items():
        yp, ypr = res["y_pred"], res["y_proba"]
        rows.append({
            "Model"    : name,
            "Accuracy" : round(accuracy_score(y_test, yp),           4),
            "Precision": round(precision_score(y_test, yp),          4),
            "Recall"   : round(recall_score(y_test, yp),             4),
            "F1"       : round(f1_score(y_test, yp),                 4),
            "ROC-AUC"  : round(roc_auc_score(y_test, ypr),           4),
            "AUPRC"    : round(average_precision_score(y_test, ypr), 4),
        })
        print(f"\n  {name}")
        report = classification_report(y_test, yp, target_names=["Non-Fraud", "Fraud"])
        print("    " + report.replace("\n", "\n    "))

    comparison_df = pd.DataFrame(rows).set_index("Model")
    print("\n" + "-"*65)
    print("  COMPARISON TABLE")
    print("-"*65)
    print(comparison_df.to_string())

    return comparison_df


def plot_evaluation(results: dict, y_test: pd.Series):
    model_names = list(results.keys())
    n_models    = len(model_names)
    colors      = plt.cm.Set2(np.linspace(0, 1, n_models))

    # ROC Curves
    fig, ax = plt.subplots(figsize=(9, 6))
    for (name, res), color in zip(results.items(), colors):
        fpr, tpr, _ = roc_curve(y_test, res["y_proba"])
        auc_val     = roc_auc_score(y_test, res["y_proba"])
        ax.plot(fpr, tpr, label=f"{name}  (AUC={auc_val:.4f})", color=color, lw=2)
    ax.plot([0,1],[0,1], "k--", lw=1, label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — All Models")
    ax.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/04_roc_curves.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n  [Saved] {OUTPUT_DIR}/04_roc_curves.png")

    # Precision-Recall Curves
    fig, ax = plt.subplots(figsize=(9, 6))
    for (name, res), color in zip(results.items(), colors):
        precision, recall, _ = precision_recall_curve(y_test, res["y_proba"])
        auprc = average_precision_score(y_test, res["y_proba"])
        ax.plot(recall, precision, label=f"{name}  (AUPRC={auprc:.4f})", color=color, lw=2)
    prevalence = y_test.mean()
    ax.axhline(y=prevalence, color="k", linestyle="--", lw=1,
               label=f"Random (AUPRC={prevalence:.4f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve — All Models")
    ax.legend(loc="upper right", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/04_pr_curves.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Saved] {OUTPUT_DIR}/04_pr_curves.png")

    # Confusion Matrices
    fig, axes = plt.subplots(1, n_models, figsize=(5*n_models, 4))
    if n_models == 1:
        axes = [axes]
    for ax, (name, res) in zip(axes, results.items()):
        cm = confusion_matrix(y_test, res["y_pred"])
        sns.heatmap(cm, annot=True, fmt=",d", cmap="Blues", ax=ax,
                    xticklabels=["Non-Fraud","Fraud"],
                    yticklabels=["Non-Fraud","Fraud"], cbar=False)
        tn, fp, fn, tp = cm.ravel()
        ax.set_title(f"{name}\nTP={tp} FN={fn} FP={fp} TN={tn}", fontsize=9)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    plt.suptitle("Confusion Matrices", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/04_confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Saved] {OUTPUT_DIR}/04_confusion_matrices.png")


# ─────────────────────────────────────────────────────────────
# STEP 5 — BEST MODEL SELECTION
# ─────────────────────────────────────────────────────────────

def select_best_model(comparison_df: pd.DataFrame, results: dict) -> tuple:
    print("\n" + "="*65)
    print("  STEP 5 — BEST MODEL SELECTION")
    print("="*65)

    scores = (
        comparison_df["Recall"] * 0.40 +
        comparison_df["AUPRC"]  * 0.35 +
        comparison_df["F1"]     * 0.25
    )

    print("\n  Composite Scores (Recall x0.4 + AUPRC x0.35 + F1 x0.25):")
    for name, score in scores.items():
        marker = " * BEST" if name == scores.idxmax() else ""
        print(f"    {name:<30}: {score:.4f}{marker}")

    best_name  = scores.idxmax()
    best_model = results[best_name]["model"]

    print(f"\n  Best Model : {best_name}")
    print(f"  Recall     : {comparison_df.loc[best_name,'Recall']:.4f}")
    print(f"  AUPRC      : {comparison_df.loc[best_name,'AUPRC']:.4f}")
    print(f"  F1         : {comparison_df.loc[best_name,'F1']:.4f}")

    return best_name, best_model


# ─────────────────────────────────────────────────────────────
# STEP 6 — THRESHOLD TUNING
# ─────────────────────────────────────────────────────────────

def tune_threshold(best_model, X_test, y_test, best_name: str) -> float:
    print("\n" + "="*65)
    print("  STEP 6 — THRESHOLD TUNING")
    print("="*65)

    y_proba    = best_model.predict_proba(X_test)[:, 1]
    thresholds = np.arange(0.1, 0.91, 0.05)

    records = []
    for thr in thresholds:
        y_pred_thr = (y_proba >= thr).astype(int)
        records.append({
            "Threshold": round(thr, 2),
            "Precision": round(precision_score(y_test, y_pred_thr, zero_division=0), 4),
            "Recall"   : round(recall_score(y_test, y_pred_thr,    zero_division=0), 4),
            "F1"       : round(f1_score(y_test, y_pred_thr,        zero_division=0), 4),
        })

    thr_df = pd.DataFrame(records).set_index("Threshold")
    print(f"\n  Threshold Analysis — {best_name}:")
    print(thr_df.to_string())

    optimal_threshold = thr_df["F1"].idxmax()
    best_row          = thr_df.loc[optimal_threshold]
    print(f"\n  Optimal Threshold : {optimal_threshold}")
    print(f"  Precision         : {best_row['Precision']:.4f}")
    print(f"  Recall            : {best_row['Recall']:.4f}")
    print(f"  F1                : {best_row['F1']:.4f}")

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(thr_df.index, thr_df["Precision"], "b-o", label="Precision", lw=2, markersize=5)
    ax.plot(thr_df.index, thr_df["Recall"],    "r-o", label="Recall",    lw=2, markersize=5)
    ax.plot(thr_df.index, thr_df["F1"],        "g-o", label="F1 Score",  lw=2, markersize=5)
    ax.axvline(x=optimal_threshold, color="purple", linestyle="--", lw=2,
               label=f"Optimal = {optimal_threshold}")
    ax.axvline(x=0.5, color="gray", linestyle=":", lw=1.5, label="Default = 0.5")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Score")
    ax.set_title(f"Threshold Tuning — {best_name}")
    ax.legend()
    ax.set_ylim(0, 1.05)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/06_threshold_tuning.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n  [Saved] {OUTPUT_DIR}/06_threshold_tuning.png")

    return float(optimal_threshold)


# ─────────────────────────────────────────────────────────────
# STEP 7 — REAL-TIME FRAUD ALERT
# ─────────────────────────────────────────────────────────────

class FraudDetectionService:
    def __init__(self, model, threshold: float, feature_cols: list, scaler=None):
        self.model        = model
        self.threshold    = threshold
        self.feature_cols = feature_cols
        self.scaler       = scaler

    def preprocess_transaction(self, transaction_data: dict) -> np.ndarray:
        df = pd.DataFrame([transaction_data])
        if "Amount" in df.columns:
            df["Amount_Scaled"] = self.scaler.transform(df[["Amount"]]) if self.scaler else df["Amount"]
            df.drop("Amount", axis=1, inplace=True)
        if "Time" in df.columns:
            df["Time_Scaled"] = self.scaler.transform(df[["Time"]]) if self.scaler else df["Time"]
            df.drop("Time", axis=1, inplace=True)
        for col in self.feature_cols:
            if col not in df.columns:
                df[col] = 0.0
        return df[self.feature_cols].values

    def fraud_alert(self, transaction_data: dict) -> dict:
        X                 = self.preprocess_transaction(transaction_data)
        fraud_probability = float(self.model.predict_proba(X)[0, 1])
        is_fraud          = fraud_probability >= self.threshold

        if fraud_probability >= 0.8:
            risk_level         = "HIGH"
            action_recommended = "Block transaction immediately. Notify customer and fraud team."
        elif is_fraud:
            risk_level         = "MEDIUM"
            action_recommended = "Flag for manual review. Add step-up authentication."
        else:
            risk_level         = "LOW"
            action_recommended = "Approve transaction. Continue monitoring."

        return {
            "alert_status"      : "FRAUD ALERT" if is_fraud else "SAFE TRANSACTION",
            "fraud_probability" : round(fraud_probability, 6),
            "threshold_used"    : self.threshold,
            "risk_level"        : risk_level,
            "action_recommended": action_recommended,
            "is_fraud"          : bool(is_fraud),
        }

    def batch_score(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]


def demonstrate_fraud_alert(service: FraudDetectionService,
                             X_test: pd.DataFrame,
                             y_test: pd.Series):
    print("\n" + "="*65)
    print("  STEP 7 — REAL-TIME FRAUD ALERT DEMO")
    print("="*65)

    fraud_idx = y_test[y_test == 1].index[0]
    safe_idx  = y_test[y_test == 0].index[0]

    for label, idx in [("KNOWN FRAUD", fraud_idx), ("KNOWN SAFE", safe_idx)]:
        result = service.fraud_alert(X_test.loc[idx].to_dict())
        print(f"\n  [{label}]")
        print(f"    Status      : {result['alert_status']}")
        print(f"    Probability : {result['fraud_probability']:.6f}")
        print(f"    Threshold   : {result['threshold_used']}")
        print(f"    Risk Level  : {result['risk_level']}")
        print(f"    Action      : {result['action_recommended']}")


# ─────────────────────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────────────────────

def main(dataset_path: str = "fraud_detection.csv"):
    fraud_detection = load_dataset(dataset_path)

    (X_train_sm, X_test, y_train_sm, y_test,
     X_train_raw, y_train_raw, feature_cols) = preprocess(fraud_detection)

    pos_neg_ratio = y_train_raw.value_counts()[0] / y_train_raw.value_counts()[1]
    models        = build_models(pos_neg_ratio)
    results       = train_models(models, X_train_sm, y_train_sm, X_test, y_test)

    comparison_df         = evaluate_models(results, y_test)
    plot_evaluation(results, y_test)
    best_name, best_model = select_best_model(comparison_df, results)
    optimal_threshold     = tune_threshold(best_model, X_test, y_test, best_name)

    service = FraudDetectionService(
        model=best_model,
        threshold=optimal_threshold,
        feature_cols=feature_cols,
    )
    demonstrate_fraud_alert(service, X_test, y_test)

    print("\n" + "="*65)
    print("  FINAL SUMMARY")
    print("="*65)
    print(f"\n  Best Model : {best_name}")
    print(f"  Threshold  : {optimal_threshold}")
    print(f"  Recall     : {comparison_df.loc[best_name,'Recall']:.4f}")
    print(f"  AUPRC      : {comparison_df.loc[best_name,'AUPRC']:.4f}")
    print(f"  F1         : {comparison_df.loc[best_name,'F1']:.4f}")
    print(f"\n  Output saved to: ./{OUTPUT_DIR}/")
    print("  Pipeline complete.\n")

    return service, comparison_df


if __name__ == "__main__":
    dataset_path = sys.argv[1] if len(sys.argv) > 1 else "fraud_detection.csv"
    service, results = main(dataset_path)