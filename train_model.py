"""
train_models.py
Trains Random Forest (baseline) and XGBoost (primary) classifiers on the
synthetic vision dataset. Applies GridSearchCV with 5-fold cross-validation
for hyperparameter tuning. Saves best models to disk.
"""

import numpy as np
import pandas as pd
import json
import joblib
import os
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix
)
from xgboost import XGBClassifier
import warnings
warnings.filterwarnings("ignore")

FEATURES = [
    "snellen_score",
    "snellen_accuracy",
    "landolt_accuracy",
    "avg_response_ms",
    "difficulty_threshold",
    "lens_power_chosen",
]

CLASS_NAMES = [
    "Normal Vision",
    "Mild Myopia",
    "Moderate Myopia",
    "Hyperopia",
    "Suspected Astigmatism",
]


def load_data():
    df = pd.read_csv("data/vision_dataset.csv")
    X = df[FEATURES].values
    y = df["label"].values
    return X, y, df


def evaluate_model(model, X_test, y_test, name):
    y_pred = model.predict(X_test)
    acc   = accuracy_score(y_test, y_pred)
    prec  = precision_score(y_test, y_pred, average="macro")
    rec   = recall_score(y_test, y_pred, average="macro")
    f1    = f1_score(y_test, y_pred, average="macro")

    print(f"\n{'='*50}")
    print(f"  {name} — Test Set Results")
    print(f"{'='*50}")
    print(f"  Accuracy  : {acc*100:.1f}%")
    print(f"  Precision : {prec*100:.1f}%")
    print(f"  Recall    : {rec*100:.1f}%")
    print(f"  F1-Score  : {f1*100:.1f}%")
    print(f"\n{classification_report(y_test, y_pred, target_names=CLASS_NAMES)}")

    cm = confusion_matrix(y_test, y_pred)
    print("Confusion Matrix:")
    print(cm)

    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


def train_random_forest(X_train, y_train):
    print("\n🌲 Training Random Forest with GridSearchCV...")

    param_grid = {
        "n_estimators":    [50, 100, 200, 300],
        "max_depth":       [None, 5, 10, 15],
        "min_samples_split":[2, 5, 10],
        "max_features":    ["sqrt", "log2"],
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rf_base = RandomForestClassifier(random_state=42, n_jobs=-1)

    grid_search = GridSearchCV(
        rf_base, param_grid,
        cv=cv, scoring="accuracy",
        n_jobs=-1, verbose=0
    )
    grid_search.fit(X_train, y_train)

    print(f"  Best params : {grid_search.best_params_}")
    print(f"  Best CV acc : {grid_search.best_score_*100:.1f}%")

    return grid_search.best_estimator_


def train_xgboost(X_train, y_train):
    print("\n⚡ Training XGBoost with GridSearchCV...")

    param_grid = {
        "n_estimators":      [50, 100, 200, 300],
        "max_depth":         [3, 5, 6, 8],
        "learning_rate":     [0.01, 0.05, 0.1, 0.2],
        "subsample":         [0.7, 0.8, 1.0],
        "colsample_bytree":  [0.7, 0.8, 1.0],
        "reg_alpha":         [0, 0.1, 1.0],
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    xgb_base = XGBClassifier(
        random_state=42,
        eval_metric="mlogloss",
        verbosity=0,
        use_label_encoder=False,
    )

    grid_search = GridSearchCV(
        xgb_base, param_grid,
        cv=cv, scoring="accuracy",
        n_jobs=-1, verbose=0
    )
    grid_search.fit(X_train, y_train)

    print(f"  Best params : {grid_search.best_params_}")
    print(f"  Best CV acc : {grid_search.best_score_*100:.1f}%")

    return grid_search.best_estimator_


def get_feature_importance(model, model_name):
    importances = model.feature_importances_
    fi = dict(zip(FEATURES, [round(float(v), 4) for v in importances]))
    fi_sorted = dict(sorted(fi.items(), key=lambda x: x[1], reverse=True))
    print(f"\n📊 Feature Importance — {model_name}:")
    for feat, imp in fi_sorted.items():
        bar = "█" * int(imp * 50)
        print(f"  {feat:<25} {imp:.4f}  {bar}")
    return fi_sorted


def main():
    # ── Load data ──────────────────────────────────────────────────────────────
    X, y, df = load_data()
    print(f"✅ Loaded dataset: {X.shape[0]} samples, {X.shape[1]} features")

    # ── Train/test split (80/20 stratified) ───────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    print(f"   Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

    # ── Feature scaling ────────────────────────────────────────────────────────
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    # ── Train models ───────────────────────────────────────────────────────────
    rf_model  = train_random_forest(X_train_sc, y_train)
    xgb_model = train_xgboost(X_train_sc, y_train)

    # ── Evaluate ───────────────────────────────────────────────────────────────
    rf_metrics  = evaluate_model(rf_model,  X_test_sc, y_test, "Random Forest")
    xgb_metrics = evaluate_model(xgb_model, X_test_sc, y_test, "XGBoost")

    # ── Feature importance ─────────────────────────────────────────────────────
    rf_fi  = get_feature_importance(rf_model,  "Random Forest")
    xgb_fi = get_feature_importance(xgb_model, "XGBoost")

    # ── Save models ────────────────────────────────────────────────────────────
    os.makedirs("models", exist_ok=True)
    joblib.dump(rf_model,  "models/random_forest.pkl")
    joblib.dump(xgb_model, "models/xgboost.pkl")
    joblib.dump(scaler,    "models/scaler.pkl")
    print("\n✅ Models saved to models/")

    # ── Save metadata ──────────────────────────────────────────────────────────
    metadata = {
        "features": FEATURES,
        "classes":  CLASS_NAMES,
        "rf_metrics":  {k: round(v, 4) for k, v in rf_metrics.items()},
        "xgb_metrics": {k: round(v, 4) for k, v in xgb_metrics.items()},
        "rf_feature_importance":  rf_fi,
        "xgb_feature_importance": xgb_fi,
    }
    with open("models/metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    print("✅ Metadata saved to models/metadata.json")

    print("\n" + "="*50)
    print("  COMPARISON SUMMARY")
    print("="*50)
    print(f"  {'Metric':<15} {'Random Forest':>15} {'XGBoost':>12}")
    print(f"  {'-'*44}")
    for metric in ["accuracy", "precision", "recall", "f1"]:
        rf_val  = rf_metrics[metric]*100
        xgb_val = xgb_metrics[metric]*100
        diff    = xgb_val - rf_val
        sign    = "+" if diff > 0 else ""
        print(f"  {metric.capitalize():<15} {rf_val:>14.1f}% {xgb_val:>11.1f}%  ({sign}{diff:.1f}%)")

    print(f"\n  🏆 Primary model: XGBoost")


if __name__ == "__main__":
    main()