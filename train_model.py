"""
train_model.py - XGBoost Training with SMOTE + Calibration (v2 - Enhanced)
Academic Performance Forecasting & Risk Analytics System
"""

import numpy as np
import os
import joblib
from collections import Counter
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    classification_report, confusion_matrix,
)
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from preprocess import run_preprocessing

OUTPUT_DIR = os.path.dirname(__file__)


def train_model():
    # 1. Preprocess
    X_train, X_test, y_train, y_test, artifacts = run_preprocessing()
    target_le = artifacts["label_encoders"]["__target__"]
    n_classes = len(target_le.classes_)
    print(f"\nTarget classes: {list(target_le.classes_)}")
    print(f"Class distribution before SMOTE: {dict(Counter(y_train))}")

    # 2. SMOTE oversampling to balance classes
    print("\n" + "=" * 60)
    print("STEP 7 -- SMOTE oversampling for class balance")
    print("=" * 60)
    smote = SMOTE(random_state=42, k_neighbors=3)
    X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)
    print(f"  Before: {dict(Counter(y_train))}")
    print(f"  After:  {dict(Counter(y_train_bal))}")

    # 3. Compute class weights for additional balancing
    class_counts = Counter(y_train)
    total = sum(class_counts.values())
    sample_weights_map = {c: total / (n_classes * cnt) for c, cnt in class_counts.items()}

    # 4. XGBoost with wider hyperparameter search
    base_model = XGBClassifier(
        objective="multi:softprob",
        num_class=n_classes,
        eval_metric="mlogloss",
        use_label_encoder=False,
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
    )

    param_distributions = {
        "n_estimators": [200, 300, 400, 500, 600, 800],
        "max_depth": [3, 4, 5, 6, 7, 8, 9],
        "learning_rate": [0.005, 0.01, 0.03, 0.05, 0.08, 0.1],
        "subsample": [0.6, 0.7, 0.8, 0.85, 0.9, 1.0],
        "colsample_bytree": [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        "gamma": [0, 0.05, 0.1, 0.2, 0.3, 0.5],
        "min_child_weight": [1, 2, 3, 5, 7],
        "reg_alpha": [0, 0.001, 0.01, 0.1, 0.5, 1],
        "reg_lambda": [0.5, 1, 1.5, 2, 3, 5],
        "scale_pos_weight": [1, 1.5, 2],
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    print("\n" + "=" * 60)
    print("STEP 8 -- Hyperparameter tuning (100 iterations, 5-fold CV)")
    print("=" * 60)

    search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=param_distributions,
        n_iter=100,
        scoring="f1_weighted",
        cv=cv,
        verbose=1,
        random_state=42,
        n_jobs=-1,
    )
    search.fit(X_train_bal, y_train_bal)

    best_model = search.best_estimator_
    print(f"\n[OK] Best params: {search.best_params_}")
    print(f"     Best CV F1 (weighted): {search.best_score_:.4f}")

    # 5. Calibrate probabilities for sharper confidence
    print("\n" + "=" * 60)
    print("STEP 9 -- Probability calibration (isotonic)")
    print("=" * 60)
    calibrated_model = CalibratedClassifierCV(
        best_model, method="isotonic", cv=3
    )
    calibrated_model.fit(X_train_bal, y_train_bal)
    print("  [OK] Calibration complete")

    # 6. Evaluate both models on test set
    print("\n" + "=" * 60)
    print("STEP 10 -- Evaluation on test set")
    print("=" * 60)

    for name, mdl in [("XGBoost (raw)", best_model),
                       ("XGBoost (calibrated)", calibrated_model)]:
        y_pred = mdl.predict(X_test)
        y_proba = mdl.predict_proba(X_test)

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="weighted")
        try:
            roc = roc_auc_score(y_test, y_proba, multi_class="ovr", average="weighted")
        except ValueError:
            roc = float("nan")

        # Average confidence on correct predictions
        correct_mask = y_pred == y_test
        avg_conf = np.mean(np.max(y_proba, axis=1))
        avg_correct_conf = np.mean(np.max(y_proba[correct_mask], axis=1)) if correct_mask.sum() > 0 else 0

        print(f"\n  --- {name} ---")
        print(f"  Accuracy        : {acc:.4f}")
        print(f"  F1 (weighted)   : {f1:.4f}")
        print(f"  ROC-AUC (OVR)   : {roc:.4f}")
        print(f"  Avg Confidence  : {avg_conf:.4f}")
        print(f"  Avg Conf (correct): {avg_correct_conf:.4f}")

    # Use calibrated model as final
    final_model = calibrated_model
    y_pred = final_model.predict(X_test)
    y_proba = final_model.predict_proba(X_test)

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="weighted")
    try:
        roc = roc_auc_score(y_test, y_proba, multi_class="ovr", average="weighted")
    except ValueError:
        roc = float("nan")

    print("\n--- Final Classification Report ---")
    print(classification_report(y_test, y_pred, target_names=target_le.classes_))

    cm = confusion_matrix(y_test, y_pred)
    print("--- Confusion Matrix ---")
    print(cm)

    # 7. Save
    model_path = os.path.join(OUTPUT_DIR, "model.pkl")
    joblib.dump(final_model, model_path)
    print(f"\n[OK] Model saved -> {model_path}")

    results = {
        "accuracy": acc,
        "f1_weighted": f1,
        "roc_auc": roc,
        "confusion_matrix": cm,
        "y_test": y_test,
        "y_pred": y_pred,
        "y_proba": y_proba,
        "target_classes": list(target_le.classes_),
        "feature_names": artifacts["feature_names"],
        "best_params": search.best_params_,
    }
    results_path = os.path.join(OUTPUT_DIR, "eval_results.pkl")
    joblib.dump(results, results_path)
    print(f"[OK] Evaluation results saved -> {results_path}")

    return final_model, results


if __name__ == "__main__":
    model, results = train_model()
    print("\n[DONE] Training complete!")
