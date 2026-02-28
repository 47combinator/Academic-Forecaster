"""
preprocess.py - Data Preprocessing & Feature Engineering (v3 - Lean)
Academic Performance Forecasting & Risk Analytics System
Removed low-impact features: school, Pstatus, higher, guardian,
famsize, reason, health, nursery, and weak derived features.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib
import os

DATA_PATH = os.path.join(os.path.dirname(__file__), "student_data.csv")
OUTPUT_DIR = os.path.dirname(__file__)

CATEGORY_BINS = [-1, 9, 13, 15, 20]
CATEGORY_LABELS = ["At Risk", "Pass", "First Class", "Distinction"]

BINARY_COLS = ["schoolsup", "famsup", "paid", "activities",
               "internet", "romantic"]
NOMINAL_COLS = ["sex", "address", "Mjob", "Fjob"]
NUMERIC_COLS = [
    "age", "Medu", "Fedu", "traveltime", "studytime", "failures",
    "famrel", "freetime", "goout", "Dalc", "Walc",
    "absences", "G1", "G2",
]


def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    df.dropna(how="all", inplace=True)
    return df


def create_target(df):
    df = df.copy()
    df["performance_category"] = pd.cut(
        df["G3"], bins=CATEGORY_BINS, labels=CATEGORY_LABELS
    )
    return df


def handle_missing(df):
    df = df.copy()
    for col in df.select_dtypes(include="number").columns:
        if df[col].isnull().sum() > 0:
            df[col].fillna(df[col].median(), inplace=True)
    for col in df.select_dtypes(include="object").columns:
        if df[col].isnull().sum() > 0:
            df[col].fillna(df[col].mode()[0], inplace=True)
    return df


def engineer_features(df):
    """Feature engineering - only high-impact derived features."""
    df = df.copy()

    # Convert scales to real-world values
    travel_hours_map = {1: 0.2, 2: 0.4, 3: 0.75, 4: 1.0}
    df["travel_hours_weekly"] = df["traveltime"].map(travel_hours_map)

    # Age features
    df["age_squared"] = df["age"] ** 2

    # Core grade features (all high impact)
    df["grade_trend"] = df["G2"] - df["G1"]
    df["avg_prev_grades"] = (df["G1"] + df["G2"]) / 2.0
    df["grade_product"] = df["G1"] * df["G2"]
    df["grade_max"] = df[["G1", "G2"]].max(axis=1)
    df["grade_min"] = df[["G1", "G2"]].min(axis=1)
    df["grade_range"] = df["grade_max"] - df["grade_min"]
    df["weighted_grade"] = 0.4 * df["G1"] + 0.6 * df["G2"]

    # Study & efficiency
    df["study_efficiency"] = df["studytime"] / (df["failures"] + 1)
    df["study_social_ratio"] = df["studytime"] / (df["goout"] + 0.5)
    df["net_study_time"] = df["studytime"] - df["traveltime"]

    # Family background
    df["parent_edu_avg"] = (df["Medu"] + df["Fedu"]) / 2.0
    df["parent_edu_max"] = df[["Medu", "Fedu"]].max(axis=1)
    df["parent_edu_diff"] = abs(df["Medu"] - df["Fedu"])

    # Risk indicators
    df["total_alcohol"] = df["Dalc"] + df["Walc"]
    df["alcohol_index"] = (df["Dalc"] + df["Walc"]) / 2.0
    df["social_index"] = (df["freetime"] + df["goout"]) / 2.0
    df["absence_rate"] = df["absences"] / (df["absences"].max() + 1)

    # Risk composite (high impact)
    df["risk_composite"] = df["failures"] * 2 + df["absences"] / 10.0 + df["alcohol_index"]

    return df


def encode_features(df):
    df = df.copy()

    # Binary yes/no -> 0/1
    for col in BINARY_COLS:
        df[col] = df[col].map({"yes": 1, "no": 0})

    # Support score
    df["support_score"] = (df["schoolsup"] + df["famsup"] + df["paid"] +
                           df["activities"] + df["internet"])

    # Parent involvement
    df["parent_involvement"] = df["parent_edu_avg"] * df["support_score"]

    # Family stability
    df["family_stability"] = df["famrel"]

    # Label-encode nominal columns
    label_encoders = {}
    for col in NOMINAL_COLS:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le

    # Feature columns
    engineered_cols = [
        "travel_hours_weekly", "age_squared",
        "grade_trend", "avg_prev_grades", "grade_product", "grade_max",
        "grade_min", "grade_range", "weighted_grade",
        "study_efficiency", "study_social_ratio", "net_study_time",
        "parent_edu_avg", "parent_edu_max", "parent_edu_diff",
        "total_alcohol", "alcohol_index", "social_index", "absence_rate",
        "risk_composite",
        "support_score", "parent_involvement", "family_stability",
    ]
    feature_cols = NUMERIC_COLS + BINARY_COLS + NOMINAL_COLS + engineered_cols
    X = df[feature_cols].copy()
    y = df["performance_category"]

    # Encode target
    target_le = LabelEncoder()
    y_encoded = target_le.fit_transform(y)
    label_encoders["__target__"] = target_le

    # Scale numerics
    scaler = StandardScaler()
    scale_cols = NUMERIC_COLS + engineered_cols
    X[scale_cols] = scaler.fit_transform(X[scale_cols])

    return X, y_encoded, label_encoders, scaler, list(X.columns)


def run_preprocessing(test_size=0.2, random_state=42):
    print("=" * 60)
    print("STEP 1 -- Loading data")
    df = load_data()
    print(f"  Loaded {len(df)} rows, {len(df.columns)} columns")

    print("\nSTEP 2 -- Handling missing values")
    missing_before = df.isnull().sum().sum()
    df = handle_missing(df)
    print(f"  Missing values fixed: {missing_before}")

    print("\nSTEP 3 -- Creating target variable")
    df = create_target(df)
    print(df["performance_category"].value_counts().to_string())

    print("\nSTEP 4 -- Feature engineering (lean)")
    df = engineer_features(df)

    print("\nSTEP 5 -- Encoding & scaling")
    X, y, label_encoders, scaler, feature_names = encode_features(df)
    print(f"  Feature matrix shape: {X.shape}")
    print(f"  Target classes: {label_encoders['__target__'].classes_}")

    print("\nSTEP 6 -- Train / Test split (stratified)")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y,
    )
    print(f"  Train: {X_train.shape[0]}  |  Test: {X_test.shape[0]}")

    artifacts = {
        "label_encoders": label_encoders,
        "scaler": scaler,
        "feature_names": feature_names,
    }
    artifact_path = os.path.join(OUTPUT_DIR, "preprocessor.pkl")
    joblib.dump(artifacts, artifact_path)
    print(f"\n[OK] Preprocessing artifacts saved -> {artifact_path}")

    return X_train, X_test, y_train, y_test, artifacts


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, arts = run_preprocessing()
    print(f"\nFeatures ({len(arts['feature_names'])}): {arts['feature_names']}")
