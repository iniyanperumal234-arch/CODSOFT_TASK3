import argparse
from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "Churn_Modelling.csv"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "churn_model.joblib"
TARGET = "Exited"
DROP_COLUMNS = ["RowNumber", "CustomerId", "Surname", TARGET]

def main():
    parser = argparse.ArgumentParser(description="Train customer churn model.")
    parser.add_argument("--data", default=str(DATA), help="Path to Churn_Modelling.csv")
    args = parser.parse_args()
    df = pd.read_csv(args.data)
    if TARGET not in df.columns:
        raise ValueError(f"Dataset must contain target column '{TARGET}'.")
    y = df[TARGET].astype(int)
    X = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns])
    if y.nunique() != 2:
        raise ValueError("Exited target must contain both 0 (stay) and 1 (churn).")
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = X.select_dtypes(exclude=["number"]).columns.tolist()
    numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocess = ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical)
    ])
    model = Pipeline([
        ("preprocess", preprocess),
        ("classifier", RandomForestClassifier(n_estimators=350, min_samples_leaf=2,
            class_weight="balanced", random_state=42, n_jobs=-1))
    ])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    print(f"Records used: {len(df):,}")
    print(f"Train records: {len(X_train):,} | Test records: {len(X_test):,}")
    print(f"Accuracy: {accuracy_score(y_test, pred):.4f}")
    print(f"ROC-AUC: {roc_auc_score(y_test, proba):.4f}")
    print("\\nClassification report:\\n", classification_report(y_test, pred, target_names=["Stay", "Churn"], zero_division=0))
    print("Confusion matrix [stay, churn]:\\n", confusion_matrix(y_test, pred))
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": model, "features": X.columns.tolist()}, MODEL_PATH)
    print(f"\\nSaved model to: {MODEL_PATH}")

if __name__ == "__main__":
    main()
