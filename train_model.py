import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib


def main() -> None:
    # Load dataset
    df = pd.read_csv("loan_approval_dataset.csv")

    # Normalise column names (strip any accidental whitespace)
    df.columns = df.columns.str.strip()

    # Drop identifier column if present
    if "loan_id" in df.columns:
        df = df.drop("loan_id", axis=1)

    # Clean string columns and encode target
    if "loan_status" in df.columns:
        df["loan_status"] = df["loan_status"].astype(str).str.strip()
    if "education" in df.columns:
        df["education"] = df["education"].astype(str).str.strip()
    if "self_employed" in df.columns:
        df["self_employed"] = df["self_employed"].astype(str).str.strip()

    df["loan_status"] = df["loan_status"].map({"Approved": 1, "Rejected": 0})
    # Drop rows where target could not be mapped
    df = df.dropna(subset=["loan_status"])

    # Encode self_employed to match API
    df["self_employed"] = df["self_employed"].map({"Yes": 1, "No": 0})

    # Encode education to match API (two dummy columns, drop original)
    df["education_Graduate"] = (df["education"] == "Graduate").astype(int)
    df["education_Not Graduate"] = (df["education"] == "Not Graduate").astype(int)
    df = df.drop("education", axis=1)

    # Split features and target
    X = df.drop("loan_status", axis=1)
    y = df["loan_status"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Simple RandomForest model (as described in README)
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    # Optional: print accuracy so user can see training quality
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Validation accuracy: {acc:.4f}")

    # Save model with expected filename
    joblib.dump(model, "Loan_approval_prediction.pkl")
    print("Saved model to Loan_approval_prediction.pkl")


if __name__ == "__main__":
    main()

