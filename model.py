import os
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor, GradientBoostingRegressor
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, mean_absolute_error,
    mean_squared_error, r2_score
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

SECTORS = ["Agriculture", "Mining", "Electricity", "Household", "Other_Sectors"]
RANDOM_FOREST_FEATURES = ["Mining", "Household"]

CLASSIFIERS = {
    "Logistic Regression": LogisticRegression(max_iter=2000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced"),
    "Naive Bayes": GaussianNB(),
}

REGRESSORS = {
    "Linear Regression": LinearRegression(),
    "Decision Tree Regressor": DecisionTreeRegressor(max_depth=5, random_state=42),
    "Random Forest Regressor": RandomForestRegressor(n_estimators=200, random_state=42),
    "Gradient Boosting Regressor": GradientBoostingRegressor(random_state=42),
}


def load_water_dataset(path=None):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        path,
        os.path.join(base_dir, "Projecting Future Water Deamand(cleaned).csv"),
        os.path.join(base_dir, "Projecting Future Water Demand(cleaned).csv"),
        os.path.join(base_dir, "water_demand_cleaned.csv"),
        os.path.join(base_dir, "data", "Projecting Future Water Deamand(cleaned).csv"),
    ]
    # Streamlit file_uploader provides a file-like UploadedFile object.
    if path is not None and hasattr(path, "read"):
        path.seek(0)
        df = pd.read_csv(path)
    else:
        csv_path = next(
            (p for p in candidates if isinstance(p, (str, os.PathLike)) and os.path.isfile(p)),
            None
        )
        if csv_path is None:
            raise FileNotFoundError(
                "Cleaned water-demand CSV was not found. Upload it in the app or place "
                "'Projecting Future Water Deamand(cleaned).csv' beside app.py."
            )
        df = pd.read_csv(csv_path)
    df.columns = [str(c).strip() for c in df.columns]
    required = SECTORS + ["Year", "Total_Abstracted"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            "The dataset is missing required columns: " + ", ".join(missing) +
            ". Please check the CSV headers."
        )

    if "Flow_Type" in df.columns:
        mask = ~df["Flow_Type"].astype(str).str.contains(r"\btotal\b", case=False, na=False)
        df = df.loc[mask].copy()

    for col in required:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=required).copy()
    if len(df) < 12:
        raise ValueError(f"Only {len(df)} usable rows were found. At least 12 are recommended.")
    return df.sort_values("Year").reset_index(drop=True)


def _split_data(df):
    X = df[SECTORS].astype(float)
    y = (df["Total_Abstracted"] > df["Total_Abstracted"].median()).astype(int)
    counts = y.value_counts()
    stratify = y if len(counts) == 2 and counts.min() >= 2 else None
    return train_test_split(X, y, test_size=0.30, random_state=42, stratify=stratify)


def evaluate_classifiers(df):
    X = df[SECTORS].astype(float)
    y = (df["Total_Abstracted"] > df["Total_Abstracted"].median()).astype(int)
    counts = y.value_counts()
    stratify = y if len(counts) == 2 and counts.min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=stratify
    )

    results, details = [], {}
    for name, estimator in CLASSIFIERS.items():
        # Keep the original predictors for Logistic Regression, Decision Tree,
        # and Naive Bayes. Random Forest uses the selected two-sector inputs.
        if name == "Random Forest":
            feature_columns = RANDOM_FOREST_FEATURES
            X_train_model = X_train[feature_columns]
            X_test_model = X_test[feature_columns]
        else:
            feature_columns = SECTORS
            X_train_model = X_train
            X_test_model = X_test

        pipe = Pipeline([("scale", StandardScaler()), ("model", clone(estimator))])
        pipe.fit(X_train_model, y_train)
        pred = pipe.predict(X_test_model)
        if hasattr(pipe, "predict_proba"):
            score = pipe.predict_proba(X_test_model)[:, 1]
        else:
            score = pipe.decision_function(X_test_model)

        auc = roc_auc_score(y_test, score) if y_test.nunique() == 2 else np.nan
        results.append({
            "Model": name,
            "Accuracy (%)": round(accuracy_score(y_test, pred) * 100, 2),
            "Precision (%)": round(precision_score(y_test, pred, zero_division=0) * 100, 2),
            "Recall (%)": round(recall_score(y_test, pred, zero_division=0) * 100, 2),
            "F1-Score (%)": round(f1_score(y_test, pred, zero_division=0) * 100, 2),
            "ROC-AUC": round(float(auc), 4) if not np.isnan(auc) else np.nan,
        })
        fpr, tpr, thresholds = roc_curve(y_test, score) if y_test.nunique() == 2 else ([], [], [])
        details[name] = {
            "model": pipe,
            "feature_columns": feature_columns,
            "y_test": y_test.to_numpy(),
            "predictions": pred,
            "scores": score,
            "confusion_matrix": confusion_matrix(y_test, pred, labels=[0, 1]),
            "fpr": fpr,
            "tpr": tpr,
            "auc": auc,
        }
    return pd.DataFrame(results), details

def evaluate_regressors(df):
    X = df[SECTORS].astype(float)
    y = df["Total_Abstracted"].astype(float)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42
    )
    results, details = [], {}
    for name, estimator in REGRESSORS.items():
        pipe = Pipeline([("scale", StandardScaler()), ("model", clone(estimator))])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
        results.append({
            "Model": name,
            "MAE": round(mean_absolute_error(y_test, pred), 2),
            "RMSE": round(rmse, 2),
            "R²": round(r2_score(y_test, pred), 4),
        })
        details[name] = {
            "model": pipe, "actual": y_test.to_numpy(), "predicted": pred
        }
    return pd.DataFrame(results), details


def project_sectors_and_demand(df, start_year=2025, end_year=2029, growth_multiplier=1.0):
    annual = df.groupby("Year")[SECTORS].mean().reset_index().sort_values("Year")
    future_years = np.arange(start_year, end_year + 1)
    output = {"Year": future_years}
    for sector in SECTORS:
        fitted = LinearRegression().fit(annual[["Year"]], annual[sector])
        output[sector] = np.maximum(
            fitted.predict(pd.DataFrame({"Year": future_years})) * growth_multiplier, 0
        ).round(2)

    projected = pd.DataFrame(output)
    projected["Projected_Sector_Sum"] = projected[SECTORS].sum(axis=1).round(2)

    # Classifier labels and probabilities are estimated from projected sector values.
    class_table, detail = evaluate_classifiers(df)
    rf_detail = detail["Random Forest"]
    rf = rf_detail["model"]
    rf_features = rf_detail["feature_columns"]
    projected["High_Demand_Prob"] = rf.predict_proba(projected[rf_features])[:, 1] * 100
    projected["Demand_Status"] = np.where(
        rf.predict(projected[rf_features]) == 1, "High Demand", "Low Demand"
    )
    projected["High_Demand_Prob"] = projected["High_Demand_Prob"].round(2)
    return projected
