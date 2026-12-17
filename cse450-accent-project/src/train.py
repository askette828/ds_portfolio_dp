"""Train and evaluate two compact tabular accent classifiers."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import (
    StratifiedGroupKFold,
    StratifiedShuffleSplit,
    StratifiedKFold,
    cross_val_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
RANDOM_STATE = 450


def find_data_file() -> Path:
    files = sorted(DATA_DIR.glob("*.csv"))
    if len(files) != 1:
        raise SystemExit(
            f"Expected exactly one CSV in {DATA_DIR}; found {len(files)}. "
            "Run `python src/download_data.py` or leave only the intended CSV."
        )
    return files[0]


def pick_target(frame: pd.DataFrame) -> str:
    candidates = ["language", "accent", "label", "target", "class"]
    for name in candidates:
        matches = [col for col in frame.columns if str(col).lower() == name]
        if matches:
            return matches[0]
    non_numeric = frame.select_dtypes(exclude=np.number).columns.tolist()
    if len(non_numeric) == 1:
        return non_numeric[0]
    raise SystemExit("Could not identify the accent target column; name it language/accent/label.")


def pick_group(frame: pd.DataFrame, target: str) -> str | None:
    for col in frame.columns:
        lowered = str(col).lower()
        if col != target and any(token in lowered for token in ("speaker", "subject", "talker")):
            return col
    return None


def clean_frame(frame: pd.DataFrame, target: str, group: str | None) -> tuple[pd.DataFrame, list[str]]:
    working = frame.copy()
    before = len(working)
    working = working.replace([np.inf, -np.inf], np.nan).dropna(subset=[target])
    feature_columns = [col for col in working.columns if col not in (target, group)]
    numeric_features = working[feature_columns].apply(pd.to_numeric, errors="coerce")
    valid_rows = numeric_features.notna().any(axis=1)
    working = working.loc[valid_rows].copy()
    working[feature_columns] = numeric_features.loc[working.index]
    print(f"Rows before cleaning: {before}; after invalid-target/empty-feature removal: {len(working)}")
    return working, feature_columns


def split_data(X, y, groups):
    if groups is not None:
        # StratifiedGroupKFold keeps speakers out of both partitions when IDs exist.
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        train_idx, test_idx = next(splitter.split(X, y, groups))
        return train_idx, test_idx, "StratifiedGroupKFold"
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    train_idx, test_idx = next(splitter.split(X, y))
    return train_idx, test_idx, "StratifiedShuffleSplit"


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    data_file = find_data_file()
    raw = pd.read_csv(data_file)
    print(f"\nData file: {data_file.name}")
    print(f"Shape: {raw.shape}")
    print("\nData types:\n", raw.dtypes.to_string())
    print("\nMissing values:\n", raw.isna().sum().to_string())

    target = pick_target(raw)
    group = pick_group(raw, target)
    cleaned, feature_columns = clean_frame(raw, target, group)
    print(f"\nTarget column: {target}")
    print("Class counts:\n", cleaned[target].value_counts().to_string())
    print(f"Speaker/group column: {group or 'none found'}")

    labels = LabelEncoder()
    y = labels.fit_transform(cleaned[target].astype(str))
    X = cleaned[feature_columns].apply(pd.to_numeric, errors="coerce")
    groups = cleaned[group].astype(str).to_numpy() if group else None
    train_idx, test_idx, split_method = split_data(X, y, groups)
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    models = {
        "logistic_regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
        ]),
        "random_forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1, class_weight="balanced")),
        ]),
        "rbf_svm": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", SVC(C=2, kernel="rbf", class_weight="balanced", random_state=RANDOM_STATE)),
        ]),
    }

    all_metrics = {"data_file": data_file.name, "target": target, "group": group, "split": split_method,
                   "n_rows_after_cleaning": len(cleaned), "n_features": len(feature_columns),
                   "classes": labels.classes_.tolist(), "class_counts": cleaned[target].value_counts().to_dict()}
    predictions = {}
    cv = (StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
          if groups is not None else StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE))
    cv_scores = {}
    for name, model in models.items():
        cv_scores[name] = cross_val_score(model, X_train, y_train, groups=groups[train_idx] if groups is not None else None,
                                          cv=cv, scoring="f1_macro", n_jobs=1).tolist()
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        predictions[name] = pred
        precision, recall, f1, _ = precision_recall_fscore_support(y_test, pred, average=None, zero_division=0)
        report = classification_report(y_test, pred, target_names=labels.classes_, output_dict=True, zero_division=0)
        all_metrics[name] = {"cv_macro_f1_mean": float(np.mean(cv_scores[name])),
                             "cv_macro_f1_folds": cv_scores[name],
                             "accuracy": accuracy_score(y_test, pred),
                             "macro_precision": report["macro avg"]["precision"],
                             "macro_recall": report["macro avg"]["recall"],
                             "macro_f1": report["macro avg"]["f1-score"],
                             "weighted_precision": report["weighted avg"]["precision"],
                             "weighted_recall": report["weighted avg"]["recall"],
                             "weighted_f1": report["weighted avg"]["f1-score"],
                             "per_class": {str(label): {"precision": float(p), "recall": float(r), "f1": float(f)}
                                           for label, p, r, f in zip(labels.classes_, precision, recall, f1)}}

    best_name = max(models, key=lambda name: all_metrics[name]["cv_macro_f1_mean"])
    cm = confusion_matrix(y_test, predictions[best_name])
    ConfusionMatrixDisplay(cm, display_labels=labels.classes_).plot(cmap="Blues", values_format="d", xticks_rotation=45)
    plt.title(f"Accent confusion matrix: {best_name}")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=180)
    plt.close()

    pairs = []
    for actual, predicted in np.argwhere(cm > 0):
        if actual != predicted:
            pairs.append({"actual": labels.classes_[actual], "predicted": labels.classes_[predicted], "count": int(cm[actual, predicted])})
    pd.DataFrame(pairs, columns=["actual", "predicted", "count"]).sort_values("count", ascending=False).to_csv(RESULTS_DIR / "top_misclassifications.csv", index=False)
    all_metrics["selected_model_for_confusion_matrix"] = best_name
    joblib.dump({"model": models[best_name], "classes": labels.classes_.tolist(), "features": feature_columns}, RESULTS_DIR / "model.joblib")
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(all_metrics, indent=2, default=str))
    print(f"\nBest training CV macro-F1 model: {best_name}")
    print(json.dumps({name: all_metrics[name]["macro_f1"] for name in models}, indent=2))
    print(f"Saved outputs in {RESULTS_DIR}")


if __name__ == "__main__":
    main()
