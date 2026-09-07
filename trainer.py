from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
import numpy as np


def train_classification_models(X, y, preprocessor, models):

    # Stratified split requires every class to have at least 2 members.
    # Fall back to a plain (non-stratified) split when that isn't true,
    # so a dataset with rare/singleton classes doesn't crash the app.
    class_counts = y.value_counts()
    can_stratify = class_counts.min() >= 2

    if not can_stratify:
        rare_classes = class_counts[class_counts < 2].index.tolist()
        print(
            f"Warning: classes with fewer than 2 samples found ({rare_classes}). "
            "Falling back to a non-stratified train/test split."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y if can_stratify else None
    )

    results = []

    for name, model in models.items():

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", model)
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(
                y_test, predictions, average="weighted", zero_division=0
            ),
            "Recall": recall_score(
                y_test, predictions, average="weighted", zero_division=0
            ),
            "F1 Score": f1_score(
                y_test, predictions, average="weighted", zero_division=0
            )
        })

    return results


def train_regression_models(X, y, preprocessor, models):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    results = []

    for name, model in models.items():

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", model)
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        rmse = np.sqrt(mean_squared_error(y_test, predictions))

        results.append({
            "Model": name,
            "MAE": mean_absolute_error(y_test, predictions),
            "RMSE": rmse,
            "R2 Score": r2_score(y_test, predictions)
        })

    return results
