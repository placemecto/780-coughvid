"""Regularized logistic-regression baseline for HeAR embeddings."""

from __future__ import annotations

from pathlib import Path

import joblib
from sklearn.preprocessing import StandardScaler

from models.config import LOGISTIC_REGRESSION_SETTINGS
from utils.evaluation import ExperimentData, ModelResult, finish_result


def train_logistic_regression(data: ExperimentData) -> ModelResult:
    X_train = data.features[data.train]
    X_validation = data.features[data.validation]
    X_test = data.features[data.test]
    y_train = data.labels[data.train]

    #Apply standard scaling to X
    # Train the scaler, which standarizes all the features to have mean=0 and unit variance.
    sc = StandardScaler()
    sc.fit(X_train)

    # Apply the scaler to the X training data
    X_train = sc.transform(X_train)

    # Apply the SAME scaler to the X validation data
    X_validation = sc.transform(X_validation)

    # Apply the SAME scaler to the X test data
    X_test = sc.transform(X_test)

    #Randomly oversample the data to mitigate class imbalance. Previously we did undersampling which hurt the size of our dataset.
    from imblearn.over_sampling import SMOTE
    from collections import Counter
    print("Before oversampling:", Counter(y_train))
    smote = SMOTE(
        random_state=131
    )
    X_train, y_train = smote.fit_resample(X_train, y_train)
    print("After oversampling:", Counter(y_train))

    from sklearn.linear_model import LogisticRegression
    lr = LogisticRegression(l1_ratio=0, #L2 penalty
                                  class_weight = 'balanced',
                                  random_state = 131,
                                  solver = 'saga') #recommended for large scale data
    lr.fit(X_train, y_train)
    return finish_result(
        name="Logistic regression", model=lr, scaler=sc,
        config=LOGISTIC_REGRESSION_SETTINGS.copy(), data=data,
        validation_scores=lr.predict_proba(X_validation)[:, 1],
        test_scores=lr.predict_proba(X_test)[:, 1],
    )


def save_logistic_regression(result: ModelResult, output_path: str | Path) -> Path:
    path = Path(output_path); path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": result.model, "scaler": result.scaler,
                 "threshold": result.threshold, "config": result.config}, path)
    return path
