"""Regularized logistic-regression baseline for HeAR embeddings."""

from __future__ import annotations

from pathlib import Path

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from models.config import LOGISTIC_REGRESSION_SETTINGS
from utils.evaluation import ExperimentData, ModelResult, finish_result


def train_logistic_regression(data: ExperimentData) -> ModelResult:
    scaler = StandardScaler().fit(data.features[data.train])
    features = scaler.transform(data.features)
    model = LogisticRegression(**LOGISTIC_REGRESSION_SETTINGS)
    model.fit(features[data.train], data.labels[data.train])
    return finish_result(
        name="Logistic regression", model=model, scaler=scaler,
        config=LOGISTIC_REGRESSION_SETTINGS.copy(), data=data,
        validation_scores=model.predict_proba(features[data.validation])[:, 1],
        test_scores=model.predict_proba(features[data.test])[:, 1],
    )


def save_logistic_regression(result: ModelResult, output_path: str | Path) -> Path:
    path = Path(output_path); path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": result.model, "scaler": result.scaler,
                 "threshold": result.threshold, "config": result.config}, path)
    return path
