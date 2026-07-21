"""Tuned nonlinear RBF-SVM classifier for HeAR embeddings."""

from __future__ import annotations

from pathlib import Path

import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from models.config import RBF_SVM_SETTINGS
from utils.evaluation import ExperimentData, ModelResult, finish_result


def train_rbf_svm(data: ExperimentData) -> ModelResult:
    scaler = StandardScaler().fit(data.features[data.train])
    features = scaler.transform(data.features)
    model = SVC(**RBF_SVM_SETTINGS)
    model.fit(features[data.train], data.labels[data.train])
    return finish_result(
        name="RBF-SVM", model=model, scaler=scaler,
        config=RBF_SVM_SETTINGS.copy(), data=data,
        validation_scores=model.decision_function(features[data.validation]),
        test_scores=model.decision_function(features[data.test]),
    )


def save_rbf_svm(result: ModelResult, output_path: str | Path) -> Path:
    path = Path(output_path); path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": result.model, "scaler": result.scaler,
                 "threshold": result.threshold, "config": result.config}, path)
    return path
