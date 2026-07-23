"""Rebuild the Angular data file from saved final-model artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd

from utils.evaluation import (
    ModelResult,
    classification_metrics,
    export_research_results,
    prepare_hear_experiment,
    results_table,
)


def _sklearn_result(key: str, name: str, artifact: Path, data) -> ModelResult:
    saved = joblib.load(artifact)
    features = saved["scaler"].transform(data.features)
    model = saved["model"]
    score = model.predict_proba if hasattr(model, "predict_proba") else model.decision_function
    validation = score(features[data.validation])
    test = score(features[data.test])
    if validation.ndim == 2:
        validation, test = validation[:, 1], test[:, 1]
    threshold = float(saved["threshold"])
    return ModelResult(
        name=name, model=model, scaler=saved["scaler"], config=saved["config"],
        threshold=threshold, validation_scores=validation, test_scores=test,
        y_validation=data.labels[data.validation], y_test=data.labels[data.test],
        metrics=classification_metrics(data.labels[data.test], test, threshold),
    )


def _keras_result(data, history_path: Path | None, *, prefix: str = "hear") -> ModelResult:
    # Import TensorFlow lazily so exporter unit tests do not require it.
    if prefix == "hear":
        import tf_keras as keras
    else:
        from tensorflow import keras

    artifact_dir = ROOT / "outputs/final_models"
    preprocessing = np.load(artifact_dir / f"{prefix}_keras_mlp_preprocessing.npz")
    features = ((data.features - preprocessing["scaler_mean"]) / preprocessing["scaler_scale"]).astype(np.float32)
    model = keras.models.load_model(artifact_dir / f"{prefix}_keras_mlp.keras", compile=False)
    validation = model.predict(features[data.validation], batch_size=256, verbose=0).ravel()
    test = model.predict(features[data.test], batch_size=256, verbose=0).ravel()
    threshold = float(preprocessing["threshold"])
    settings = json.loads((artifact_dir / f"{prefix}_keras_mlp_settings.json").read_text())
    history = pd.read_csv(history_path) if history_path and history_path.exists() else None
    return ModelResult(
        name="Keras MLP", model=model, scaler=None, config=settings,
        threshold=threshold, validation_scores=validation, test_scores=test,
        y_validation=data.labels[data.validation], y_test=data.labels[data.test],
        metrics=classification_metrics(data.labels[data.test], test, threshold), history=history,
    )


def build_payload(output: Path, history_path: Path | None = None) -> Path:
    metadata_path = ROOT / "data/embeddings/hear_metadata.csv"
    data = prepare_hear_experiment(ROOT / "data/embeddings/hear.npy", metadata_path)
    wav_metadata_path = ROOT / "data/embeddings/wav2vec2_metadata.csv"
    wav_data = prepare_hear_experiment(ROOT / "data/embeddings/wav2vec2.npy", wav_metadata_path)
    for field in ("labels", "train", "validation", "test"):
        if not np.array_equal(getattr(data, field), getattr(wav_data, field)):
            raise RuntimeError(f"HeAR and Wav2Vec2 differ in {field}; comparison is not paired")
    hear_results = {
        "logistic_regression": _sklearn_result(
            "logistic_regression", "Logistic regression",
            ROOT / "outputs/final_models/hear_logistic_regression.joblib", data,
        ),
        "svm": _sklearn_result(
            "svm", "RBF-SVM", ROOT / "outputs/final_models/hear_rbf_svm.joblib", data,
        ),
        "mlp": _keras_result(data, history_path),
    }
    wav_history = ROOT / "outputs/final_models/wav2vec2_keras_mlp_history.csv"
    wav_results = {
        "logistic_regression": _sklearn_result(
            "logistic_regression", "Logistic regression",
            ROOT / "outputs/final_models/wav2vec2_logistic_regression.joblib", wav_data,
        ),
        "svm": _sklearn_result(
            "svm", "RBF-SVM", ROOT / "outputs/final_models/wav2vec2_rbf_svm.joblib", wav_data,
        ),
        "mlp": _keras_result(wav_data, wav_history, prefix="wav2vec2"),
    }
    comparison_rows = []
    for embedding, embedding_results in (("HeAR", hear_results), ("Wav2Vec2", wav_results)):
        for key, result in embedding_results.items():
            comparison_rows.append({"model": key, "embedding": embedding, **result.metrics})
    pd.DataFrame(comparison_rows).to_csv(
        ROOT / "outputs/embedding_model_comparison.csv", index=False
    )
    results_table({
        result.name: result for result in hear_results.values()
    }).to_csv(ROOT / "outputs/final_model_comparison.csv")
    results_table({
        f"Wav2Vec2 {result.name.lower()}": result for result in wav_results.values()
    }).to_csv(ROOT / "outputs/wav2vec2_final_model_comparison.csv")
    return export_research_results(
        data, hear_results, output, full_metadata=pd.read_csv(metadata_path),
        embedding_comparisons={
            key: {"hear": hear_results[key], "wav2vec2": wav_results[key]}
            for key in hear_results
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "webapp/public/data/results.json")
    parser.add_argument("--history", type=Path, default=ROOT / "outputs/final_models/hear_keras_mlp_history.csv")
    args = parser.parse_args()
    print(build_payload(args.output, args.history))
