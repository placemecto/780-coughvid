"""Shared data preparation, evaluation, and plotting for classifier experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class ExperimentData:
    features: np.ndarray
    labels: np.ndarray
    metadata: pd.DataFrame
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray
    quality_threshold: float


@dataclass
class ModelResult:
    name: str
    model: Any
    scaler: Any
    config: dict[str, Any]
    threshold: float
    validation_scores: np.ndarray
    test_scores: np.ndarray
    y_validation: np.ndarray
    y_test: np.ndarray
    metrics: dict[str, float]
    history: pd.DataFrame | None = None
    artifacts: dict[str, Any] = field(default_factory=dict)

    @property
    def test_predictions(self) -> np.ndarray:
        return (self.test_scores >= self.threshold).astype(np.int8)


def prepare_hear_experiment(
    embeddings_path: str | Path = "data/embeddings/hear.npy",
    metadata_path: str | Path = "data/embeddings/hear_metadata.csv",
    *,
    quality_threshold: float = 0.95,
    seed: int = 42,
) -> ExperimentData:
    """Load HeAR cache, filter cough quality, and create a shared 70/15/15 split."""
    features = np.load(embeddings_path, allow_pickle=False).astype(np.float32)
    metadata = pd.read_csv(metadata_path)
    if len(features) != len(metadata):
        raise ValueError("HeAR embeddings and metadata have different row counts")
    keep = (
        metadata["known_label"].isin(["healthy", "COVID-19"])
        & (pd.to_numeric(metadata["cough_detected"], errors="coerce") >= quality_threshold)
    ).to_numpy()
    features = features[keep]
    metadata = metadata.loc[keep].reset_index(drop=True)
    labels = (metadata["known_label"] == "COVID-19").to_numpy(np.int8)

    indices = np.arange(len(labels))
    train_validation, test = train_test_split(
        indices, test_size=0.15, random_state=seed, stratify=labels
    )
    train, validation = train_test_split(
        train_validation,
        test_size=0.15 / 0.85,
        random_state=seed,
        stratify=labels[train_validation],
    )
    return ExperimentData(
        features=features,
        labels=labels,
        metadata=metadata,
        train=np.sort(train),
        validation=np.sort(validation),
        test=np.sort(test),
        quality_threshold=quality_threshold,
    )


def select_macro_f1_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    candidates = np.unique(np.quantile(scores, np.linspace(0.01, 0.99, 399)))
    values = [
        f1_score(labels, scores >= threshold, average="macro", zero_division=0)
        for threshold in candidates
    ]
    return float(candidates[int(np.argmax(values))])


def classification_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    predictions = (scores >= threshold).astype(np.int8)
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "average_precision": float(average_precision_score(labels, scores)),
        "covid_precision": float(precision_score(labels, predictions, zero_division=0)),
        "covid_recall": float(recall_score(labels, predictions, zero_division=0)),
        "covid_f1": float(f1_score(labels, predictions, zero_division=0)),
    }


def finish_result(
    *, name: str, model: Any, scaler: Any, config: dict[str, Any],
    data: ExperimentData, validation_scores: np.ndarray, test_scores: np.ndarray,
    history: pd.DataFrame | None = None, artifacts: dict[str, Any] | None = None,
) -> ModelResult:
    threshold = select_macro_f1_threshold(data.labels[data.validation], validation_scores)
    test_metrics = classification_metrics(data.labels[data.test], test_scores, threshold)
    return ModelResult(
        name=name, model=model, scaler=scaler, config=config, threshold=threshold,
        validation_scores=np.asarray(validation_scores), test_scores=np.asarray(test_scores),
        y_validation=data.labels[data.validation], y_test=data.labels[data.test],
        metrics=test_metrics, history=history, artifacts=artifacts or {},
    )


def split_summary(data: ExperimentData) -> pd.DataFrame:
    rows = []
    for name, indices in [("Train", data.train), ("Validation", data.validation), ("Test", data.test)]:
        counts = np.bincount(data.labels[indices], minlength=2)
        rows.extend([
            {"split": name, "label": "healthy", "count": int(counts[0])},
            {"split": name, "label": "COVID-19", "count": int(counts[1])},
        ])
    return pd.DataFrame(rows)


def results_table(results: dict[str, ModelResult]) -> pd.DataFrame:
    table = pd.DataFrame({name: result.metrics for name, result in results.items()}).T
    table.index.name = "model"
    return table.sort_values(["macro_f1", "roc_auc"], ascending=False)


def _finite_float(value: Any) -> float:
    """Convert NumPy scalars to strict, finite JSON numbers."""
    converted = float(value)
    if not np.isfinite(converted):
        raise ValueError(f"Cannot export non-finite value: {value!r}")
    return converted


def _points(x: np.ndarray, y: np.ndarray) -> list[list[float]]:
    return [[_finite_float(a), _finite_float(b)] for a, b in zip(x, y)]


def model_result_payload(result: ModelResult) -> dict[str, Any]:
    """Create all web visualization data from a completed model result."""
    predictions = result.test_predictions
    fpr, tpr, _ = roc_curve(result.y_test, result.test_scores)
    precision, recall, _ = precision_recall_curve(result.y_test, result.test_scores)
    score_min = min(float(result.test_scores.min()), float(result.threshold))
    score_max = max(float(result.test_scores.max()), float(result.threshold))
    if np.isclose(score_min, score_max):
        score_min, score_max = score_min - 0.5, score_max + 0.5
    bins = np.linspace(score_min, score_max, 25)
    distributions = []
    for label, display in ((0, "healthy"), (1, "COVID-19")):
        counts, edges = np.histogram(result.test_scores[result.y_test == label], bins=bins)
        distributions.append({
            "label": display,
            "bins": [_finite_float((a + b) / 2) for a, b in zip(edges[:-1], edges[1:])],
            "counts": [int(value) for value in counts],
        })

    candidates = np.unique(np.quantile(result.validation_scores, np.linspace(.02, .98, 100)))
    threshold_curves: dict[str, list[list[float]]] = {
        "macro_f1": [], "covid_recall": [], "covid_precision": []
    }
    for threshold in candidates:
        pred = result.validation_scores >= threshold
        values = {
            "macro_f1": f1_score(result.y_validation, pred, average="macro", zero_division=0),
            "covid_recall": recall_score(result.y_validation, pred, zero_division=0),
            "covid_precision": precision_score(result.y_validation, pred, zero_division=0),
        }
        for metric, value in values.items():
            threshold_curves[metric].append([_finite_float(threshold), _finite_float(value)])

    history = None
    if result.history is not None:
        history = {
            column: [_finite_float(value) for value in result.history[column]]
            for column in result.history.columns if column != "epoch"
        }
        history["epoch"] = [int(value) + 1 for value in result.history["epoch"]]

    return {
        "name": result.name,
        "config": result.config,
        "threshold": _finite_float(result.threshold),
        "metrics": {key: _finite_float(value) for key, value in result.metrics.items()},
        "confusion_matrix": confusion_matrix(
            result.y_test, predictions, labels=[0, 1]
        ).astype(int).tolist(),
        "roc": _points(fpr, tpr),
        "precision_recall": _points(recall, precision),
        "score_distribution": distributions,
        "threshold_curves": threshold_curves,
        "history": history,
    }


def export_research_results(
    data: ExperimentData,
    results: dict[str, ModelResult],
    output_path: str | Path,
    *,
    full_metadata: pd.DataFrame | None = None,
    embedding_comparisons: dict[str, dict[str, ModelResult]] | None = None,
) -> Path:
    """Write the single typed-data source consumed by the static Angular app."""
    known = full_metadata if full_metadata is not None else data.metadata
    known = known[known["known_label"].isin(["healthy", "COVID-19"])]
    full_counts = known["known_label"].value_counts()
    filtered_counts = data.metadata["known_label"].value_counts()
    splits: dict[str, dict[str, int]] = {}
    for split, indices in (("train", data.train), ("validation", data.validation), ("test", data.test)):
        counts = np.bincount(data.labels[indices], minlength=2)
        splits[split] = {"healthy": int(counts[0]), "covid": int(counts[1])}

    baseline_labels = next(iter(results.values())).y_test
    baseline_scores = np.zeros_like(baseline_labels, dtype=float)
    payload = {
        "schema_version": 1,
        "cohort": {
            "quality_threshold": _finite_float(data.quality_threshold),
            "full": {
                "total": int(len(known)),
                "healthy": int(full_counts.get("healthy", 0)),
                "covid": int(full_counts.get("COVID-19", 0)),
            },
            "filtered": {
                "total": int(len(data.labels)),
                "healthy": int(filtered_counts.get("healthy", 0)),
                "covid": int(filtered_counts.get("COVID-19", 0)),
            },
            "splits": splits,
        },
        "baseline": {
            "name": "Always healthy",
            "metrics": classification_metrics(baseline_labels, baseline_scores, 0.5),
            "confusion_matrix": confusion_matrix(
                baseline_labels, np.zeros_like(baseline_labels), labels=[0, 1]
            ).astype(int).tolist(),
        },
        "models": {key: model_result_payload(value) for key, value in results.items()},
        "embedding_comparisons": {
            model: {
                embedding: model_result_payload(result)
                for embedding, result in representations.items()
            }
            for model, representations in (embedding_comparisons or {}).items()
        },
    }
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    return path


def print_result(result: ModelResult) -> None:
    print(f"{result.name} threshold selected on validation: {result.threshold:.4f}")
    print("Test metrics:")
    print(pd.Series(result.metrics).round(3).to_string())
    print("\nTest classification report:")
    print(classification_report(
        result.y_test, result.test_predictions,
        target_names=["healthy", "COVID-19"], zero_division=0,
    ))


def plot_split_distribution(data: ExperimentData) -> None:
    summary = split_summary(data)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.barplot(data=summary, x="split", y="count", hue="label", ax=axes[0])
    axes[0].set_title("Class counts in the shared split")
    axes[0].set_ylabel("Recordings")
    totals = data.metadata["known_label"].value_counts()
    axes[1].pie(totals.values, labels=totals.index, autopct="%1.1f%%", startangle=90)
    axes[1].set_title(f"Filtered cohort (cough_detected ≥ {data.quality_threshold})")
    plt.tight_layout()
    plt.show()


def plot_metric_comparison(results: dict[str, ModelResult]) -> None:
    columns = ["accuracy", "balanced_accuracy", "macro_f1", "roc_auc", "average_precision"]
    long = results_table(results)[columns].reset_index().melt(
        id_vars="model", var_name="metric", value_name="score"
    )
    plt.figure(figsize=(12, 5))
    axis = sns.barplot(data=long, x="metric", y="score", hue="model")
    axis.axhline(0.5, color="gray", linestyle="--", linewidth=1)
    axis.set(title="Held-out test performance", xlabel="", ylabel="Score", ylim=(0, 1))
    axis.tick_params(axis="x", rotation=20)
    plt.tight_layout(); plt.show()


def plot_roc_and_precision_recall(results: dict[str, ModelResult]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    prevalence = next(iter(results.values())).y_test.mean()
    for result in results.values():
        fpr, tpr, _ = roc_curve(result.y_test, result.test_scores)
        precision, recall, _ = precision_recall_curve(result.y_test, result.test_scores)
        axes[0].plot(fpr, tpr, label=f"{result.name} (AUC={result.metrics['roc_auc']:.3f})")
        axes[1].plot(recall, precision,
                     label=f"{result.name} (AP={result.metrics['average_precision']:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", label="Chance")
    axes[1].axhline(prevalence, color="black", linestyle="--", label=f"Prevalence={prevalence:.3f}")
    axes[0].set(title="ROC curves", xlabel="False-positive rate", ylabel="True-positive rate")
    axes[1].set(title="Precision-recall curves", xlabel="Recall", ylabel="Precision")
    for axis in axes:
        axis.set(xlim=(0, 1), ylim=(0, 1)); axis.legend()
    plt.tight_layout(); plt.show()


def plot_confusion_matrices(results: dict[str, ModelResult]) -> None:
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 4), squeeze=False)
    for axis, result in zip(axes[0], results.values()):
        matrix = confusion_matrix(result.y_test, result.test_predictions, labels=[0, 1])
        sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axis,
                    xticklabels=["healthy", "COVID-19"], yticklabels=["healthy", "COVID-19"])
        axis.set(title=result.name, xlabel="Predicted", ylabel="Actual")
    plt.tight_layout(); plt.show()


def plot_score_distributions(results: dict[str, ModelResult]) -> None:
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 4), squeeze=False)
    for axis, result in zip(axes[0], results.values()):
        frame = pd.DataFrame({
            "score": result.test_scores,
            "label": np.where(result.y_test == 1, "COVID-19", "healthy"),
        })
        sns.histplot(data=frame, x="score", hue="label", bins=30, stat="density",
                     common_norm=False, element="step", ax=axis)
        axis.axvline(result.threshold, color="black", linestyle="--", label="Validation threshold")
        axis.set_title(f"{result.name}: test score distributions")
    plt.tight_layout(); plt.show()


def plot_validation_thresholds(results: dict[str, ModelResult]) -> None:
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 4), squeeze=False)
    for axis, result in zip(axes[0], results.values()):
        thresholds = np.unique(np.quantile(result.validation_scores, np.linspace(.02, .98, 100)))
        rows = []
        for threshold in thresholds:
            pred = result.validation_scores >= threshold
            rows.append({
                "threshold": threshold,
                "macro-F1": f1_score(result.y_validation, pred, average="macro", zero_division=0),
                "COVID recall": recall_score(result.y_validation, pred, zero_division=0),
                "COVID precision": precision_score(result.y_validation, pred, zero_division=0),
            })
        frame = pd.DataFrame(rows).melt("threshold", var_name="metric", value_name="score")
        sns.lineplot(data=frame, x="threshold", y="score", hue="metric", ax=axis)
        axis.axvline(result.threshold, color="black", linestyle="--")
        axis.set(title=f"{result.name}: validation threshold", ylim=(0, 1))
    plt.tight_layout(); plt.show()
