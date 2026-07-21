from __future__ import annotations

import os

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


@dataclass(frozen=True)
class EmbeddingBundle:
    name: str
    values: np.ndarray
    metadata: pd.DataFrame
    id_column: str
    label_column: str


@dataclass(frozen=True)
class SplitIndices:
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray


@dataclass
class TrainingResult:
    name: str
    model: keras.Model
    scaler: StandardScaler
    label_encoder: LabelEncoder
    history: pd.DataFrame
    metrics: dict[str, float]
    y_true: np.ndarray
    y_pred: np.ndarray
    probabilities: np.ndarray


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    keras.utils.set_random_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except RuntimeError:
        pass


def choose_device() -> str:
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass
    return "/GPU:0" if gpus else "/CPU:0"


def _sample_ids(values: pd.Series) -> pd.Series:
    def normalize(value: object) -> str:
        text = str(value).strip()
        if not text or text.lower() in {"nan", "none"}:
            return ""
        return Path(text).stem.lower()

    return values.map(normalize)


def _canonical_label(value: object) -> str | None:
    if pd.isna(value):
        return None
    text = str(value).strip()
    normalized = text.lower().replace("_", "-").replace(" ", "-")
    aliases = {
        "healthy": "healthy",
        "normal": "healthy",
        "negative": "healthy",
        "covid": "COVID-19",
        "covid19": "COVID-19",
        "covid-19": "COVID-19",
        "positive": "COVID-19",
    }
    return aliases.get(normalized, text)


def load_embedding_bundle(
    name: str,
    embeddings_path: str | Path,
    metadata_path: str | Path,
    *,
    id_candidates: Iterable[str] = ("file_stem", "uuid", "filename", "file_path"),
    label_candidates: Iterable[str] = ("known_label", "status", "label"),
) -> EmbeddingBundle:
    embeddings_path = Path(embeddings_path)
    metadata_path = Path(metadata_path)
    if not embeddings_path.exists() or not metadata_path.exists():
        missing = [str(p) for p in (embeddings_path, metadata_path) if not p.exists()]
        raise FileNotFoundError("Missing local embedding artifact(s): " + ", ".join(missing))

    values = np.load(embeddings_path, allow_pickle=False)
    metadata = pd.read_csv(metadata_path)
    if values.ndim != 2:
        raise ValueError(f"{name}: expected a 2D embedding matrix, got {values.shape}")
    if len(values) != len(metadata):
        raise ValueError(f"{name}: {len(values)} embeddings but {len(metadata)} metadata rows")
    if not np.isfinite(values).all():
        raise ValueError(f"{name}: embeddings contain NaN or infinite values")

    id_column = next((c for c in id_candidates if c in metadata.columns), None)
    label_column = next((c for c in label_candidates if c in metadata.columns), None)
    if id_column is None:
        raise KeyError(f"{name}: no sample ID column found; tried {tuple(id_candidates)}")
    if label_column is None:
        raise KeyError(f"{name}: no label column found; tried {tuple(label_candidates)}")

    metadata = metadata.copy()
    metadata["sample_id"] = _sample_ids(metadata[id_column])
    metadata["target_label"] = metadata[label_column].map(_canonical_label)
    if (metadata["sample_id"] == "").any():
        raise ValueError(f"{name}: metadata contains blank sample IDs")
    if metadata["sample_id"].duplicated().any():
        examples = metadata.loc[metadata["sample_id"].duplicated(), "sample_id"].head().tolist()
        raise ValueError(f"{name}: duplicate sample IDs found, including {examples}")

    print(f"{name}: {values.shape[0]:,} samples x {values.shape[1]:,} features")
    return EmbeddingBundle(name, values.astype(np.float32), metadata, id_column, label_column)


def align_bundles(
    bundles: dict[str, EmbeddingBundle],
    target_labels: tuple[str, ...] = ("healthy", "COVID-19"),
) -> pd.DataFrame:
    if len(bundles) < 2:
        raise ValueError("At least two embedding bundles are required for comparison")

    aligned: pd.DataFrame | None = None
    for name, bundle in bundles.items():
        current = bundle.metadata[["sample_id", "target_label"]].copy()
        current[f"{name}_index"] = np.arange(len(current))
        current = current.rename(columns={"target_label": f"{name}_label"})
        aligned = current if aligned is None else aligned.merge(current, on="sample_id", how="inner")

    assert aligned is not None
    label_columns = [f"{name}_label" for name in bundles]
    conflicts = aligned[label_columns].nunique(axis=1, dropna=True) > 1
    if conflicts.any():
        raise ValueError(f"Labels disagree across embeddings for {int(conflicts.sum())} samples")

    aligned["target_label"] = aligned[label_columns].bfill(axis=1).iloc[:, 0]
    aligned = aligned[aligned["target_label"].isin(target_labels)].reset_index(drop=True)
    counts = aligned["target_label"].value_counts()
    missing = set(target_labels) - set(counts.index)
    if missing:
        raise ValueError(f"No aligned samples found for labels: {sorted(missing)}")
    if counts.min() < 7:
        raise ValueError(f"Need at least 7 aligned samples per class; counts are {counts.to_dict()}")

    print(f"Aligned labeled cohort: {len(aligned):,} samples")
    print(counts.to_string())
    return aligned


def make_shared_split(
    labels: pd.Series,
    *,
    test_size: float = 0.15,
    validation_size: float = 0.15,
    seed: int = 42,
) -> SplitIndices:
    indices = np.arange(len(labels))
    train_validation, test = train_test_split(
        indices, test_size=test_size, random_state=seed, stratify=labels
    )
    relative_validation = validation_size / (1.0 - test_size)
    train, validation = train_test_split(
        train_validation,
        test_size=relative_validation,
        random_state=seed,
        stratify=labels.iloc[train_validation],
    )
    return SplitIndices(np.sort(train), np.sort(validation), np.sort(test))


def build_embedding_mlp(
    input_dim: int,
    output_dim: int,
    dropout: float = 0.35,
) -> keras.Model:
    hidden_dim = min(256, max(64, input_dim // 2))
    bottleneck_dim = min(64, hidden_dim)
    return keras.Sequential(
        [
            keras.layers.Input(shape=(input_dim,), name="embedding"),
            keras.layers.Dense(hidden_dim),
            keras.layers.Activation("gelu"),
            keras.layers.Dropout(dropout),
            keras.layers.Dense(bottleneck_dim, activation="gelu"),
            keras.layers.Dropout(dropout),
            keras.layers.Dense(output_dim, activation="softmax", name="class_probability"),
        ],
        name="embedding_mlp",
    )


class ValidationMacroF1(keras.callbacks.Callback):
    def __init__(self, features: np.ndarray, labels: np.ndarray) -> None:
        super().__init__()
        self.features = features
        self.labels = labels

    def on_epoch_end(self, epoch, logs=None) -> None:
        logs = logs if logs is not None else {}
        probabilities = self.model.predict(self.features, verbose=0)
        predictions = probabilities.argmax(axis=1)
        logs["val_macro_f1"] = f1_score(
            self.labels, predictions, average="macro", zero_division=0
        )


def train_embedding_model(
    name: str,
    bundle: EmbeddingBundle,
    aligned: pd.DataFrame,
    split: SplitIndices,
    *,
    device: str,
    seed: int = 42,
    batch_size: int = 32,
    max_epochs: int = 100,
    patience: int = 12,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
) -> TrainingResult:
    seed_everything(seed)
    row_indices = aligned[f"{name}_index"].to_numpy()
    features = bundle.values[row_indices]
    encoder = LabelEncoder().fit(aligned["target_label"])
    labels = encoder.transform(aligned["target_label"])

    scaler = StandardScaler().fit(features[split.train])
    features = scaler.transform(features).astype(np.float32)
    class_counts = np.bincount(labels[split.train], minlength=len(encoder.classes_))
    class_weights = len(split.train) / (len(class_counts) * class_counts)
    class_weight = {index: float(weight) for index, weight in enumerate(class_weights)}

    with tf.device(device):
        model = build_embedding_mlp(features.shape[1], len(encoder.classes_))
        model.compile(
            optimizer=keras.optimizers.AdamW(
                learning_rate=learning_rate, weight_decay=weight_decay
            ),
            loss=keras.losses.SparseCategoricalCrossentropy(),
            metrics=[keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
        )
        callbacks = [
            ValidationMacroF1(features[split.validation], labels[split.validation]),
            keras.callbacks.EarlyStopping(
                monitor="val_macro_f1",
                mode="max",
                patience=patience,
                min_delta=1e-4,
                restore_best_weights=True,
            ),
        ]
        fit_history = model.fit(
            features[split.train],
            labels[split.train],
            validation_data=(features[split.validation], labels[split.validation]),
            epochs=max_epochs,
            batch_size=batch_size,
            class_weight=class_weight,
            callbacks=callbacks,
            verbose=1,
        )
        probabilities = model.predict(features[split.test], verbose=0)

    y_true = labels[split.test]
    y_pred = probabilities.argmax(axis=1)
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }
    if len(encoder.classes_) == 2:
        metrics["roc_auc"] = roc_auc_score(y_true, probabilities[:, 1])

    print(f"\n{name} test metrics: " + ", ".join(f"{k}={v:.3f}" for k, v in metrics.items()))
    print(classification_report(y_true, y_pred, target_names=encoder.classes_, zero_division=0))
    return TrainingResult(
        name,
        model,
        scaler,
        encoder,
        pd.DataFrame(fit_history.history).rename_axis("epoch").reset_index(),
        metrics,
        y_true,
        y_pred,
        probabilities,
    )


def plot_training(result: TrainingResult) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    result.history.plot(x="epoch", y=["loss", "val_loss"], ax=axes[0], title=f"{result.name}: loss")
    result.history.plot(
        x="epoch", y="val_macro_f1", ax=axes[1], legend=False,
        title=f"{result.name}: validation macro-F1",
    )
    plt.tight_layout()
    plt.show()


def plot_confusion_matrices(results: dict[str, TrainingResult]) -> None:
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 4), squeeze=False)
    for axis, result in zip(axes[0], results.values()):
        matrix = confusion_matrix(result.y_true, result.y_pred)
        sns.heatmap(
            matrix, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axis,
            xticklabels=result.label_encoder.classes_, yticklabels=result.label_encoder.classes_,
        )
        axis.set(title=result.name, xlabel="Predicted", ylabel="Actual")
    plt.tight_layout()
    plt.show()


def results_table(results: dict[str, TrainingResult]) -> pd.DataFrame:
    return pd.DataFrame({name: result.metrics for name, result in results.items()}).T.sort_index()


def save_checkpoint(result: TrainingResult, output_dir: str | Path) -> dict[str, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = result.name.lower()
    model_path = output_dir / f"{stem}_mlp.keras"
    preprocessing_path = output_dir / f"{stem}_preprocessing.npz"
    metrics_path = output_dir / f"{stem}_metrics.json"
    result.model.save(model_path)
    np.savez(
        preprocessing_path,
        scaler_mean=result.scaler.mean_,
        scaler_scale=result.scaler.scale_,
        classes=result.label_encoder.classes_,
    )
    metrics_path.write_text(json.dumps(result.metrics, indent=2) + "\n")
    return {
        "model": model_path,
        "preprocessing": preprocessing_path,
        "metrics": metrics_path,
    }
