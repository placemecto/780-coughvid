"""Tuned TensorFlow/Keras MLP classifier for HeAR embeddings."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.preprocessing import StandardScaler

from models.config import KERAS_MLP_SETTINGS
from utils.evaluation import ExperimentData, ModelResult, finish_result


def build_keras_mlp(input_dimension: int) -> keras.Model:
    inputs = keras.Input((input_dimension,), name="audio_embedding")
    x = inputs
    for index, units in enumerate(KERAS_MLP_SETTINGS["hidden_units"], start=1):
        x = keras.layers.Dense(units, activation="gelu", name=f"hidden_{index}")(x)
        x = keras.layers.Dropout(KERAS_MLP_SETTINGS["dropout"], name=f"dropout_{index}")(x)
    outputs = keras.layers.Dense(1, activation="sigmoid", name="covid_probability")(x)
    return keras.Model(inputs, outputs, name="hear_mlp")


def train_keras_mlp(data: ExperimentData, *, verbose: int = 1) -> ModelResult:
    keras.backend.clear_session()
    keras.utils.set_random_seed(KERAS_MLP_SETTINGS["seed"])
    try:
        tf.config.experimental.enable_op_determinism()
    except RuntimeError:
        pass
    scaler = StandardScaler().fit(data.features[data.train])
    features = scaler.transform(data.features).astype(np.float32)
    counts = np.bincount(data.labels[data.train], minlength=2)
    class_weight = {0: 1.0, 1: float(counts[0] / counts[1])}

    model = build_keras_mlp(features.shape[1])
    model.compile(
        optimizer=keras.optimizers.AdamW(
            learning_rate=KERAS_MLP_SETTINGS["learning_rate"],
            weight_decay=KERAS_MLP_SETTINGS["weight_decay"],
        ),
        loss=keras.losses.BinaryCrossentropy(),
        metrics=[
            keras.metrics.BinaryAccuracy(name="accuracy"),
            keras.metrics.AUC(curve="ROC", name="auc"),
            keras.metrics.AUC(curve="PR", name="pr_auc"),
        ],
    )
    history = model.fit(
        features[data.train], data.labels[data.train],
        validation_data=(features[data.validation], data.labels[data.validation]),
        epochs=KERAS_MLP_SETTINGS["max_epochs"],
        batch_size=KERAS_MLP_SETTINGS["batch_size"],
        class_weight=class_weight,
        callbacks=[keras.callbacks.EarlyStopping(
            monitor="val_pr_auc", mode="max", patience=KERAS_MLP_SETTINGS["patience"],
            restore_best_weights=True,
        )],
        verbose=verbose,
    )
    validation_scores = model.predict(features[data.validation], batch_size=256, verbose=0).ravel()
    test_scores = model.predict(features[data.test], batch_size=256, verbose=0).ravel()
    return finish_result(
        name="Keras MLP", model=model, scaler=scaler,
        config=KERAS_MLP_SETTINGS.copy(), data=data,
        validation_scores=validation_scores, test_scores=test_scores,
        history=pd.DataFrame(history.history).rename_axis("epoch").reset_index(),
        artifacts={"class_weight": class_weight},
    )


def plot_keras_training(result: ModelResult) -> None:
    if result.history is None:
        raise ValueError("This result has no training history")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 3, figsize=(15, 4))
    for axis, metric, title in zip(
        axes, ["loss", "auc", "pr_auc"], ["Binary cross-entropy", "ROC-AUC", "PR-AUC"]
    ):
        result.history.plot(x="epoch", y=[metric, f"val_{metric}"], ax=axis)
        axis.set_title(title); axis.set_xlabel("Epoch")
    figure.suptitle("Keras MLP learning curves", y=1.03)
    plt.tight_layout(); plt.show()


def save_keras_mlp(
    result: ModelResult, output_dir: str | Path, *, prefix: str = "hear"
) -> dict[str, Path]:
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    model_path = output / f"{prefix}_keras_mlp.keras"
    preprocessing_path = output / f"{prefix}_keras_mlp_preprocessing.npz"
    result.model.save(model_path)
    np.savez(preprocessing_path, scaler_mean=result.scaler.mean_,
             scaler_scale=result.scaler.scale_, threshold=result.threshold)
    (output / f"{prefix}_keras_mlp_settings.json").write_text(
        json.dumps({**result.config, "hidden_units": list(result.config["hidden_units"])}, indent=2) + "\n"
    )
    return {"model": model_path, "preprocessing": preprocessing_path}
