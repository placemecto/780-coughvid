"""Tune compact tf.keras classifiers on cached HeAR embeddings."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.preprocessing import StandardScaler

from experiments.benchmark_models import best_threshold, metrics, split_indices


SEED = 42


def build(input_dim, widths, dropout, lr, weight_decay, batch_norm=False):
    inputs = keras.Input((input_dim,))
    x = inputs
    for width in widths:
        x = keras.layers.Dense(width, use_bias=not batch_norm)(x)
        if batch_norm:
            x = keras.layers.BatchNormalization()(x)
        x = keras.layers.Activation("gelu")(x)
        x = keras.layers.Dropout(dropout)(x)
    output = keras.layers.Dense(1, activation="sigmoid")(x)
    model = keras.Model(inputs, output)
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=lr, weight_decay=weight_decay),
        loss=keras.losses.BinaryCrossentropy(),
        metrics=[keras.metrics.AUC(curve="ROC", name="auc"),
                 keras.metrics.AUC(curve="PR", name="pr_auc")],
    )
    return model


def main():
    x = np.load("data/embeddings/hear.npy").astype(np.float32)
    meta = pd.read_csv("data/embeddings/hear_metadata.csv")
    keep = meta.cough_detected.to_numpy() >= .8
    x = x[keep]; y = (meta.loc[keep, "known_label"] == "COVID-19").to_numpy(np.int8)
    train, val, test = split_indices(y)
    scaler = StandardScaler().fit(x[train])
    x = scaler.transform(x).astype(np.float32)
    counts = np.bincount(y[train]); class_weight = {0: 1., 1: float(counts[0] / counts[1])}

    configs = [
        {"widths": [32], "dropout": .1, "lr": 1e-4, "weight_decay": 1e-4},
        {"widths": [64], "dropout": .2, "lr": 3e-4, "weight_decay": 1e-4},
        {"widths": [128, 32], "dropout": .3, "lr": 3e-4, "weight_decay": 1e-4},
        {"widths": [256, 64], "dropout": .35, "lr": 1e-3, "weight_decay": 1e-4},
        {"widths": [256, 64], "dropout": .4, "lr": 1e-4, "weight_decay": 1e-3},
        {"widths": [128, 64, 16], "dropout": .3, "lr": 3e-4, "weight_decay": 1e-3},
        {"widths": [128, 32], "dropout": .3, "lr": 1e-4, "weight_decay": 1e-4,
         "batch_norm": True},
    ]
    rows = []; finalists = []
    for i, config in enumerate(configs):
        keras.backend.clear_session(); keras.utils.set_random_seed(SEED + i)
        model = build(x.shape[1], **config)
        started = time.time()
        history = model.fit(
            x[train], y[train], validation_data=(x[val], y[val]), epochs=100,
            batch_size=64, class_weight=class_weight, verbose=0,
            callbacks=[keras.callbacks.EarlyStopping(
                monitor="val_pr_auc", mode="max", patience=12, restore_best_weights=True)],
        )
        val_score = model.predict(x[val], batch_size=256, verbose=0).reshape(-1)
        threshold = best_threshold(y[val], val_score)
        value = metrics(y[val], val_score, threshold)
        row = {"config": json.dumps(config), "split": "validation", "threshold": threshold,
               "epochs": len(history.history["loss"]), "seconds": time.time()-started, **value}
        rows.append(row); finalists.append((value["macro_f1"], value["average_precision"],
                                            config, model, threshold, row))
        print(f"{config}: epochs={row['epochs']} F1={value['macro_f1']:.3f} "
              f"AUC={value['roc_auc']:.3f} AP={value['average_precision']:.3f}")

    # Test only the validation winner.
    _, _, config, model, threshold, selected = max(finalists, key=lambda z: (z[0], z[1]))
    score = model.predict(x[test], batch_size=256, verbose=0).reshape(-1)
    rows.append({"config": json.dumps(config), "split": "test", "threshold": threshold,
                 "epochs": selected["epochs"], "seconds": selected["seconds"],
                 **metrics(y[test], score, threshold)})
    output = Path("outputs/benchmarks"); output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output / "keras_results.csv", index=False)
    print("TEST", rows[-1])


if __name__ == "__main__":
    main()
