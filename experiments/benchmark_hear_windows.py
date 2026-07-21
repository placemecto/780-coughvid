"""Extract per-window HeAR features and benchmark temporal pooling."""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import numpy as np
import pandas as pd
import tensorflow as tf
from huggingface_hub import snapshot_download
from tensorflow import keras
from tqdm.auto import tqdm
from sklearn.preprocessing import StandardScaler

from data_pipeline.audio import _hear_windows, load_audio
from experiments.benchmark_models import best_threshold, metrics, split_indices


SEED = 42
QUALITY = .95
MAX_WINDOWS = 4
INFERENCE_BATCH_SIZE = 2  # HeAR is memory-heavy; keep this conservative on shared GPUs.


def extract(meta, cache_dir: Path):
    values_path = cache_dir / "hear_windows_q095.npy"
    counts_path = cache_dir / "hear_windows_q095_counts.npy"
    if values_path.exists() and counts_path.exists():
        return np.load(values_path), np.load(counts_path)

    model_path = snapshot_download(repo_id="google/hear", local_files_only=True)
    model = tf.saved_model.load(model_path)
    signature = model.signatures["serving_default"]
    inputs = signature.structured_input_signature[1]
    input_name = "x" if "x" in inputs else next(iter(inputs))
    dtype = inputs[input_name].dtype
    values = np.zeros((len(meta), MAX_WINDOWS, 512), np.float32)
    counts = np.zeros(len(meta), np.int8)
    pending_windows, pending_locations = [], []

    def flush():
        if not pending_windows:
            return
        batch = tf.convert_to_tensor(np.stack(pending_windows), dtype=dtype)
        output = signature(**{input_name: batch})
        embedded = output.get("output_0", next(iter(output.values()))).numpy()
        for vector, (row, window) in zip(embedded, pending_locations):
            values[row, window] = vector
        pending_windows.clear(); pending_locations.clear()

    for row, path in enumerate(tqdm(meta.file_path, desc="HeAR window extraction")):
        waveform = load_audio(path, sample_rate=16_000, max_seconds=8.)
        windows = _hear_windows(waveform)[:MAX_WINDOWS]
        counts[row] = len(windows)
        for window, samples in enumerate(windows):
            pending_windows.append(samples); pending_locations.append((row, window))
            if len(pending_windows) >= INFERENCE_BATCH_SIZE:
                flush()
    flush()
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(values_path, values); np.save(counts_path, counts)
    del model; keras.backend.clear_session(); gc.collect()
    return values, counts


def build_attention(dim=512):
    sequence = keras.Input((MAX_WINDOWS, dim), name="windows")
    mask = keras.Input((MAX_WINDOWS,), dtype="bool", name="mask")
    x = keras.layers.Dense(128, activation="gelu")(sequence)
    x = keras.layers.Dropout(.2)(x)
    a = keras.layers.Dense(64, activation="tanh")(x)
    b = keras.layers.Dense(64, activation="sigmoid")(x)
    logits = keras.layers.Dense(1)(keras.layers.Multiply()([a, b]))
    logits = keras.layers.Reshape((MAX_WINDOWS,))(logits)
    logits = keras.layers.Lambda(
        lambda z: tf.where(z[1], z[0], tf.cast(-1e9, z[0].dtype))
    )([logits, mask])
    weights = keras.layers.Softmax(axis=1)(logits)
    pooled = keras.layers.Lambda(
        lambda z: tf.reduce_sum(z[0] * z[1][..., None], axis=1)
    )([x, weights])
    pooled = keras.layers.Dense(64, activation="gelu")(pooled)
    pooled = keras.layers.Dropout(.3)(pooled)
    output = keras.layers.Dense(1, activation="sigmoid")(pooled)
    model = keras.Model([sequence, mask], output)
    model.compile(keras.optimizers.AdamW(3e-4, weight_decay=1e-4),
                  keras.losses.BinaryCrossentropy(),
                  [keras.metrics.AUC(curve="ROC", name="auc"),
                   keras.metrics.AUC(curve="PR", name="pr_auc")])
    return model


def main():
    meta = pd.read_csv("data/embeddings/hear_metadata.csv")
    meta = meta[meta.cough_detected >= QUALITY].reset_index(drop=True)
    values, counts = extract(meta, Path("data/embeddings"))
    mask = np.arange(MAX_WINDOWS)[None, :] < counts[:, None]
    y = (meta.known_label == "COVID-19").to_numpy(np.int8)
    train, val, test = split_indices(y)
    # Scale each feature using valid training windows only.
    scaler = StandardScaler().fit(values[train][mask[train]])
    values = scaler.transform(values.reshape(-1, values.shape[-1])).reshape(values.shape).astype(np.float32)
    values[~mask] = 0.
    class_counts = np.bincount(y[train]); weights = {0: 1., 1: float(class_counts[0]/class_counts[1])}
    rows = []
    for seed in [42, 43, 44]:
        keras.backend.clear_session(); keras.utils.set_random_seed(seed)
        model = build_attention(values.shape[-1])
        history = model.fit(
            [values[train], mask[train]], y[train],
            validation_data=([values[val], mask[val]], y[val]),
            epochs=100, batch_size=64, class_weight=weights, verbose=0,
            callbacks=[keras.callbacks.EarlyStopping(
                monitor="val_pr_auc", mode="max", patience=12, restore_best_weights=True)],
        )
        sv = model.predict([values[val], mask[val]], batch_size=256, verbose=0).reshape(-1)
        threshold = best_threshold(y[val], sv); val_metrics = metrics(y[val], sv, threshold)
        st = model.predict([values[test], mask[test]], batch_size=256, verbose=0).reshape(-1)
        test_metrics = metrics(y[test], st, threshold)
        rows += [{"seed": seed, "split": "validation", "epochs": len(history.history["loss"]),
                  "threshold": threshold, **val_metrics},
                 {"seed": seed, "split": "test", "epochs": len(history.history["loss"]),
                  "threshold": threshold, **test_metrics}]
        print(seed, "validation", val_metrics, "test", test_metrics)
    output = Path("outputs/benchmarks"); output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output / "hear_attention_results.csv", index=False)
    print("window counts", dict(zip(*np.unique(counts, return_counts=True))))


if __name__ == "__main__":
    main()
