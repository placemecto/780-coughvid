from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Iterable

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import librosa
import numpy as np
import pandas as pd
import tensorflow as tf
from huggingface_hub import get_token, snapshot_download
from tqdm.auto import tqdm


AUDIO_EXTENSIONS = {".wav", ".flac", ".ogg", ".mp3", ".webm"}
ID_CANDIDATES = (
    "file_stem",
    "uuid",
    "filename",
    "file_name",
    "audio_file",
    "file_path",
    "id",
    "__source_stem",
)
LABEL_CANDIDATES = (
    "known_label",
    "status",
    "covid_status",
    "label",
    "diagnosis",
    "condition",
)


def configure_kaggle_credentials(kaggle_json: str | Path) -> Path:
    requested = Path(kaggle_json).expanduser()
    candidates = [requested, Path.home() / ".kaggle" / "kaggle.json"]
    credentials = next((path for path in candidates if path.exists()), None)
    if credentials is None:
        raise FileNotFoundError(
            f"Place kaggle.json at {requested.resolve()} or ~/.kaggle/kaggle.json"
        )

    payload = json.loads(credentials.read_text())
    missing = {"username", "key"} - set(payload)
    if missing:
        raise ValueError(f"{credentials} is missing Kaggle fields: {sorted(missing)}")
    credentials.chmod(0o600)
    os.environ["KAGGLE_CONFIG_DIR"] = str(credentials.resolve().parent)
    print(f"Using Kaggle credentials from {credentials.resolve()}")
    return credentials


def find_audio_files(data_dir: str | Path) -> list[Path]:
    data_dir = Path(data_dir)
    return sorted(
        path for path in data_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS
    )


def download_kaggle_dataset(
    dataset_slug: str,
    data_dir: str | Path,
    kaggle_json: str | Path = "kaggle.json",
    *,
    force: bool = False,
) -> Path:
    data_dir = Path(data_dir)
    existing_audio = find_audio_files(data_dir) if data_dir.exists() else []
    if existing_audio and not force:
        print(f"Found {len(existing_audio):,} audio files in {data_dir}; skipping download.")
        return data_dir

    configure_kaggle_credentials(kaggle_json)
    data_dir.mkdir(parents=True, exist_ok=True)
    kaggle_executable = Path(sys.executable).parent / "kaggle"
    command = [
        str(kaggle_executable),
        "datasets",
        "download",
        dataset_slug,
        "--path",
        str(data_dir),
        "--unzip",
    ]
    if force:
        command.append("--force")
    subprocess.run(command, check=True, env=os.environ.copy())

    audio_files = find_audio_files(data_dir)
    if not audio_files:
        raise FileNotFoundError(f"Kaggle download completed but no audio was found in {data_dir}")
    print(f"Downloaded {len(audio_files):,} audio files to {data_dir}")
    return data_dir


def _normalize_id(value: object) -> str:
    if pd.isna(value):
        return ""
    return Path(str(value).strip()).stem.lower()


def _read_metadata_tables(data_dir: Path) -> list[tuple[Path, pd.DataFrame]]:
    tables: list[tuple[Path, pd.DataFrame]] = []
    for path in sorted(data_dir.rglob("*.csv")):
        try:
            table = pd.read_csv(path)
            if not table.empty:
                tables.append((path, table))
        except Exception as exc:
            print(f"Skipping unreadable CSV {path}: {exc}")
    for path in sorted(data_dir.rglob("*.tsv")):
        try:
            table = pd.read_csv(path, sep="\t")
            if not table.empty:
                tables.append((path, table))
        except Exception as exc:
            print(f"Skipping unreadable TSV {path}: {exc}")

    json_rows = []
    for path in sorted(data_dir.rglob("*.json")):
        try:
            payload = json.loads(path.read_text())
        except Exception:
            continue
        if isinstance(payload, dict):
            row = pd.json_normalize(payload, sep="_").iloc[0].to_dict()
            row["__source_stem"] = path.stem.lower()
            json_rows.append(row)
    if json_rows:
        tables.append((data_dir / "<combined-json-metadata>", pd.DataFrame(json_rows)))
    return tables


def build_audio_metadata(data_dir: str | Path) -> pd.DataFrame:
    data_dir = Path(data_dir)
    audio_files = find_audio_files(data_dir)
    if not audio_files:
        raise FileNotFoundError(f"No supported audio files found under {data_dir}")
    audio = pd.DataFrame({
        "file_path": [str(path.resolve()) for path in audio_files],
        "filename": [path.name for path in audio_files],
        "file_stem": [path.stem.lower() for path in audio_files],
    })

    best: tuple[int, Path, pd.DataFrame, str] | None = None
    for source, raw_table in _read_metadata_tables(data_dir):
        table = raw_table.copy()
        table.columns = [str(column).strip().lower().replace(" ", "_") for column in table.columns]
        for id_column in ID_CANDIDATES:
            if id_column not in table.columns:
                continue
            keys = table[id_column].map(_normalize_id)
            overlap = audio["file_stem"].isin(set(keys) - {""}).sum()
            if best is None or overlap > best[0]:
                table["__join_key"] = keys
                best = (int(overlap), source, table, id_column)

    if best is None or best[0] == 0:
        raise RuntimeError(
            "Audio was found, but no metadata ID matched its filenames. "
            "Inspect the downloaded metadata and update ID_CANDIDATES."
        )

    overlap, source, metadata, id_column = best
    label_column = next((column for column in LABEL_CANDIDATES if column in metadata.columns), None)
    if label_column is None:
        raise KeyError(
            f"Matched metadata from {source}, but no label column was found; "
            f"available columns include {metadata.columns.tolist()[:30]}"
        )

    metadata = metadata.dropna(subset=["__join_key"]).drop_duplicates("__join_key")
    duplicate_columns = [
        column for column in metadata.columns
        if column in audio.columns and column not in {"file_stem"}
    ]
    metadata = metadata.drop(columns=duplicate_columns)
    merged = audio.merge(metadata, left_on="file_stem", right_on="__join_key", how="left")
    merged["known_label"] = merged[label_column]
    print(f"Metadata source: {source}")
    print(f"Matched {overlap:,} of {len(audio):,} audio files using {id_column!r}")
    print(merged["known_label"].value_counts(dropna=False).head(20).to_string())
    return merged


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


def select_embedding_cohort(
    metadata: pd.DataFrame,
    target_labels: Iterable[str] = ("healthy", "COVID-19"),
    *,
    sample_limit: int | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    cohort = metadata.copy()
    cohort["known_label"] = cohort["known_label"].map(_canonical_label)
    cohort = cohort[cohort["known_label"].isin(tuple(target_labels))].copy()
    cohort = cohort.drop_duplicates("file_stem").reset_index(drop=True)
    if cohort.empty:
        raise ValueError(f"No recordings matched target labels {tuple(target_labels)}")

    if sample_limit is not None and len(cohort) > sample_limit:
        groups = []
        labels = sorted(cohort["known_label"].unique())
        per_label = max(1, sample_limit // len(labels))
        for _, group in cohort.groupby("known_label"):
            groups.append(group.sample(min(len(group), per_label), random_state=seed))
        selected = pd.concat(groups)
        remaining = sample_limit - len(selected)
        if remaining > 0:
            pool = cohort.drop(selected.index)
            selected = pd.concat([
                selected,
                pool.sample(min(remaining, len(pool)), random_state=seed),
            ])
        cohort = selected.sample(frac=1, random_state=seed).reset_index(drop=True)

    print(f"Embedding cohort: {len(cohort):,} recordings")
    print(cohort["known_label"].value_counts().to_string())
    return cohort


def load_audio(
    file_path: str | Path,
    *,
    sample_rate: int = 16_000,
    max_seconds: float = 8.0,
) -> np.ndarray:
    waveform, _ = librosa.load(file_path, sr=sample_rate, mono=True)
    waveform = np.asarray(waveform, dtype=np.float32)
    if waveform.size == 0:
        raise ValueError("empty audio")
    trimmed, _ = librosa.effects.trim(waveform, top_db=35)
    if trimmed.size:
        waveform = trimmed
    peak = float(np.max(np.abs(waveform)))
    if peak > 0:
        waveform = 0.95 * waveform / peak
    return waveform[: int(sample_rate * max_seconds)].astype(np.float32)


def _save_embeddings(
    values: list[np.ndarray],
    rows: list[dict],
    embeddings_path: Path,
    metadata_path: Path,
) -> tuple[np.ndarray, pd.DataFrame]:
    if not values:
        raise RuntimeError("No embeddings were generated")
    matrix = np.vstack(values).astype(np.float32)
    metadata = pd.DataFrame(rows).reset_index(drop=True)
    embeddings_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(embeddings_path, matrix)
    metadata.to_csv(metadata_path, index=False)
    print(f"Saved {matrix.shape} embeddings to {embeddings_path}")
    return matrix, metadata


def _cached_embeddings(
    embeddings_path: Path,
    metadata_path: Path,
    recompute: bool,
) -> tuple[np.ndarray, pd.DataFrame] | None:
    if embeddings_path.exists() and metadata_path.exists() and not recompute:
        values = np.load(embeddings_path, allow_pickle=False)
        metadata = pd.read_csv(metadata_path)
        if len(values) != len(metadata):
            raise ValueError(f"Cache row mismatch for {embeddings_path}")
        print(f"Loaded cached embeddings {values.shape} from {embeddings_path}")
        return values, metadata
    return None


def extract_wav2vec2_embeddings(
    cohort: pd.DataFrame,
    output_dir: str | Path,
    *,
    model_name: str = "facebook/wav2vec2-base-960h",
    batch_size: int = 1,
    sample_rate: int = 16_000,
    max_seconds: float = 8.0,
    recompute: bool = False,
) -> tuple[np.ndarray, pd.DataFrame]:
    output_dir = Path(output_dir)
    embeddings_path = output_dir / "wav2vec2.npy"
    metadata_path = output_dir / "wav2vec2_metadata.csv"
    cached = _cached_embeddings(embeddings_path, metadata_path, recompute)
    if cached is not None:
        return cached

    from transformers import AutoFeatureExtractor, TFWav2Vec2Model

    feature_extractor = AutoFeatureExtractor.from_pretrained(model_name)
    model = TFWav2Vec2Model.from_pretrained(model_name, use_safetensors=False)
    values: list[np.ndarray] = []
    rows: list[dict] = []
    failures = []
    records = cohort.to_dict("records")

    for start in tqdm(range(0, len(records), batch_size), desc="Wav2Vec2 batches"):
        valid_rows, waveforms = [], []
        for row in records[start : start + batch_size]:
            try:
                waveforms.append(load_audio(row["file_path"], sample_rate=sample_rate, max_seconds=max_seconds))
                valid_rows.append(row)
            except Exception as exc:
                failures.append({"file_path": row["file_path"], "error": str(exc)})
        if not waveforms:
            continue

        inputs = feature_extractor(
            waveforms,
            sampling_rate=sample_rate,
            padding=True,
            return_attention_mask=True,
            return_tensors="tf",
        )
        outputs = model(inputs.input_values, attention_mask=inputs.attention_mask, training=False)
        hidden = outputs.last_hidden_state
        input_lengths = tf.reduce_sum(inputs.attention_mask, axis=1)
        feature_lengths = tf.cast(input_lengths, tf.int32)
        for kernel, stride in zip(model.config.conv_kernel, model.config.conv_stride):
            feature_lengths = tf.math.floordiv(feature_lengths - kernel, stride) + 1
        mask = tf.sequence_mask(feature_lengths, maxlen=tf.shape(hidden)[1], dtype=hidden.dtype)
        pooled = tf.reduce_sum(hidden * mask[:, :, None], axis=1) / tf.maximum(
            tf.reduce_sum(mask, axis=1, keepdims=True), 1.0
        )
        values.extend(pooled.numpy())
        rows.extend(valid_rows)

    if failures:
        output_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(failures).to_csv(output_dir / "wav2vec2_failures.csv", index=False)
    result = _save_embeddings(values, rows, embeddings_path, metadata_path)
    del model
    tf.keras.backend.clear_session()
    gc.collect()
    return result


def _hear_windows(waveform: np.ndarray, window_samples: int = 32_000) -> np.ndarray:
    window_count = max(1, int(np.ceil(len(waveform) / window_samples)))
    padded = np.pad(waveform, (0, window_count * window_samples - len(waveform)))
    return padded.reshape(window_count, window_samples).astype(np.float32)


def extract_hear_embeddings(
    cohort: pd.DataFrame,
    output_dir: str | Path,
    *,
    model_name: str = "google/hear",
    sample_rate: int = 16_000,
    max_seconds: float = 8.0,
    window_batch_size: int = 2,
    recompute: bool = False,
) -> tuple[np.ndarray, pd.DataFrame]:
    output_dir = Path(output_dir)
    embeddings_path = output_dir / "hear.npy"
    metadata_path = output_dir / "hear_metadata.csv"
    cached = _cached_embeddings(embeddings_path, metadata_path, recompute)
    if cached is not None:
        return cached

    token = get_token() or os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError(
            "HeAR requires a Hugging Face token. Accept the terms at "
            "https://huggingface.co/google/hear and run `hf auth login`, "
            "or set HF_TOKEN before starting Jupyter."
        )
    model_path = snapshot_download(repo_id=model_name, token=token)
    model = tf.saved_model.load(model_path)
    signature = model.signatures["serving_default"]
    signature_inputs = signature.structured_input_signature[1]
    input_name = "x" if "x" in signature_inputs else next(iter(signature_inputs))
    input_dtype = signature_inputs[input_name].dtype

    values: list[np.ndarray] = []
    rows: list[dict] = []
    failures = []
    for row in tqdm(cohort.to_dict("records"), desc="HeAR recordings"):
        try:
            waveform = load_audio(row["file_path"], sample_rate=sample_rate, max_seconds=max_seconds)
            windows = _hear_windows(waveform, window_samples=2 * sample_rate)
            embedded_windows = []
            for start in range(0, len(windows), window_batch_size):
                window_batch = windows[start : start + window_batch_size]
                output = signature(**{
                    input_name: tf.convert_to_tensor(window_batch, dtype=input_dtype)
                })
                embedded_windows.append(
                    output.get("output_0", next(iter(output.values()))).numpy()
                )
            window_embeddings = np.vstack(embedded_windows)
            values.append(np.mean(window_embeddings, axis=0, keepdims=True))
            rows.append(row)
        except Exception as exc:
            failures.append({"file_path": row["file_path"], "error": str(exc)})

    if failures:
        output_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(failures).to_csv(output_dir / "hear_failures.csv", index=False)
    result = _save_embeddings(values, rows, embeddings_path, metadata_path)
    del model
    tf.keras.backend.clear_session()
    gc.collect()
    return result
