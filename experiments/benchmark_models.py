"""Leakage-conscious benchmark for the cached CoughVID embeddings.

Model selection uses only a validation partition. The held-out test partition is
evaluated once for the best configuration from each model family.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC, SVC
from xgboost import XGBClassifier


SEED = 42


@dataclass
class Result:
    cohort: str
    features: str
    family: str
    params: str
    split: str
    threshold: float
    accuracy: float
    balanced_accuracy: float
    macro_f1: float
    roc_auc: float
    average_precision: float
    covid_precision: float
    covid_recall: float
    covid_f1: float
    tn: int
    fp: int
    fn: int
    tp: int
    seconds: float


def scores_from_model(model, x: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(x))[:, 1]
    return np.asarray(model.decision_function(x)).reshape(-1)


def best_threshold(y: np.ndarray, score: np.ndarray) -> float:
    # Quantiles avoid spending most candidates in empty score ranges.
    candidates = np.unique(np.quantile(score, np.linspace(0.01, 0.99, 399)))
    values = [f1_score(y, score >= t, average="macro", zero_division=0) for t in candidates]
    return float(candidates[int(np.argmax(values))])


def metrics(y: np.ndarray, score: np.ndarray, threshold: float) -> dict:
    pred = (score >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "roc_auc": roc_auc_score(y, score),
        "average_precision": average_precision_score(y, score),
        "covid_precision": precision_score(y, pred, zero_division=0),
        "covid_recall": recall_score(y, pred, zero_division=0),
        "covid_f1": f1_score(y, pred, zero_division=0),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def split_indices(y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    idx = np.arange(len(y))
    train_val, test = train_test_split(idx, test_size=.15, stratify=y, random_state=SEED)
    train, val = train_test_split(
        train_val, test_size=.15 / .85, stratify=y[train_val], random_state=SEED
    )
    return np.sort(train), np.sort(val), np.sort(test)


def model_candidates(pos_weight: float, finalists_only: bool = False):
    candidates = []
    for c in [.001, .01, .1, 1., 10.]:
        candidates.append(("logistic", {"C": c, "weight": "balanced"}, make_pipeline(
            StandardScaler(), LogisticRegression(C=c, class_weight="balanced", max_iter=3000)
        )))
    for c in [.001, .01, .1, 1., 10.]:
        candidates.append(("linear_svm", {"C": c}, make_pipeline(
            StandardScaler(), LinearSVC(C=c, class_weight="balanced", max_iter=10000)
        )))
    for c, gamma in [(0.3, "scale"), (1., "scale"), (3., "scale"),
                     (10., "scale"), (3., .001), (3., .003), (3., .01)]:
        candidates.append(("rbf_svm", {"C": c, "gamma": gamma}, make_pipeline(
            StandardScaler(), SVC(C=c, gamma=gamma, class_weight="balanced", cache_size=6000)
        )))
    for leaf, features in [(1, "sqrt"), (3, "sqrt"), (8, "sqrt"), (3, .5)]:
        candidates.append(("extra_trees", {"min_leaf": leaf, "max_features": features},
            ExtraTreesClassifier(n_estimators=500, min_samples_leaf=leaf,
                max_features=features, class_weight="balanced_subsample",
                n_jobs=-1, random_state=SEED)))
    for depth, leaf, lr in [(2, 5, .05), (3, 5, .05), (4, 5, .03), (5, 10, .03)]:
        candidates.append(("xgboost", {"depth": depth, "min_child": leaf, "lr": lr},
            XGBClassifier(n_estimators=700, max_depth=depth, min_child_weight=leaf,
                learning_rate=lr, subsample=.8, colsample_bytree=.65,
                reg_lambda=3., reg_alpha=.1, scale_pos_weight=pos_weight,
                eval_metric="logloss", n_jobs=-1, random_state=SEED)))
    if not finalists_only:
        return candidates
    keep = {
        ("logistic", .001),
        ("linear_svm", .001),
        ("rbf_svm", .3, "scale"),
        ("rbf_svm", 3., .001),
        ("extra_trees", 8, "sqrt"),
        ("extra_trees", 3, .5),
        ("xgboost", 2, 5, .05),
        ("xgboost", 3, 5, .05),
    }
    selected = []
    for family, params, model in candidates:
        if family in {"logistic", "linear_svm"}:
            key = (family, params["C"])
        elif family == "rbf_svm":
            key = (family, params["C"], params["gamma"])
        elif family == "extra_trees":
            key = (family, params["min_leaf"], params["max_features"])
        else:
            key = (family, params["depth"], params["min_child"], params["lr"])
        if key in keep:
            selected.append((family, params, model))
    return selected


def evaluate_feature_set(name, x, y, train, val, test, cohort, output_rows, finalists_only=False):
    pos_weight = float((y[train] == 0).sum() / (y[train] == 1).sum())
    family_best = {}
    for family, params, model in model_candidates(pos_weight, finalists_only):
        started = time.time()
        model.fit(x[train], y[train])
        val_score = scores_from_model(model, x[val])
        threshold = best_threshold(y[val], val_score)
        values = metrics(y[val], val_score, threshold)
        elapsed = time.time() - started
        key = (values["macro_f1"], values["average_precision"], values["roc_auc"])
        previous = family_best.get(family)
        if previous is None or key > previous[0]:
            family_best[family] = (key, params, model, threshold, elapsed, values)
        print(f"{cohort:8s} {name:14s} {family:12s} {params!s:35s} "
              f"val F1={values['macro_f1']:.3f} AUC={values['roc_auc']:.3f} AP={values['average_precision']:.3f}")

    fitted = {}
    for family, (_, params, model, threshold, elapsed, val_values) in family_best.items():
        output_rows.append(Result(cohort, name, family, json.dumps(params), "validation",
                                  threshold, seconds=elapsed, **val_values))
        val_score = scores_from_model(model, x[val])
        test_score = scores_from_model(model, x[test])
        test_values = metrics(y[test], test_score, threshold)
        output_rows.append(Result(cohort, name, family, json.dumps(params), "test",
                                  threshold, seconds=elapsed, **test_values))
        fitted[family] = (model, threshold, val_score, test_score)
    return fitted


def metadata_matrix(meta: pd.DataFrame, include_symptoms: bool) -> tuple[np.ndarray, list[str]]:
    # cough_detected defines cohort inclusion and must not also be a predictor:
    # within a thresholded cohort it is a severe label-correlated shortcut.
    numeric = ["snr", "age"]
    categorical = ["gender"]
    if include_symptoms:
        categorical += ["respiratory_condition", "fever_muscle_pain"]
    frame = meta[numeric + categorical].copy()
    for c in numeric:
        frame[c] = pd.to_numeric(frame[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
        frame[c] = frame[c].fillna(frame[c].median())
    encoded = pd.get_dummies(frame, columns=categorical, dummy_na=True, dtype=float)
    return encoded.to_numpy(np.float32), encoded.columns.tolist()


def run(args):
    random.seed(SEED); np.random.seed(SEED)
    hear = np.load(args.embeddings / "hear.npy").astype(np.float32)
    wav = np.load(args.embeddings / "wav2vec2.npy").astype(np.float32)
    meta = pd.read_csv(args.embeddings / "hear_metadata.csv")
    wav_meta = pd.read_csv(args.embeddings / "wav2vec2_metadata.csv")
    if not np.array_equal(meta.file_stem.to_numpy(), wav_meta.file_stem.to_numpy()):
        raise RuntimeError("Embedding caches are not row-aligned")
    y_all = (meta.known_label == "COVID-19").to_numpy(np.int8)
    rows = []
    summary = {"seed": SEED, "sample_counts": {}, "metadata_columns": {}}

    # First, compare the data-quality threshold with a fixed regularized model.
    for quality in [0., .5, .7, .8, .9, .95]:
        keep = meta.cough_detected.to_numpy() >= quality
        y = y_all[keep]; x = hear[keep]
        train, val, test = split_indices(y)
        model = make_pipeline(StandardScaler(), LogisticRegression(
            C=.01, class_weight="balanced", max_iter=3000))
        model.fit(x[train], y[train]); score = scores_from_model(model, x[val])
        threshold = best_threshold(y[val], score); value = metrics(y[val], score, threshold)
        rows.append(Result(f"q>={quality:g}", "hear", "quality_probe", '{"C": 0.01}',
                           "validation", threshold, seconds=0., **value))
        print(f"QUALITY >= {quality:g}: n={keep.sum():5d}, positive={y.sum():4d}, "
              f"val F1={value['macro_f1']:.3f} AUC={value['roc_auc']:.3f} AP={value['average_precision']:.3f}")

    keep = meta.cough_detected.to_numpy() >= args.quality
    meta = meta.loc[keep].reset_index(drop=True)
    y = y_all[keep]; hear = hear[keep]; wav = wav[keep]
    train, val, test = split_indices(y)
    cohort = f"q>={args.quality:g}"
    summary["sample_counts"] = {
        "all": int(len(y)), "healthy": int((y == 0).sum()), "covid": int(y.sum()),
        "train": int(len(train)), "validation": int(len(val)), "test": int(len(test)),
    }

    # Raw concatenation lets regularized and nonlinear models decide how to fuse modalities.
    audio_sets = {"hear": hear, "wav2vec2": wav, "early_fusion": np.hstack([hear, wav])}
    fitted = {}
    for name, x in audio_sets.items():
        fitted[name] = evaluate_feature_set(
            name, x, y, train, val, test, cohort, rows, args.finalists_only
        )

    # Late fusion of the best validation-selected score from each modality/family.
    fusion_candidates = []
    for hf, (_, _, hv, ht) in fitted["hear"].items():
        for wf, (_, _, wv, wt) in fitted["wav2vec2"].items():
            # Rank scaling makes decision functions and probabilities commensurate.
            hv_rank = pd.Series(hv).rank(pct=True).to_numpy()
            wv_rank = pd.Series(wv).rank(pct=True).to_numpy()
            for alpha in np.linspace(0, 1, 11):
                vs = alpha * hv_rank + (1-alpha) * wv_rank
                th = best_threshold(y[val], vs); value = metrics(y[val], vs, th)
                fusion_candidates.append((value["macro_f1"], value["average_precision"],
                                          hf, wf, alpha, th, value, ht, wt))
    best = max(fusion_candidates, key=lambda z: (z[0], z[1]))
    _, _, hf, wf, alpha, threshold, val_values, ht, wt = best
    # Apply validation empirical CDFs to test scores.
    def ecdf(reference, values):
        ordered = np.sort(reference)
        return np.searchsorted(ordered, values, side="right") / len(ordered)
    hv = fitted["hear"][hf][2]; wv = fitted["wav2vec2"][wf][2]
    test_score = alpha * ecdf(hv, ht) + (1-alpha) * ecdf(wv, wt)
    params = json.dumps({"hear": hf, "wav2vec2": wf, "hear_weight": round(float(alpha), 2)})
    rows.append(Result(cohort, "late_fusion", "ensemble", params, "validation",
                       threshold, seconds=0., **val_values))
    rows.append(Result(cohort, "late_fusion", "ensemble", params, "test",
                       threshold, seconds=0., **metrics(y[test], test_score, threshold)))

    # Context metadata and symptom-assisted variants are deliberately reported separately.
    for include_symptoms in [False, True]:
        mx, cols = metadata_matrix(meta, include_symptoms)
        tag = "context" if not include_symptoms else "symptom_assisted"
        summary["metadata_columns"][tag] = cols
        evaluate_feature_set(tag, mx, y, train, val, test, cohort, rows, args.finalists_only)
        evaluate_feature_set(f"hear+{tag}", np.hstack([hear, mx]), y, train, val, test,
                             cohort, rows, args.finalists_only)

    table = pd.DataFrame(asdict(r) for r in rows)
    args.output.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output / "benchmark_results.csv", index=False)
    (args.output / "benchmark_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\nTEST FINALISTS")
    cols = ["features", "family", "params", "accuracy", "balanced_accuracy", "macro_f1",
            "roc_auc", "average_precision", "covid_precision", "covid_recall", "covid_f1"]
    print(table[(table.split == "test")][cols].sort_values(
        ["macro_f1", "average_precision"], ascending=False).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--embeddings", type=Path, default=Path("data/embeddings"))
    parser.add_argument("--output", type=Path, default=Path("outputs/benchmarks"))
    parser.add_argument("--quality", type=float, default=.8)
    parser.add_argument("--finalists-only", action="store_true")
    run(parser.parse_args())
