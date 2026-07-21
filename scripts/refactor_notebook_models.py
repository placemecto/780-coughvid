"""Replace the notebook's classifier section with modular reproducible experiments."""

from __future__ import annotations

from pathlib import Path

import nbformat


NOTEBOOK = Path(__file__).resolve().parents[1] / "780_proj.ipynb"


def md(text: str):
    return nbformat.v4.new_markdown_cell(text.strip() + "\n")


def code(text: str):
    return nbformat.v4.new_code_cell(text.strip() + "\n")


notebook = nbformat.read(NOTEBOOK, as_version=4)
notebook.cells[0] = md("""
# CoughVID: COVID-19 classification from cough embeddings

This local pipeline downloads the WAV-converted CoughVID dataset, generates cached HeAR and
Wav2Vec2 embeddings, and then compares three classifiers on the strongest representation:
regularized logistic regression, an RBF-SVM, and a TensorFlow/Keras multilayer perceptron.

The expensive embedding stages are cached under `data/embeddings/`. The classifier section uses
modular settings from separate Python files and can be rerun without processing the audio again.
""")

notebook.cells[2] = code("""
import os
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from data_pipeline.audio import (
    build_audio_metadata,
    download_kaggle_dataset,
    extract_hear_embeddings,
    extract_wav2vec2_embeddings,
    select_embedding_cohort,
)

SEED = 42
DATASET_SLUG = "nasrulhakim86/coughvid-wav"
KAGGLE_JSON = Path("kaggle.json")
RAW_DATA_DIR = Path("data/raw/coughvid_wav")
EMBEDDING_DIR = Path("data/embeddings")
OUTPUT_DIR = Path("outputs")
TARGET_LABELS = ("healthy", "COVID-19")

SAMPLE_LIMIT = None  # Run the full labeled dataset.
RECOMPUTE_EMBEDDINGS = False
WAV2VEC2_BATCH_SIZE = 1
HEAR_WINDOW_BATCH_SIZE = 2
MAX_AUDIO_SECONDS = 8.0

np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)
gpus = tf.config.list_physical_devices("GPU")
for gpu in gpus:
    try:
        tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError:
        pass
print("TensorFlow:", tf.__version__)
print("GPUs:", gpus)
""")

classifier_cells = [
    md("""
## 5. Validate the embedding caches

The classifiers below use HeAR because the exploratory benchmark found substantially more signal
in HeAR than in Wav2Vec2. Wav2Vec2 was pretrained for speech recognition, whereas HeAR was trained
as a general health-acoustics representation. We still verify that both caches are finite,
row-aligned, and attached to the same labels before modeling.
"""),
    code("""
hear_values = np.load(EMBEDDING_DIR / "hear.npy", allow_pickle=False)
wav2vec2_values = np.load(EMBEDDING_DIR / "wav2vec2.npy", allow_pickle=False)
hear_metadata = pd.read_csv(EMBEDDING_DIR / "hear_metadata.csv")
wav2vec2_metadata = pd.read_csv(EMBEDDING_DIR / "wav2vec2_metadata.csv")

assert len(hear_values) == len(hear_metadata)
assert len(wav2vec2_values) == len(wav2vec2_metadata)
assert np.isfinite(hear_values).all() and np.isfinite(wav2vec2_values).all()
assert hear_metadata["file_stem"].equals(wav2vec2_metadata["file_stem"])

pd.DataFrame({
    "embedding": ["HeAR", "Wav2Vec2"],
    "recordings": [len(hear_values), len(wav2vec2_values)],
    "dimensions": [hear_values.shape[1], wav2vec2_values.shape[1]],
})
"""),
    md("""
## 6. Experimental design and leakage controls

We retain recordings with `cough_detected ≥ 0.95`. This removes likely non-cough or very noisy
uploads and gave the strongest validation performance while retaining 699 COVID-19 recordings.
The detector score is used **only for cohort selection** and is never passed to a classifier.
Using it as both a filter and a predictor creates a severe shortcut and produces misleadingly high
in-dataset results.

All three models receive the same 512-dimensional, recording-level HeAR embeddings and the same
stratified 70/15/15 train/validation/test indices. Standardization is learned from training data
only. Hyperparameters and the decision threshold are selected without looking at the test labels;
the test partition is reserved for the final comparison.

Because the data are imbalanced, raw accuracy is not sufficient. The primary metrics are
balanced accuracy, macro-F1, ROC-AUC, average precision, and COVID-19 precision/recall/F1.
"""),
    code("""
from utils.evaluation import (
    plot_confusion_matrices,
    plot_metric_comparison,
    plot_roc_and_precision_recall,
    plot_score_distributions,
    plot_split_distribution,
    plot_validation_thresholds,
    prepare_hear_experiment,
    print_result,
    results_table,
    split_summary,
)
from models.config import (
    KERAS_MLP_SETTINGS,
    LOGISTIC_REGRESSION_SETTINGS,
    RBF_SVM_SETTINGS,
)
from models.mlp import (
    plot_keras_training,
    save_keras_mlp,
    train_keras_mlp,
)
from models.logistic import (
    save_logistic_regression,
    train_logistic_regression,
)
from models.svm import save_rbf_svm, train_rbf_svm

experiment_data = prepare_hear_experiment(
    EMBEDDING_DIR / "hear.npy",
    EMBEDDING_DIR / "hear_metadata.csv",
    quality_threshold=0.95,
    seed=SEED,
)

display(split_summary(experiment_data).pivot(index="label", columns="split", values="count"))
plot_split_distribution(experiment_data)
"""),
    code("""
# Show how the quality threshold changes cohort size and class balance.
quality_rows = []
for threshold in [0.00, 0.50, 0.70, 0.80, 0.90, 0.95]:
    selected = hear_metadata[hear_metadata["cough_detected"] >= threshold]
    counts = selected["known_label"].value_counts()
    for label in ["healthy", "COVID-19"]:
        quality_rows.append({"threshold": threshold, "label": label, "recordings": counts.get(label, 0)})
quality_counts = pd.DataFrame(quality_rows)

import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(9, 4))
sns.lineplot(data=quality_counts, x="threshold", y="recordings", hue="label", marker="o")
plt.title("Cohort retention as cough-quality filtering becomes stricter")
plt.ylabel("Retained recordings")
plt.tight_layout()
plt.show()
"""),
    md("""
## 7. Logistic regression baseline

Logistic regression asks whether COVID-19 and healthy recordings can be separated by a single
linear boundary in the HeAR embedding space. It is intentionally simple and interpretable, making
it an important baseline: a complicated model is only worthwhile if it improves on this result.

The regularization grid strongly favored `C=0.001`. A small `C` means strong L2 regularization,
which is appropriate because there are 512 correlated embedding dimensions but comparatively few
COVID-19 examples. `class_weight="balanced"` prevents the optimizer from minimizing loss simply by
favoring the healthy majority. We expected this model to underfit nonlinear class structure, and
the experiment tests that expectation.
"""),
    code("""
display(pd.Series(LOGISTIC_REGRESSION_SETTINGS, name="Logistic regression settings").to_frame())
logistic_result = train_logistic_regression(experiment_data)
print_result(logistic_result)
"""),
    md("""
## 8. RBF support-vector machine

The RBF-SVM was the strongest model in the broad audio-only sweep. Unlike logistic regression, its
Gaussian radial-basis kernel creates curved decision regions: two recordings can be treated as
similar when their standardized HeAR vectors are close even if no single linear boundary separates
the classes.

`C=3` permits a moderately flexible boundary while still penalizing training errors, and
`gamma=0.001` gives each support vector a relatively broad influence. Larger gamma values produced
narrow, highly local regions and overfit. Balanced class weights increase the cost of missing the
minority class. SVM scores are not probabilities, so the decision threshold is selected on the
validation set to maximize macro-F1 and is then frozen for the test set.
"""),
    code("""
display(pd.Series(RBF_SVM_SETTINGS, name="RBF-SVM settings").to_frame())
svm_result = train_rbf_svm(experiment_data)
print_result(svm_result)
"""),
    md("""
## 9. TensorFlow/Keras multilayer perceptron

The MLP tests whether learned nonlinear combinations of the HeAR dimensions outperform the
kernel method. Its two hidden layers contain 128 and 32 GELU units. The shrinking shape acts as a
bottleneck, forcing the network to compress the embedding instead of memorizing all 512 inputs.
Dropout of 0.30 and AdamW weight decay reduce overfitting.

The learning rate (`3e-4`) was more stable than the original `1e-3`. Class-weighted binary
cross-entropy addresses imbalance, while early stopping monitors validation PR-AUC because PR-AUC
is sensitive to minority-class ranking. The best weights are restored. As with the other models,
the final classification threshold is chosen on validation macro-F1, not on the test set.
"""),
    code("""
display(pd.Series(KERAS_MLP_SETTINGS, name="Keras MLP settings").to_frame())
mlp_result = train_keras_mlp(experiment_data, verbose=0)
print_result(mlp_result)
"""),
    code("""
plot_keras_training(mlp_result)
"""),
    md("""
## 10. Held-out comparison

The following cells deliberately show several views of the same held-out predictions. The metric
chart summarizes overall performance; ROC and precision-recall curves show ranking across every
possible threshold; confusion matrices expose the actual error counts; score histograms reveal
class overlap; and validation threshold plots show the sensitivity/precision tradeoff used before
the test set was evaluated.
"""),
    code("""
model_results = {
    "Logistic regression": logistic_result,
    "RBF-SVM": svm_result,
    "Keras MLP": mlp_result,
}
comparison = results_table(model_results)
display(comparison.round(3))
majority_accuracy = 1.0 - experiment_data.labels[experiment_data.test].mean()
print(f"Always-healthy test accuracy: {majority_accuracy:.3f}")
plot_metric_comparison(model_results)
"""),
    code("""
plot_roc_and_precision_recall(model_results)
"""),
    code("""
plot_confusion_matrices(model_results)
"""),
    code("""
plot_score_distributions(model_results)
"""),
    code("""
plot_validation_thresholds(model_results)
"""),
    md("""
## 11. Interpretation

### How the three approaches compared

All three models used the same quality-filtered HeAR cohort, standardized training features, and 70/15/15 stratified split. The held-out test set contained 988 recordings: 883 healthy and 105 COVID-19. This imbalance makes ordinary accuracy easy to misread. Predicting **healthy for every recording** would produce 89.4% accuracy, but 0% COVID recall and only 50% balanced accuracy. Consequently, balanced accuracy, macro-F1, ROC-AUC, average precision, and COVID-class metrics are more informative than accuracy alone.

| Approach | Accuracy | Balanced accuracy | Macro-F1 | ROC-AUC | Average precision | COVID precision | COVID recall | COVID F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic regression | 0.818 | **0.613** | 0.593 | 0.661 | **0.251** | 0.248 | **0.352** | 0.291 |
| RBF-SVM | **0.839** | 0.608 | **0.601** | **0.676** | 0.212 | **0.275** | 0.314 | **0.293** |
| Keras MLP | 0.802 | 0.587 | 0.569 | 0.656 | 0.191 | 0.210 | 0.314 | 0.252 |

**Logistic regression** was the linear baseline and performed better than its raw accuracy might suggest. It achieved the highest balanced accuracy (0.613), average precision (0.251), and COVID recall (0.352). In concrete terms, it found 37 of the 105 COVID recordings, more than either nonlinear model, but its COVID precision of 0.248 means only about one in four recordings it labeled COVID was actually COVID. Its competitive ROC-AUC of 0.661 shows that the HeAR embeddings contain some linearly accessible signal, although the large class overlap prevents clean separation.

**The RBF-SVM** produced the strongest overall result. It had the highest accuracy (0.839), macro-F1 (0.601), ROC-AUC (0.676), COVID precision (0.275), and COVID F1 (0.293). Its nonlinear kernel therefore captured a small amount of structure that the linear boundary missed. It correctly identified 33 of 105 COVID recordings. However, its balanced accuracy of 0.608 and COVID recall of 0.314 remain modest: roughly two-thirds of the COVID recordings were still missed. We consider it the best of the three models, but the advantage over logistic regression is small rather than decisive.

**The Keras MLP** did not justify its additional complexity. It reached 0.802 accuracy, 0.587 balanced accuracy, 0.569 macro-F1, and 0.656 ROC-AUC. Its COVID precision was 0.210, recall was 0.314, and F1 was 0.252. The learning curves show training performance continuing to improve while validation performance levels off, which is evidence of overfitting. A deeper nonlinear model can fit the training embeddings, but the dataset does not contain enough stable, generalizable signal for that flexibility to improve held-out performance.

### Overall assessment

Overall, the experiment produced **modest but meaningful exploratory results**. Every approach ranked recordings better than random guessing (ROC-AUC above 0.65), so the averaged HeAR embeddings appear to contain a weak association with COVID status. At the same time, none of the models beat the always-healthy baseline on raw accuracy, and even the best approach detected only about one-third of COVID cases with precision below 0.30. We therefore succeeded at demonstrating and comparing a limited signal—not at building a reliable diagnostic classifier. The honest conclusion is that the RBF-SVM is the preferred model for this representation, logistic regression is a very competitive and simpler alternative, and the MLP adds overfitting rather than useful predictive power. Future work should preserve HeAR's two-second window sequence for attention pooling and should use cleaner, clinically verified labels plus external validation before making any diagnostic claim.
"""),
    code("""
MODEL_OUTPUT_DIR = OUTPUT_DIR / "final_models"
MODEL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

saved_artifacts = {
    "logistic_regression": save_logistic_regression(
        logistic_result, MODEL_OUTPUT_DIR / "hear_logistic_regression.joblib"
    ),
    "rbf_svm": save_rbf_svm(svm_result, MODEL_OUTPUT_DIR / "hear_rbf_svm.joblib"),
    "keras_mlp": save_keras_mlp(mlp_result, MODEL_OUTPUT_DIR),
}
comparison.to_csv(OUTPUT_DIR / "final_model_comparison.csv")
saved_artifacts
"""),
]

# Keep download and embedding cells (0-10), then replace the former model section.
notebook.cells = notebook.cells[:11] + classifier_cells
nbformat.write(notebook, NOTEBOOK)
print(f"Wrote {len(notebook.cells)} cells to {NOTEBOOK}")
