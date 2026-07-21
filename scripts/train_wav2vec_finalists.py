"""Train Wav2Vec2 counterparts to the three final HeAR classifiers."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.logistic import save_logistic_regression, train_logistic_regression
from models.mlp import save_keras_mlp, train_keras_mlp
from models.svm import save_rbf_svm, train_rbf_svm
from utils.evaluation import prepare_hear_experiment, results_table


def main() -> None:
    data = prepare_hear_experiment(
        ROOT / "data/embeddings/wav2vec2.npy",
        ROOT / "data/embeddings/wav2vec2_metadata.csv",
        quality_threshold=.95,
        seed=42,
    )
    logistic = train_logistic_regression(data)
    svm = train_rbf_svm(data)
    mlp = train_keras_mlp(data, verbose=2)
    output = ROOT / "outputs/final_models"
    save_logistic_regression(logistic, output / "wav2vec2_logistic_regression.joblib")
    save_rbf_svm(svm, output / "wav2vec2_rbf_svm.joblib")
    save_keras_mlp(mlp, output, prefix="wav2vec2")
    if mlp.history is not None:
        mlp.history.to_csv(output / "wav2vec2_keras_mlp_history.csv", index=False)
    comparison = results_table({
        "Wav2Vec2 logistic regression": logistic,
        "Wav2Vec2 RBF-SVM": svm,
        "Wav2Vec2 Keras MLP": mlp,
    })
    comparison.to_csv(ROOT / "outputs/wav2vec2_final_model_comparison.csv")
    print(comparison.round(3).to_string())


if __name__ == "__main__":
    main()
